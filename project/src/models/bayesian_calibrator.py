"""
IS-RNA-Scout v5.0 — 贝叶斯温度校准、MC Dropout 不确定性估计与多模态后验融合器
核心职责：
1) TemperatureScaler：在 val_30 logits 上拟合温度参数 T*，根治 ESM-2 在 OOD IS110 上的过自信（如 P=0.9882）；
2) mc_dropout_predict：开启推理期 Dropout 前向 K 次，输出均值概率与蛋白侧认知不确定性熵 H_esm；
3) BayesianMultimodalFusion：显式融合 [校准后 ESM-2 + 亚末端 IR 错配似然 + 侧翼几何似然 + 2D CNN 拓扑似然]，
   计算三分类后验概率、模态冲突 KL 散度与总熵 H_total，并驱动本地 7B / 云端 deepseek-pro 双脑路由。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

LABELS = ("OTHER_OR_NEG", "IS110", "IS1111")
EPS = 1e-9
PROB_FLOOR = 1e-4  # 匹配 4 位小数精度，避免 0.0000 截断到 1e-9 产生 -20.7 极端伪 logit


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-3)
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(scaled)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def shannon_entropy(probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    p = p / np.sum(p)
    return float(-np.sum(p * np.log(p)))


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p_c = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0)
    q_c = np.clip(np.asarray(q, dtype=np.float64), EPS, 1.0)
    p_c /= np.sum(p_c)
    q_c /= np.sum(q_c)
    return float(np.sum(p_c * np.log(p_c / q_c)))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """有界、对称的 Jensen-Shannon 散度（严格落于 [0, ln(2)] ≈ [0, 0.693]，防止极小概率爆炸）。"""
    p_c = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0)
    q_c = np.clip(np.asarray(q, dtype=np.float64), EPS, 1.0)
    p_c /= np.sum(p_c)
    q_c /= np.sum(q_c)
    m = 0.5 * (p_c + q_c)
    return float(0.5 * kl_divergence(p_c, m) + 0.5 * kl_divergence(q_c, m))


class TemperatureScaler:
    """基于 NLL 最小化的单标量温度校准器（仅在 val_30 上拟合，严禁触碰 Layer 3）。"""

    def __init__(self, temperature: float = 1.0):
        self.temperature = float(temperature)

    def fit(self, logits: np.ndarray, labels: np.ndarray, grid: tuple[float, float, int] = (0.5, 5.0, 181)) -> dict[str, float]:
        logits = np.asarray(logits, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)
        nll_before = self._nll(logits, labels, 1.0)
        best_t, best_nll = 1.0, nll_before
        for t in np.linspace(grid[0], grid[1], grid[2]):
            nll = self._nll(logits, labels, float(t))
            if nll < best_nll:
                best_t, best_nll = float(t), nll
        self.temperature = best_t
        return {
            "temperature": round(self.temperature, 4),
            "nll_before": round(nll_before, 4),
            "nll_after": round(best_nll, 4),
        }

    @staticmethod
    def _nll(logits: np.ndarray, labels: np.ndarray, t: float) -> float:
        probs = softmax_np(logits, temperature=t)
        chosen = np.clip(probs[np.arange(len(labels)), labels], EPS, 1.0)
        return float(-np.mean(np.log(chosen)))

    def calibrate_logits(self, logits: np.ndarray) -> np.ndarray:
        return softmax_np(logits, temperature=self.temperature)

    def calibrate_probs(self, probs: dict[str, float], temperature_override: float | None = None) -> dict[str, float]:
        vec = np.array([max(float(probs.get(k, PROB_FLOOR)), PROB_FLOOR) for k in LABELS], dtype=np.float64)
        vec = vec / np.sum(vec)
        logits = np.log(vec)
        t_use = self.temperature if temperature_override is None else float(temperature_override)
        cal = softmax_np(logits, temperature=t_use)
        return {k: round(float(cal[i]), 6) for i, k in enumerate(LABELS)}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"temperature": self.temperature}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TemperatureScaler":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(temperature=float(data.get("temperature", 1.0)))


class AdaptiveTemperatureScaler(TemperatureScaler):
    """
    v7.0 蛋白相似度与熵自适应温度缩放器：
    - 近源高同源（如 pident >= 55% 且 ESM-2 低熵）时保持锐度 t_in（避免 L3b 相比 v4.0 掉分）；
    - 远源低同源（如 pident < 40%）或高认知熵时平滑升至 t_ood，将决策权重动态交还给空位/IR/RNA 物理特征。
    """

    def __init__(
        self,
        t_in: float = 0.85,
        t_ood: float = 1.65,
        pident_mid: float = 45.0,
        pident_scale: float = 10.0,
    ):
        super().__init__(temperature=t_in)
        self.t_in = float(t_in)
        self.t_ood = float(t_ood)
        self.pident_mid = float(pident_mid)
        self.pident_scale = max(float(pident_scale), 1.0)

    def effective_temperature(self, protein_pident: float | None = None, entropy_esm: float | None = None) -> float:
        # 1) 蛋白序列同源度驱动的 OOD 权重（pident 越低，ood_weight 越接近 1）
        if protein_pident is not None:
            z = (self.pident_mid - float(protein_pident)) / self.pident_scale
            w_pident = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
        else:
            w_pident = 0.5
        # 2) ESM-2 自身熵驱动的温和修正（高熵代表分布外或灰区）
        if entropy_esm is not None:
            w_ent = min(max(float(entropy_esm) / 0.85, 0.0), 1.0)
        else:
            w_ent = w_pident
        w = 0.65 * w_pident + 0.35 * w_ent
        return round(self.t_in + (self.t_ood - self.t_in) * w, 4)


def mc_dropout_esm2_predict(model: Any, tokenizer: Any, sequence: str, n_passes: int = 10, temperature: float = 1.0, device: str = "cuda") -> dict[str, Any]:
    """开启 ESM-2 LoRA 推理期 Dropout 进行 K 次随机前向采样，输出校准概率与认知熵。"""
    import torch

    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()

    enc = tokenizer(sequence[:1022], return_tensors="pt", truncation=True, max_length=1024).to(device)
    prob_runs = []
    with torch.no_grad():
        for _ in range(max(1, n_passes)):
            logits = model(**enc).logits[0].detach().float().cpu().numpy()
            prob_runs.append(softmax_np(logits, temperature=temperature))

    model.eval()
    arr = np.stack(prob_runs, axis=0)
    mean_p = arr.mean(axis=0)
    std_p = arr.std(axis=0)
    return {
        "probs": {k: round(float(mean_p[i]), 4) for i, k in enumerate(LABELS)},
        "std": {k: round(float(std_p[i]), 4) for i, k in enumerate(LABELS)},
        "entropy_esm": round(shannon_entropy(mean_p), 4),
    }


@dataclass
class EscalationPolicy:
    entropy_threshold: float = 0.65
    modal_kl_threshold: float = 0.55
    max_local_retries_before_escalate: int = 2


class BayesianMultimodalFusion:
    """
    层次贝叶斯多模态后验融合器（v5.1 支持 Layer 2 经验统计似然表 + Laplace 平滑）：
    P(y | E_esm, E_ir, E_flank, E_cnn2d) ∝ P_cal(y | E_esm) * L(E_ir | y) * L(E_flank | y) * L(E_cnn2d | y)
    """

    def __init__(
        self,
        temperature: float = 1.8,
        policy: EscalationPolicy | None = None,
        empirical_tables: dict[str, Any] | None = None,
        prior_bias: list[float] | None = None,
        cnn2d_class_prior: list[float] | None = None,
        cnn2d_likelihood_power: float = 1.0,
        use_js_divergence: bool = False,
        adaptive_scaler: AdaptiveTemperatureScaler | None = None,
    ):
        self.scaler = adaptive_scaler if adaptive_scaler is not None else TemperatureScaler(temperature=temperature)
        self.policy = policy or EscalationPolicy()
        self.empirical_tables = empirical_tables or {}
        self.prior_bias = np.asarray(prior_bias, dtype=np.float64) if prior_bias is not None else np.zeros(3, dtype=np.float64)
        # v7.0: 显式扣除 2D CNN 训练类别先验 P(y) 以消除贝叶斯先验双重计数，并支持幂次阻尼缓解特征条件相关
        self.cnn2d_class_prior = (
            np.clip(np.asarray(cnn2d_class_prior, dtype=np.float64), 0.05, 0.90)
            if cnn2d_class_prior is not None
            else np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        )
        self.cnn2d_likelihood_power = float(cnn2d_likelihood_power)
        self.use_js_divergence = bool(use_js_divergence)

    @staticmethod
    def _ir_bucket(ir_info: dict[str, Any] | None) -> str:
        if not ir_info or not ir_info.get("found"):
            return "none"
        mm = int(ir_info.get("mismatches", 2))
        ir_len = int(ir_info.get("ir_len", 11))
        if mm == 0 and ir_len >= 13:
            return "high_mm0"
        if mm <= 1 and ir_len >= 12:
            return "high_mm1"
        return "low_mm2"

    @staticmethod
    def _flank_bucket(le_len: int | None, re_len: int | None) -> str:
        if le_len is None or re_len is None:
            return "unknown"
        le, re = int(le_len), int(re_len)
        if le >= 150 and le > re + 50:
            return "le_dominant"
        if re >= 150 and re > le + 50:
            return "re_dominant"
        return "balanced"

    @classmethod
    def fit_empirical_likelihoods(cls, records: list[dict[str, Any]], alpha: float = 1.0) -> dict[str, Any]:
        """仅基于 Layer 2 零泄露位点统计 P(E_ir | y) 与 P(E_flank | y)（Laplace 平滑）。"""
        ir_buckets = ["none", "high_mm0", "high_mm1", "low_mm2"]
        fl_buckets = ["unknown", "le_dominant", "re_dominant", "balanced"]
        ir_cnt = {b: np.full(3, alpha, dtype=np.float64) for b in ir_buckets}
        fl_cnt = {b: np.full(3, alpha, dtype=np.float64) for b in fl_buckets}
        cls_map = {"OTHER_OR_NEG": 0, "NEGATIVE": 0, "IS110": 1, "IS1111": 2}
        for r in records:
            yi = cls_map.get(str(r.get("class_label", "")))
            if yi is None:
                continue
            ib = cls._ir_bucket(r.get("ir_info"))
            fb = cls._flank_bucket(r.get("le_len"), r.get("re_len"))
            ir_cnt[ib][yi] += 1.0
            fl_cnt[fb][yi] += 1.0

        # 归一化为类条件概率 P(bucket | class)
        ir_tot = sum(ir_cnt.values())
        fl_tot = sum(fl_cnt.values())
        ir_like = {b: (ir_cnt[b] / np.maximum(ir_tot, 1e-6)).round(5).tolist() for b in ir_buckets}
        fl_like = {b: (fl_cnt[b] / np.maximum(fl_tot, 1e-6)).round(5).tolist() for b in fl_buckets}
        # 对 NEGATIVE 锚定不失真：若某桶在未知时保持中性
        fl_like["unknown"] = [1.0, 1.0, 1.0]
        return {
            "alpha": alpha,
            "n_records": len(records),
            "ir_likelihood": ir_like,
            "flank_likelihood": fl_like,
        }

    def _ir_likelihood(self, ir_info: dict[str, Any] | None) -> np.ndarray:
        """优先读取 Layer 2 经验统计似然表；若未加载则回退至保守机制先验。"""
        b = self._ir_bucket(ir_info)
        emp = self.empirical_tables.get("ir_likelihood")
        if isinstance(emp, dict) and b in emp:
            return np.clip(np.asarray(emp[b], dtype=np.float64), 0.05, 5.0)
        if b == "none":
            return np.array([1.0, 1.15, 0.85], dtype=np.float64)
        if b == "high_mm0":
            return np.array([0.40, 0.35, 2.80], dtype=np.float64)
        if b == "high_mm1":
            return np.array([0.60, 0.55, 2.10], dtype=np.float64)
        return np.array([1.0, 1.0, 1.05], dtype=np.float64)

    def _flank_likelihood(self, le_len: int | None, re_len: int | None) -> np.ndarray:
        """优先读取 Layer 2 经验统计侧翼似然表；IS110 偏 LE，IS1111 偏 RE。"""
        b = self._flank_bucket(le_len, re_len)
        emp = self.empirical_tables.get("flank_likelihood")
        if isinstance(emp, dict) and b in emp:
            return np.clip(np.asarray(emp[b], dtype=np.float64), 0.05, 5.0)
        if b == "le_dominant":
            return np.array([0.85, 1.85, 0.55], dtype=np.float64)
        if b == "re_dominant":
            return np.array([0.85, 0.55, 1.85], dtype=np.float64)
        return np.array([1.0, 1.0, 1.0], dtype=np.float64)

    def _cnn2d_likelihood(self, cnn2d_probs: dict[str, float] | None) -> np.ndarray:
        if not cnn2d_probs:
            return np.array([1.0, 1.0, 1.0], dtype=np.float64)
        p_fake = max(float(cnn2d_probs.get("FAKE_HAIRPIN", 0.33)), 0.05)
        p_110 = max(float(cnn2d_probs.get("IS110_FOLD", 0.33)), 0.05)
        p_1111 = max(float(cnn2d_probs.get("IS1111_FOLD", 0.33)), 0.05)
        # 严格按贝叶斯法则 L(E_cnn | y) ∝ P(y | E_cnn) / P_train(y)，并可施加幂次阻尼防止过尖锐
        ratio = np.array([p_fake, p_110, p_1111], dtype=np.float64) / self.cnn2d_class_prior
        return np.power(np.clip(ratio, 0.05, 10.0), self.cnn2d_likelihood_power)

    def fuse(
        self,
        esm2_probs: dict[str, float],
        ir_info: dict[str, Any] | None = None,
        le_len: int | None = None,
        re_len: int | None = None,
        cnn2d_probs: dict[str, float] | None = None,
        has_pfam_hit: bool = True,
        protein_pident: float | None = None,
    ) -> dict[str, Any]:
        raw_esm_vec = np.array([max(float(esm2_probs.get(k, PROB_FLOOR)), PROB_FLOOR) for k in LABELS], dtype=np.float64)
        ent_esm = shannon_entropy(raw_esm_vec / np.sum(raw_esm_vec))
        t_eff = (
            self.scaler.effective_temperature(protein_pident=protein_pident, entropy_esm=ent_esm)
            if isinstance(self.scaler, AdaptiveTemperatureScaler)
            else self.scaler.temperature
        )
        cal_esm_dict = self.scaler.calibrate_probs(esm2_probs, temperature_override=t_eff)
        p_esm = np.array([cal_esm_dict[k] for k in LABELS], dtype=np.float64)

        # Hard negative anchor: if Pfam has 0 hits and ESM-2 strongly favors NEGATIVE, preserve 0% FPR
        if not has_pfam_hit and p_esm[0] >= 0.75:
            post = np.array([0.99, 0.005, 0.005], dtype=np.float64)
            return {
                "calibrated_esm2": {k: round(v, 4) for k, v in cal_esm_dict.items()},
                "effective_temperature": round(float(t_eff), 4),
                "posterior": {k: round(float(post[i]), 4) for i, k in enumerate(LABELS)},
                "recommended_route": "NEGATIVE",
                "entropy_total": round(shannon_entropy(post), 4),
                "modal_kl": 0.0,
                "modal_js": 0.0,
                "escalate_to_cloud": False,
                "escalation_reasons": [],
            }

        l_ir = self._ir_likelihood(ir_info)
        l_flank = self._flank_likelihood(le_len, re_len)
        l_cnn = self._cnn2d_likelihood(cnn2d_probs)

        geom_prior = (l_ir * l_flank * l_cnn)
        geom_prior = geom_prior / np.sum(geom_prior)

        # 启用先验偏置 self.prior_bias（全零时为精确恒等映射，保持 100% 向后兼容）
        bias_mult = np.exp(np.clip(self.prior_bias, -5.0, 5.0))
        unnorm = p_esm * l_ir * l_flank * l_cnn * bias_mult
        post = unnorm / np.sum(unnorm)

        h_total = shannon_entropy(post)
        m_kl = 0.5 * (kl_divergence(p_esm, geom_prior) + kl_divergence(geom_prior, p_esm))
        m_js = js_divergence(p_esm, geom_prior)
        conflict_val = m_js if self.use_js_divergence else m_kl

        reasons: list[str] = []
        if h_total > self.policy.entropy_threshold:
            reasons.append(f"HIGH_POSTERIOR_ENTROPY({h_total:.3f}>{self.policy.entropy_threshold})")
        if conflict_val > self.policy.modal_kl_threshold:
            tag = "MODAL_CONFLICT_JS" if self.use_js_divergence else "MODAL_CONFLICT_KL"
            reasons.append(f"{tag}({conflict_val:.3f}>{self.policy.modal_kl_threshold})")

        best_idx = int(np.argmax(post))
        route_map = {0: "NEGATIVE", 1: "IS110", 2: "IS1111"}
        return {
            "calibrated_esm2": {k: round(v, 4) for k, v in cal_esm_dict.items()},
            "effective_temperature": round(float(t_eff), 4),
            "posterior": {k: round(float(post[i]), 4) for i, k in enumerate(LABELS)},
            "recommended_route": route_map[best_idx],
            "entropy_total": round(h_total, 4),
            "modal_kl": round(m_kl, 4),
            "modal_js": round(m_js, 4),
            "escalate_to_cloud": len(reasons) > 0,
            "escalation_reasons": reasons,
        }
