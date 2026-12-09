"""
IS-RNA-Scout v7.1 任务一：零 API 感知与多拷贝 ORF + 确定性边界束搜索（Multi-ORF & Boundary Beam Search）。

核心升级（全部隔离在 v7_agent）：
1. 读取纯 Layer 2/val_60 校准锁定的超参（v7_1_calibration_provenance.json），构建防泄露贝叶斯融合器；
2. 扫描 contig 中全部高置信转座酶 ORF（主阈值 PF01548/PF02371 E<=1e-5 & aa_len>=220；不足 2 个时启用 E<=1e-3 & aa_len>=180 兜底），
   显式记录每个 ORF 的 orf_idx 与双域状态（DUAL_DOMAIN / SINGLE_PF01548 / SINGLE_PF02371）；
3. 严格用束搜索前初始种子（pre-beam seeds）计算主导侧翼 2D CNN 证据输入贝叶斯融合，避免 25 次网格极值带来多重检验偏差（winner's curse）；
4. 对每个候选 ORF 的 LE/RE 最优初始窗在 5' 与 3' 端执行受控网格微调（delta in [-30, -15, 0, +15, +30]，严格限制长度 [100, 450] nt
   且绝不越过 ORF 编码区边界），通过 4 进程池与 C 级 NumPy BPPM 加速批量运行 ViennaRNA + 2D BPPM CNN + TPN；
   评分联合 `1 - FAKE_HAIRPIN`、`mfe_per_nt`、`tpn_total / sqrt(rna_len)` 与双环完整性约束（抑制 <165 nt 截短碎片与 >350 nt 冗长拖尾），
   保留兼顾最优物理分与锚点多样性的 Top-3 候选入袋。
"""
from __future__ import annotations

import atexit
import concurrent.futures
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from Bio.Seq import Seq

from scripts.run_v5_benchmark import orient_and_cnn1d_windows, ppo_refine_window
from src.models.bayesian_calibrator import (
    AdaptiveTemperatureScaler,
    BayesianMultimodalFusion,
    EscalationPolicy,
)
from src.models.cnn2d_bppm import FOLD_CLASSES, compute_bppm_matrix
from src.run_agent import (
    IS110_PFAMS,
    _score_with_esm2_lora,
    extract_candidate_rna_window,
    fold_rna_viennarna,
)
from src.tools.dna_boundary_caller import scan_is1111_subterminal_ir
from src.tools.tpn_mechanistic_scorer import build_donor_junction_dna, compute_tpn_and_halfmatch
from src.tools.verifier import analyze_bridge_fold

try:
    import RNA as _VIENNA_RNA  # type: ignore
except Exception:  # pragma: no cover
    _VIENNA_RNA = None


DEFAULT_CALIBRATION_PATH = Path("results/v7_1_eval/v7_1_calibration_provenance.json")
DEFAULT_HMM_PATH = "data/hmms/is110_pfam.hmm"
BEAM_DELTAS: tuple[int, ...] = (-30, -15, 0, 15, 30)

_VIENNA_POOL: concurrent.futures.ProcessPoolExecutor | None = None


def _get_vienna_pool() -> concurrent.futures.ProcessPoolExecutor:
    global _VIENNA_POOL
    if _VIENNA_POOL is None:
        _VIENNA_POOL = concurrent.futures.ProcessPoolExecutor(max_workers=4)
        atexit.register(_shutdown_vienna_pool)
    return _VIENNA_POOL


def _shutdown_vienna_pool() -> None:
    global _VIENNA_POOL
    if _VIENNA_POOL is not None:
        _VIENNA_POOL.shutdown(wait=False)
        _VIENNA_POOL = None


def load_v7_1_calibration(calib_path: str | Path = DEFAULT_CALIBRATION_PATH) -> dict[str, Any]:
    """加载纯 Layer 2 校准锁定的超参；若单测离线环境缺少文件则使用保守默认。"""
    p = Path(calib_path)
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data.get("locked_params"), dict):
            return data["locked_params"]
    return {
        "t_in": 0.95,
        "t_ood": 1.85,
        "cnn2d_mode": "dominant_flank_v7",
        "cnn2d_class_prior": [0.7059, 0.1765, 0.1176],
        "cnn2d_likelihood_power": 1.0,
        "entropy_threshold": 0.65,
        "modal_js_threshold": 0.20,
    }


def build_v7_1_fusion(
    emp_tables: dict[str, Any] | None = None,
    calib_path: str | Path = DEFAULT_CALIBRATION_PATH,
) -> BayesianMultimodalFusion:
    """基于纯上游 Layer 2 锁定校准结果构建 v7.1 融合器。"""
    lp = load_v7_1_calibration(calib_path)
    return BayesianMultimodalFusion(
        adaptive_scaler=AdaptiveTemperatureScaler(
            t_in=float(lp.get("t_in", 0.95)),
            t_ood=float(lp.get("t_ood", 1.85)),
        ),
        policy=EscalationPolicy(
            entropy_threshold=float(lp.get("entropy_threshold", 0.65)),
            modal_kl_threshold=float(lp.get("modal_js_threshold", 0.20)),
            max_local_retries_before_escalate=2,
        ),
        empirical_tables=emp_tables or {},
        cnn2d_class_prior=list(lp.get("cnn2d_class_prior", [0.7059, 0.1765, 0.1176])),
        cnn2d_likelihood_power=float(lp.get("cnn2d_likelihood_power", 1.0)),
        use_js_divergence=True,
    )


def fold_rna_fast(rna_seq: str) -> dict[str, Any]:
    """优先使用 ViennaRNA Python 绑定（毫秒级），回退至 src.run_agent.fold_rna_viennarna。"""
    seq_u = rna_seq.upper().replace("T", "U")
    if _VIENNA_RNA is not None and len(seq_u) >= 20:
        fc = _VIENNA_RNA.fold_compound(seq_u)
        dot_bracket, mfe = fc.mfe()
        mfe_f = round(float(mfe), 2)
        fold_metrics = analyze_bridge_fold(dot_bracket, mfe_kcal_mol=mfe_f)
        return {
            "folder": "viennarna_py",
            "viennarna_dot_bracket": dot_bracket,
            "mfe_kcal_mol": mfe_f,
            "bridge_fold_valid": fold_metrics["valid"],
            "bridge_fold_metrics": fold_metrics,
        }
    return fold_rna_viennarna(seq_u)


def _fast_bppm_matrix_numpy(rna_seq: str, size: int = 128) -> np.ndarray:
    """利用 ViennaRNA fc.bpp() + NumPy 上三角向量化直接生成 (size, size) BPPM，避免 Python 双重循环。"""
    seq_u = rna_seq.upper().replace("T", "U")
    L = len(seq_u)
    if _VIENNA_RNA is None or L < 10:
        return compute_bppm_matrix(seq_u, size=size)
    fc = _VIENNA_RNA.fold_compound(seq_u)
    fc.pf()
    arr = np.asarray(fc.bpp(), dtype=np.float32)[1 : L + 1, 1 : L + 1]
    u = np.triu(arr, k=1)
    u[u <= 1e-4] = 0.0
    mat = u + u.T
    t = torch.from_numpy(mat).unsqueeze(0).unsqueeze(0)
    resized = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
    return resized.astype(np.float32)


def _worker_fold_tpn_bppm(task: tuple[str, str, int, int, int, int, str, str, str, float | None, str | None]) -> tuple[dict[str, Any], np.ndarray]:
    """多进程无状态子任务：完成单个窗口的 MFE 折叠 + TPN 打分 + BPPM 矩阵计算。"""
    rna_u, contig_id, rs, re_pos, orf_s, orf_e, strand, side, src, c1_score, dj_plus_tgt = task
    dj, tgt_dna = dj_plus_tgt.split("|", 1) if dj_plus_tgt and "|" in dj_plus_tgt else (dj_plus_tgt or "", None)
    tgt_use = tgt_dna if tgt_dna else None
    fres = fold_rna_fast(rna_u)
    tpn = compute_tpn_and_halfmatch(rna_u, fres["viennarna_dot_bracket"], dj, target_dna=tgt_use)
    bppm = _fast_bppm_matrix_numpy(rna_u, size=128)
    item_c: dict[str, Any] = {
        "contig_id": contig_id,
        "strand": strand,
        "rna_start": rs,
        "rna_end": re_pos,
        "rna_len": re_pos - rs,
        "ncr_side": side,
        "search_window": re_pos - rs,
        "rna_seq": rna_u,
        "tpn_metrics": tpn,
        "tpn_density": round(float(tpn.get("tpn_total", 0) or 0.0) / math.sqrt(max(re_pos - rs, 1)), 4),
        "source": src,
        **fres,
    }
    if c1_score is not None:
        item_c["cnn1d_score"] = round(float(c1_score), 4)
    return item_c, bppm


_DEFAULT_FOLD_FN = fold_rna_fast
_DEFAULT_BPPM_FN = compute_bppm_matrix


def _predict_cnn2d_batch(cnn2d: Any, bppms: list[np.ndarray], device: str) -> list[dict[str, float]]:
    """支持真模型一次性 GPU/CPU 批量前向，兼容单元测试 Mock 对象。"""
    if not bppms:
        return []
    if isinstance(cnn2d, torch.nn.Module):
        cnn2d.eval()
        arr = np.stack(bppms, axis=0)[:, None, :, :].astype(np.float32)
        with torch.no_grad():
            x = torch.from_numpy(arr).to(device)
            probs = torch.softmax(cnn2d(x), dim=-1).cpu().numpy()
        return [{k: round(float(row[i]), 4) for i, k in enumerate(FOLD_CLASSES)} for row in probs]
    return [cnn2d.predict_probs(m, device=device) for m in bppms]


def is_dna_anchor_source(src: str, side: str = "", s2_conf: str = "") -> bool:
    """判断候选坐标是否来自真实可靠的 DNA 级物理锚点（空位全侧 valid；亚末端 IR 仅锁定 RE 侧，严禁外溢污染 LE）。"""
    s = str(src or "")
    side_u = str(side or "").upper()
    if "minimap2" in s or ("high_conf" in s and "subterminal_ir" not in s):
        return True
    if side_u == "RE" and any(
        tag in s
        for tag in ("subterminal_ir_high_conf", "subterminal_ir_mm0", "subterminal_ir_mm1", "subterminal_ir_mm2", "cond_2mm")
    ):
        return True
    return False


def compute_beam_physical_score(cand: dict[str, Any], s2_conf: str = "") -> float:
    """
    确定性边界束搜索联合物理评分：
    - bridge_fold_valid (+1.0 硬结构门槛)
    - 1 - FAKE_HAIRPIN (1.40) + 侧翼专属折叠概率 (0.35)
    - -mfe_per_nt (1.00，奖励紧致折叠，抑制松散长拖尾)
    - tpn_total / sqrt(rna_len) (0.40，长度归一化防止单纯拉长窗口刷高 TPN)
    - 双环完整性指标：n_stems + 总 |MFE|（防止 1/sqrt(rna_len) 与 -mfe_per_nt 联合把双环 RNA 截断成半片）
    - 对称长度护栏：温和惩罚 <195 nt 截短碎片与 >350 nt 过度拉长，并尊重 Step2/CNN1D 强边界锚点
    """
    cp = cand.get("cnn2d_probs") or {}
    fake = float(cp.get("FAKE_HAIRPIN", 1.0))
    side = str(cand.get("ncr_side", "LE"))
    p_side = float(cp.get("IS110_FOLD" if side == "LE" else "IS1111_FOLD", 0.0))

    fm = cand.get("bridge_fold_metrics") or {}
    mfe_per_nt = float(fm.get("mfe_per_nt", 0.0) or 0.0)
    n_stems = float(fm.get("n_stems", 0) or 0.0)
    mfe_tot = float(cand.get("mfe_kcal_mol", 0.0) or 0.0)
    tpn_total = float((cand.get("tpn_metrics") or {}).get("tpn_total", 0) or 0.0)
    rna_len = max(int(cand.get("rna_len", 1) or 1), 1)
    src = str(cand.get("source", ""))

    valid_bonus = 1.0 if cand.get("bridge_fold_valid") else 0.0
    tpn_density = tpn_total / math.sqrt(rna_len)
    completeness = 0.25 * min(n_stems / 8.0, 1.0) + 0.25 * min(max(-mfe_tot, 0.0) / 70.0, 1.0)
    len_guard = -0.80 * max(0.0, (195.0 - rna_len) / 80.0) - 0.35 * max(0.0, (rna_len - 350.0) / 100.0)
    dna_anchor_bonus = 0.0
    if cand.get("bridge_fold_valid"):
        if "minimap2" in src or ("high_conf" in src and "subterminal_ir" not in src):
            dna_anchor_bonus = 1.15
        elif side == "RE" and any(tag in src for tag in ("subterminal_ir_high_conf", "subterminal_ir_mm0", "subterminal_ir_mm1")):
            dna_anchor_bonus = 1.15
        elif side == "RE" and any(tag in src for tag in ("subterminal_ir_mm2", "cond_2mm")):
            dna_anchor_bonus = 0.55
    anchor_bonus = 0.30 * float(cand.get("cnn1d_score") or 0.0) + dna_anchor_bonus

    score = (
        valid_bonus
        + 1.40 * (1.0 - fake)
        + 0.35 * p_side
        + 1.00 * min(max(-mfe_per_nt, 0.0), 0.70)
        + 0.40 * min(tpn_density, 2.0)
        + completeness
        + len_guard
        + anchor_bonus
    )
    return round(float(score), 6)


def evaluate_windows_batch(
    seq: str,
    contig_id: str,
    orf_s: int,
    orf_e: int,
    strand: str,
    side: str,
    coords: list[tuple[int, int, str, float | None]],
    cnn2d: Any,
    device: str,
    target_info: dict[str, Any] | None = None,
    s2_conf: str = "",
) -> list[dict[str, Any]]:
    """给定一组 (rna_start, rna_end, source, cnn1d_score) 批量执行 ViennaRNA + 2D BPPM CNN + TPN。"""
    n = len(seq)
    tgt_dna = (target_info or {}).get("target_dna") or ""
    use_parallel = (
        _VIENNA_RNA is not None
        and fold_rna_fast is _DEFAULT_FOLD_FN
        and compute_bppm_matrix is _DEFAULT_BPPM_FN
        and len(coords) >= 6
    )

    tasks = []
    for rs_raw, re_raw, src, c1_score in coords:
        rs = max(0, min(n - 1, int(rs_raw)))
        re_pos = max(rs + 1, min(n, int(re_raw)))
        raw_sl = seq[rs:re_pos]
        rna_u = (str(Seq(raw_sl).reverse_complement()) if strand == "-" else raw_sl).replace("T", "U")
        dj = build_donor_junction_dna(seq, min(rs, orf_s), max(re_pos, orf_e), tip_len=24)
        tasks.append((rna_u, contig_id, rs, re_pos, orf_s, orf_e, strand, side, src, c1_score, f"{dj}|{tgt_dna}"))

    staged: list[dict[str, Any]] = []
    bppms: list[np.ndarray] = []

    if use_parallel:
        pool = _get_vienna_pool()
        for item_c, bppm in pool.map(_worker_fold_tpn_bppm, tasks):
            staged.append(item_c)
            bppms.append(bppm)
    else:
        for rna_u, cid, rs, re_pos, os_, oe_, st, sd, src, c1_score, dj_tgt in tasks:
            dj, td = dj_tgt.split("|", 1)
            fres = fold_rna_fast(rna_u)
            tpn = compute_tpn_and_halfmatch(rna_u, fres["viennarna_dot_bracket"], dj, target_dna=td or None)
            if compute_bppm_matrix is _DEFAULT_BPPM_FN and _VIENNA_RNA is not None:
                bppm = _fast_bppm_matrix_numpy(rna_u, size=128)
            else:
                bppm = compute_bppm_matrix(rna_u, size=128)
            item_c = {
                "contig_id": cid, "strand": st, "rna_start": rs, "rna_end": re_pos,
                "rna_len": re_pos - rs, "ncr_side": sd, "search_window": re_pos - rs,
                "rna_seq": rna_u, "tpn_metrics": tpn,
                "tpn_density": round(float(tpn.get("tpn_total", 0) or 0.0) / math.sqrt(max(re_pos - rs, 1)), 4),
                "source": src, **fres,
            }
            if c1_score is not None:
                item_c["cnn1d_score"] = round(float(c1_score), 4)
            staged.append(item_c)
            bppms.append(bppm)

    c2d_list = _predict_cnn2d_batch(cnn2d, bppms, device=device)
    for item_c, cp in zip(staged, c2d_list):
        if s2_conf:
            item_c["s2_confidence"] = s2_conf
        item_c["is_dna_anchor"] = is_dna_anchor_source(
            item_c.get("source", ""), side, str(item_c.get("s2_confidence", s2_conf))
        )
        item_c["cnn2d_probs"] = cp
        item_c["beam_score"] = compute_beam_physical_score(item_c, s2_conf=s2_conf)
    return staged


def _classify_orf_domain_status(hits: list[dict[str, Any]]) -> dict[str, Any]:
    has_1548 = any(h.get("hmm_acc") == "PF01548" or h.get("hmm_name") == "DEDD_Tnp_IS110" for h in hits)
    has_2371 = any(h.get("hmm_acc") == "PF02371" or h.get("hmm_name") == "Transposase_20" for h in hits)
    if has_1548 and has_2371:
        status = "DUAL_DOMAIN(PF01548+PF02371)"
    elif has_1548:
        status = "SINGLE_PF01548"
    elif has_2371:
        status = "SINGLE_PF02371"
    else:
        status = "NONE"
    best_e = min((float(h.get("evalue", 1.0)) for h in hits), default=1.0)
    return {
        "has_pf01548": has_1548,
        "has_pf02371": has_2371,
        "is_dual_domain": has_1548 and has_2371,
        "domain_status": status,
        "best_evalue": best_e,
    }


def scan_qualifying_orfs(
    seq: str,
    contig_id: str,
    step1_cache: dict[str, Any] | None = None,
    hmm_path: str = DEFAULT_HMM_PATH,
    primary_evalue: float = 1e-5,
    primary_min_aa: int = 220,
    fallback_evalue: float = 1e-3,
    fallback_min_aa: int = 180,
    max_orfs: int = 3,
) -> list[dict[str, Any]]:
    """
    识别序列上所有符合条件的转座酶 ORF（主门槛 E<=1e-5 且 aa_len>=220；若不足 2 条则温和扩展至 E<=1e-3 且 aa_len>=180），
    并完整附加双域状态。优先实时用 Pyrodigal + PyHMMER 全景重扫，防止上游 cache 的 top_orfs[:2] 漏掉第 3 拷贝。
    """
    orfs_raw: list[dict[str, Any]] = []
    hits_by_orf: dict[str, list[dict[str, Any]]] = {}

    hmm_p = Path(hmm_path)
    used_live_scan = False
    if hmm_p.exists():
        try:
            import pyhmmer
            import pyrodigal

            gf = pyrodigal.GeneFinder(meta=True)
            genes = gf.find_genes(seq.upper())
            for idx, g in enumerate(genes):
                aa = g.translate()
                orfs_raw.append({
                    "orf_id": f"{contig_id}_orf{idx + 1}",
                    "contig_id": contig_id,
                    "start": int(g.begin - 1),
                    "end": int(g.end),
                    "strand": "+" if g.strand == 1 else "-",
                    "aa_len": len(aa),
                    "aa_seq": aa,
                })
            if orfs_raw:
                alphabet = pyhmmer.easel.Alphabet.amino()
                digital = [
                    pyhmmer.easel.TextSequence(name=o["orf_id"].encode(), sequence=o["aa_seq"]).digitize(alphabet)
                    for o in orfs_raw
                ]
                with pyhmmer.plan7.HMMFile(str(hmm_p)) as hf:
                    hmms = list(hf)
                for th in pyhmmer.hmmsearch(hmms, digital, cpus=2, E=0.1):
                    raw_qn = th.query.name
                    raw_qa = getattr(th.query, "accession", None)
                    q_name = raw_qn.decode() if isinstance(raw_qn, bytes) else str(raw_qn)
                    q_acc = (raw_qa.decode() if isinstance(raw_qa, bytes) else str(raw_qa)).split(".")[0] if raw_qa else q_name
                    if q_acc not in IS110_PFAMS and q_name not in IS110_PFAMS:
                        continue
                    for h in th:
                        oid = h.name.decode() if isinstance(h.name, bytes) else str(h.name)
                        hits_by_orf.setdefault(oid, []).append({
                            "orf_id": oid,
                            "hmm_name": q_name,
                            "hmm_acc": q_acc,
                            "evalue": float(h.evalue),
                            "score": float(h.score),
                        })
            used_live_scan = True
        except Exception:
            used_live_scan = False

    if not used_live_scan and step1_cache:
        seen_id: set[str] = set()
        for o in ([step1_cache.get("best_orf")] + list(step1_cache.get("top_orfs") or [])):
            if not o or str(o.get("orf_id")) in seen_id:
                continue
            seen_id.add(str(o["orf_id"]))
            orfs_raw.append(dict(o))
        for h in (step1_cache.get("top_hmm_hits") or []):
            oid = str(h.get("orf_id", ""))
            hits_by_orf.setdefault(oid, []).append(dict(h))

    enriched: list[dict[str, Any]] = []
    for o in orfs_raw:
        oid = str(o.get("orf_id", ""))
        ohits = sorted(hits_by_orf.get(oid, []), key=lambda x: float(x.get("evalue", 1.0)))
        if not ohits and o.get("hmm_evalue") is not None and float(o["hmm_evalue"]) < 0.1:
            ohits = [{"orf_id": oid, "hmm_name": "DEDD_Tnp_IS110", "hmm_acc": "PF01548", "evalue": float(o["hmm_evalue"]), "score": 0.0}]
        dstat = _classify_orf_domain_status(ohits)
        enriched.append({
            **{k: v for k, v in o.items() if k != "aa_seq"},
            "hmm_evalue": dstat["best_evalue"] if ohits else float(o.get("hmm_evalue", 1.0)),
            "pfam_hits": ohits,
            **dstat,
        })

    primary = [
        o for o in enriched
        if o["pfam_hits"] and float(o["best_evalue"]) <= primary_evalue and int(o.get("aa_len", 0)) >= primary_min_aa
    ]
    primary.sort(key=lambda o: (-int(o["is_dual_domain"]), float(o["best_evalue"]), -int(o.get("aa_len", 0))))
    for o in primary:
        o["qualifying_tier"] = "primary_e1e5_aa220"

    selected = list(primary[:max_orfs])
    if len(selected) < 2 and len(selected) < max_orfs:
        chosen_ids = {o["orf_id"] for o in selected}
        secondary = [
            o for o in enriched
            if o["orf_id"] not in chosen_ids
            and o["pfam_hits"]
            and float(o["best_evalue"]) <= fallback_evalue
            and int(o.get("aa_len", 0)) >= fallback_min_aa
        ]
        secondary.sort(key=lambda o: (-int(o["is_dual_domain"]), float(o["best_evalue"]), -int(o.get("aa_len", 0))))
        for o in secondary:
            if len(selected) >= max_orfs:
                break
            o["qualifying_tier"] = "secondary_e1e3_aa180"
            selected.append(o)

    if not selected:
        weak = [o for o in enriched if o["pfam_hits"]]
        if weak:
            weak.sort(key=lambda o: (float(o["best_evalue"]), -int(o.get("aa_len", 0))))
            weak[0]["qualifying_tier"] = "weak_pfam_fallback"
            selected = [weak[0]]

    return selected


def deterministic_boundary_beam_search(
    seq: str,
    contig_id: str,
    orf: dict[str, Any],
    side: str,
    init_cands: list[dict[str, Any]],
    cnn2d: Any,
    device: str,
    deltas: tuple[int, ...] = BEAM_DELTAS,
    min_len: int = 100,
    max_len: int = 450,
    target_info: dict[str, Any] | None = None,
    top_k: int = 3,
    s2_conf: str = "",
) -> list[dict[str, Any]]:
    """
    在候选 ORF 对应非编码侧翼内（严格不越过 ORF 编码边界、总长严格限 [100, 450] nt），
    围绕物理最优初始窗对 5' 与 3' 端执行受控网格微调（[-30,-15,0,+15,+30]），
    并保留兼顾 Top-1 物理最优与多样锚点（如 Step2/CNN1D 原点）的 Top-3 候选入袋。
    """
    seq_len = len(seq)
    orf_s, orf_e, strand = int(orf["start"]), int(orf["end"]), str(orf["strand"])
    use_left_of_orf = (strand == "+" and side == "LE") or (strand == "-" and side == "RE")
    bound_lo, bound_hi = (0, orf_s) if use_left_of_orf else (orf_e, seq_len)

    valid_inits = [
        c for c in init_cands
        if bound_lo <= int(c["rna_start"]) < int(c["rna_end"]) <= bound_hi
        and min_len <= (int(c["rna_end"]) - int(c["rna_start"])) <= max_len
    ]
    if not valid_inits:
        for c in init_cands:
            c.setdefault("beam_score", compute_beam_physical_score(c))
        return sorted(init_cands, key=lambda x: x["beam_score"], reverse=True)[:top_k]

    for c in valid_inits:
        if s2_conf and "s2_confidence" not in c:
            c["s2_confidence"] = s2_conf
        eff_conf = str(c.get("s2_confidence", s2_conf) or "")
        c["is_dna_anchor"] = is_dna_anchor_source(c.get("source", ""), side, eff_conf)
        c["beam_score"] = compute_beam_physical_score(c, s2_conf=eff_conf)

    # 仅扩展远端非编码边界（固定贴近 ORF 边界的端，防止 Med3p/5p 脱离转座酶接头）；
    # 同时从物理最优种子与主锚点种子（cnn1d_top1/ppo/subterminal_ir）各展开一次远端搜索。
    best_seed = max(valid_inits, key=lambda x: float(x["beam_score"]))
    anchor_seed = max(
        [
            c for c in valid_inits
            if any(tag in str(c.get("source", "")) for tag in ("minimap2", "high_conf", "subterminal_ir", "cnn1d_top1", "ppo_refined"))
        ] or [best_seed],
        key=lambda x: float(x["beam_score"]),
    )
    beam_roots = [best_seed]
    if (int(anchor_seed["rna_start"]), int(anchor_seed["rna_end"])) != (int(best_seed["rna_start"]), int(best_seed["rna_end"])):
        beam_roots.append(anchor_seed)

    seen_coords: dict[tuple[int, int], dict[str, Any]] = {
        (int(c["rna_start"]), int(c["rna_end"])): c for c in valid_inits
    }
    to_eval: list[tuple[int, int, str, float | None]] = []

    for root_c in beam_roots:
        bs, be = int(root_c["rna_start"]), int(root_c["rna_end"])
        if use_left_of_orf:
            prox_pinned = abs(be - orf_s) <= 25
            d_start_opts = deltas
            d_end_opts = (0,) if prox_pinned else tuple(d for d in deltas if abs(d) <= 15)
        else:
            prox_pinned = abs(bs - orf_e) <= 25
            d_start_opts = (0,) if prox_pinned else tuple(d for d in deltas if abs(d) <= 15)
            d_end_opts = deltas

        for d_start in d_start_opts:
            for d_end in d_end_opts:
                ns = bs + int(d_start)
                ne = be + int(d_end)
                if not (bound_lo <= ns < ne <= bound_hi):
                    continue
                wlen = ne - ns
                if not (min_len <= wlen <= max_len):
                    continue
                if (ns, ne) in seen_coords:
                    continue
                seen_coords[(ns, ne)] = {}
                to_eval.append((ns, ne, f"beam_grid({d_start:+d},{d_end:+d})", None))

    if to_eval:
        beam_cands = evaluate_windows_batch(
            seq=seq, contig_id=contig_id, orf_s=orf_s, orf_e=orf_e, strand=strand,
            side=side, coords=to_eval, cnn2d=cnn2d, device=device, target_info=target_info,
            s2_conf=s2_conf,
        )
        for c in beam_cands:
            seen_coords[(int(c["rna_start"]), int(c["rna_end"]))] = c

    all_cands = [c for c in seen_coords.values() if c]
    all_cands.sort(
        key=lambda c: (
            float(c.get("beam_score", 0.0)),
            1.0 - float((c.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0)),
        ),
        reverse=True,
    )

    # 选袋策略：Slot 0 放最高分物理窗；同时强制保留 Step2/IR/CNN1D/PPO 真实物理锚点以防止同一点微移变体占满 Top-3
    picked: list[dict[str, Any]] = [all_cands[0]]
    picked_coords = {(int(all_cands[0]["rna_start"]), int(all_cands[0]["rna_end"]))}

    anchor_cands = [
        c for c in valid_inits
        if (int(c["rna_start"]), int(c["rna_end"])) not in picked_coords
        and any(tag in str(c.get("source", "")) for tag in (
            "minimap2", "high_conf", "subterminal_ir_mm0", "subterminal_ir_mm1",
            "subterminal_ir_mm2", "cond_2mm", "cnn1d_top1", "ppo_refined",
        ))
    ]
    anchor_cands.sort(
        key=lambda c: (
            1 if is_dna_anchor_source(c.get("source", ""), side, s2_conf or str(c.get("s2_confidence", ""))) else 0,
            float(c.get("beam_score", 0.0)),
        ),
        reverse=True,
    )
    for anc in anchor_cands:
        if len(picked) >= top_k:
            break
        if all(abs(int(anc["rna_start"]) - int(p["rna_start"])) + abs(int(anc["rna_end"]) - int(p["rna_end"])) >= 10 for p in picked):
            picked.append(anc)
            picked_coords.add((int(anc["rna_start"]), int(anc["rna_end"])))

    for c in all_cands:
        if len(picked) >= top_k:
            break
        key_c = (int(c["rna_start"]), int(c["rna_end"]))
        if key_c not in picked_coords:
            picked.append(c)
            picked_coords.add(key_c)

    return picked


def _select_pre_beam_cnn2d(le_seeds: list[dict[str, Any]], re_seeds: list[dict[str, Any]]) -> dict[str, float] | None:
    """严格基于束搜索前正常尺度初始种子（优先 >=165 nt 避免短碎片偏倚）筛选主导侧翼 2D CNN 概率。"""
    if not le_seeds and not re_seeds:
        return None
    le_use = [c for c in le_seeds if int(c.get("rna_len", 0) or 0) >= 165] or le_seeds
    re_use = [c for c in re_seeds if int(c.get("rna_len", 0) or 0) >= 165] or re_seeds

    def _rank_s(c: dict[str, Any], side_k: str) -> tuple[int, float]:
        cp = c.get("cnn2d_probs") or {}
        return (1 if c.get("bridge_fold_valid") else 0, float(cp.get(side_k, 0.0)) + (1.0 - float(cp.get("FAKE_HAIRPIN", 1.0))))
    best_le = max(le_use, key=lambda c: _rank_s(c, "IS110_FOLD")) if le_use else None
    best_re = max(re_use, key=lambda c: _rank_s(c, "IS1111_FOLD")) if re_use else None
    if best_le and best_re:
        lq = float(best_le["cnn2d_probs"].get("IS110_FOLD", 0.0)) + (1.0 - float(best_le["cnn2d_probs"].get("FAKE_HAIRPIN", 1.0)))
        rq = float(best_re["cnn2d_probs"].get("IS1111_FOLD", 0.0)) + (1.0 - float(best_re["cnn2d_probs"].get("FAKE_HAIRPIN", 1.0)))
        return best_le["cnn2d_probs"] if lq >= rq else best_re["cnn2d_probs"]
    return (best_le or best_re)["cnn2d_probs"]  # type: ignore[index]


def build_single_orf_v7_1_profile(
    orf_idx: int,
    seq: str,
    contig_id: str,
    orf: dict[str, Any],
    s1_base: dict[str, Any],
    s2_base: dict[str, Any],
    esm_probs: dict[str, float],
    cnn1d: Any,
    cnn2d: Any,
    ppo: Any,
    fusion: BayesianMultimodalFusion,
    device: str,
) -> dict[str, Any]:
    """为单个合格转座酶 ORF 构建多源种子 + 边界束搜索 Top-3 候选袋 + 纯上游校准一致的贝叶斯后验。"""
    orf_s, orf_e, strand = int(orf["start"]), int(orf["end"]), str(orf["strand"])
    s1_orf = dict(s1_base)
    s1_orf["best_orf"] = {k: v for k, v in orf.items() if k != "pfam_hits"}
    s1_orf["best_orf"]["contig_id"] = contig_id
    s1_orf["esm2_probs"] = esm_probs
    s1_orf["top_hmm_hits"] = orf.get("pfam_hits") or s1_base.get("top_hmm_hits") or []

    ins_s0, ins_e0 = s2_base.get("insert_start"), s2_base.get("insert_end")
    best_base_orf = s1_base.get("best_orf") or {}
    is_base_best_orf = (
        orf_idx == 0
        or (
            best_base_orf
            and int(best_base_orf.get("start", -1)) == orf_s
            and int(best_base_orf.get("end", -1)) == orf_e
            and str(best_base_orf.get("strand", "")) == strand
        )
    )
    s2_covers_orf = (
        ins_s0 is not None
        and ins_e0 is not None
        and int(ins_s0) - 80 <= orf_s
        and orf_e <= int(ins_e0) + 80
    )
    if is_base_best_orf or s2_covers_orf:
        s2_orf = dict(s2_base)
    else:
        ir_scan = scan_is1111_subterminal_ir(seq, orf_s, orf_e, strand, max_mismatches=2)
        if ir_scan.get("found") and int(ir_scan.get("mismatches", 2)) <= 1:
            s2_orf = {
                "method": "subterminal_ir_high_conf_multi_orf",
                "confidence": "subterminal_ir_high_conf",
                "empty_site_hits": 0,
                "insert_start": ir_scan.get("est_insert_start"),
                "insert_end": ir_scan.get("est_insert_end"),
                "le_len": ir_scan.get("le_len"),
                "re_len": ir_scan.get("re_len"),
                "subterminal_ir": ir_scan,
            }
        else:
            s2_orf = {
                "method": "multi_orf_local_scan",
                "confidence": "low_ir_noisy_fallback" if ir_scan.get("found") else "no_empty_site_or_ir",
                "empty_site_hits": 0,
                "insert_start": None,
                "insert_end": None,
                "le_len": ir_scan.get("le_len") if ir_scan.get("found") else None,
                "re_len": ir_scan.get("re_len") if ir_scan.get("found") else None,
                "subterminal_ir": ir_scan,
            }

    le_seeds: list[dict[str, Any]] = []
    re_seeds: list[dict[str, Any]] = []
    le_top3: list[dict[str, Any]] = []
    re_top3: list[dict[str, Any]] = []

    with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as tf:
        tf.write(f">{contig_id}\n{seq}\n")
        tmp_fa = tf.name

    try:
        for side in ("LE", "RE"):
            coord_seeds: list[tuple[int, int, str, float | None]] = []
            seen_s: set[tuple[int, int]] = set()

            s3_b = extract_candidate_rna_window(tmp_fa, s1_orf, s2_orf, ncr_side=side, search_window=260)
            rs_b, re_b = int(s3_b["rna_start"]), int(s3_b["rna_end"])
            seen_s.add((rs_b, re_b))
            coord_seeds.append((rs_b, re_b, str(s2_orf.get("method", "window_260")), None))

            ir_sub = s2_orf.get("subterminal_ir") or {}
            if ir_sub.get("found") and ir_sub.get("est_insert_start") is not None and ir_sub.get("est_insert_end") is not None:
                is_s, is_e = int(ir_sub["est_insert_start"]), int(ir_sub["est_insert_end"])
                ir_rs, ir_re = ((is_s, orf_s) if strand == "+" else (orf_e, is_e)) if side == "LE" else ((orf_e, is_e) if strand == "+" else (is_s, orf_s))
                if 100 <= (ir_re - ir_rs) <= 450 and (ir_rs, ir_re) not in seen_s:
                    seen_s.add((ir_rs, ir_re))
                    coord_seeds.append((ir_rs, ir_re, f"subterminal_ir_mm{ir_sub.get('mismatches', 2)}", None))

            c1_wins = orient_and_cnn1d_windows(cnn1d, seq, orf_s, orf_e, strand, side, device=device)
            for idx_w, w in enumerate(c1_wins[:2]):
                rs, re_pos = int(w["rna_start"]), int(w["rna_end"])
                if (rs, re_pos) not in seen_s:
                    seen_s.add((rs, re_pos))
                    coord_seeds.append((rs, re_pos, f"cnn1d_top{idx_w + 1}", w.get("cnn1d_score")))

            if ppo is not None and coord_seeds:
                init_c1 = next((c for c in coord_seeds if c[2].startswith("cnn1d")), coord_seeds[0])
                p_rs, p_re = ppo_refine_window(
                    ppo, cnn1d, seq, orf_s, orf_e, strand, side,
                    int(init_c1[0]), int(init_c1[1]), device=device,
                )
                if 100 <= (p_re - p_rs) <= 450 and (p_rs, p_re) not in seen_s:
                    seen_s.add((p_rs, p_re))
                    coord_seeds.append((p_rs, p_re, "ppo_refined", None))

            s2_conf_orf = str(s2_orf.get("confidence", "") or "")
            seed_cands = evaluate_windows_batch(
                seq=seq, contig_id=contig_id, orf_s=orf_s, orf_e=orf_e, strand=strand,
                side=side, coords=coord_seeds, cnn2d=cnn2d, device=device, s2_conf=s2_conf_orf,
            )
            bag_top3 = deterministic_boundary_beam_search(
                seq=seq, contig_id=contig_id, orf=orf, side=side, init_cands=seed_cands,
                cnn2d=cnn2d, device=device, deltas=BEAM_DELTAS, min_len=100, max_len=450, top_k=3,
                s2_conf=s2_conf_orf,
            )
            if side == "LE":
                le_seeds = seed_cands
                le_top3 = bag_top3
            else:
                re_seeds = seed_cands
                re_top3 = bag_top3
    finally:
        Path(tmp_fa).unlink(missing_ok=True)

    # 严格使用束搜索前的初始种子 2D CNN 证据进行贝叶斯分类融合（与 val_60 校准保持严格分布一致）
    best_cnn2d = _select_pre_beam_cnn2d(le_seeds, re_seeds)
    bayes = fusion.fuse(
        esm2_probs=esm_probs,
        ir_info=s2_orf.get("subterminal_ir"),
        le_len=s2_orf.get("le_len"),
        re_len=s2_orf.get("re_len"),
        cnn2d_probs=best_cnn2d,
        has_pfam_hit=bool(s1_orf.get("top_hmm_hits")),
        protein_pident=s1_base.get("max_protein_pident"),
    )

    return {
        "orf_idx": int(orf_idx),
        "contig_id": contig_id,
        "orf": {k: v for k, v in orf.items() if k != "pfam_hits"},
        "domain_status": orf.get("domain_status", "NONE"),
        "is_dual_domain": bool(orf.get("is_dual_domain")),
        "qualifying_tier": orf.get("qualifying_tier", "unknown"),
        "step1": s1_orf,
        "step2": s2_orf,
        "bayesian_fusion": bayes,
        "le_candidates": le_top3,
        "re_candidates": re_top3,
    }


def build_v7_1_multi_orf_profiles(
    item: dict[str, Any],
    seq: str,
    cnn1d: Any,
    cnn2d: Any,
    ppo: Any,
    fusion: BayesianMultimodalFusion,
    device: str,
    esm2_adapter: str = "models/esm2_650m_lora_best",
    hmm_path: str = DEFAULT_HMM_PATH,
    max_orfs: int = 3,
) -> list[dict[str, Any]]:
    """为基因座内所有合格 Pfam ORF 构建 v7.1 并行 LE/RE Top-3 候选袋档案。"""
    s1 = item["step1"]
    s2 = item["step2"]
    contig_id = item["contig_id"]

    qual_orfs = scan_qualifying_orfs(
        seq=seq, contig_id=contig_id, step1_cache=s1, hmm_path=hmm_path, max_orfs=max_orfs,
    )
    if not qual_orfs:
        bayes = fusion.fuse(
            esm2_probs=s1.get("esm2_probs") or {"OTHER_OR_NEG": 0.98, "IS110": 0.01, "IS1111": 0.01},
            ir_info=s2.get("subterminal_ir"),
            le_len=s2.get("le_len"),
            re_len=s2.get("re_len"),
            cnn2d_probs=None,
            has_pfam_hit=False,
        )
        return [{
            "orf_idx": 0,
            "contig_id": contig_id,
            "orf": {"orf_id": "none", "start": 0, "end": 0, "strand": "+", "aa_len": 0},
            "domain_status": "NONE",
            "is_dual_domain": False,
            "qualifying_tier": "no_pfam_negative",
            "step1": s1,
            "step2": s2,
            "bayesian_fusion": bayes,
            "le_candidates": [],
            "re_candidates": [],
        }]

    best_cached_id = (s1.get("best_orf") or {}).get("orf_id")
    best_cached_coords = (
        int((s1.get("best_orf") or {}).get("start", -1)),
        int((s1.get("best_orf") or {}).get("end", -1)),
        str((s1.get("best_orf") or {}).get("strand", "")),
    )

    profiles: list[dict[str, Any]] = []
    for o_idx, orf in enumerate(qual_orfs):
        matches_cached_best = (
            s1.get("esm2_probs") is not None
            and (
                orf.get("orf_id") == best_cached_id
                or (int(orf["start"]), int(orf["end"]), str(orf["strand"])) == best_cached_coords
            )
        )
        if matches_cached_best:
            esm_p = s1["esm2_probs"]
        elif Path(esm2_adapter).exists():
            dna_sub = seq[int(orf["start"]) : int(orf["end"])]
            if orf.get("strand") == "-":
                dna_sub = str(Seq(dna_sub).reverse_complement())
            aa_seq = str(Seq(dna_sub).translate()).rstrip("*")
            esm_p = _score_with_esm2_lora(aa_seq, esm2_adapter)
        else:
            esm_p = s1.get("esm2_probs") or {"OTHER_OR_NEG": 0.98, "IS110": 0.01, "IS1111": 0.01}

        profiles.append(
            build_single_orf_v7_1_profile(
                orf_idx=o_idx, seq=seq, contig_id=contig_id, orf=orf,
                s1_base=s1, s2_base=s2, esm_probs=esm_p,
                cnn1d=cnn1d, cnn2d=cnn2d, ppo=ppo, fusion=fusion, device=device,
            )
        )
    return profiles


def select_best_nollm_v7_1_locus(
    profiles: list[dict[str, Any]],
    contig_id: str,
) -> tuple[int, dict[str, Any], dict[str, Any] | None]:
    """
    v7.1-NoLLM（0% API）多拷贝 + 束搜索联合择优：
    在所有 qualifying ORF 上比较贝叶斯主推路线对应侧翼的物理最优 Top-1 窗，返回 (orf_idx, answer_dict, cand_dict)。
    """
    scored_choices: list[tuple[tuple[int, float], int, dict[str, Any], dict[str, Any] | None]] = []
    for prof in profiles:
        o_idx = int(prof["orf_idx"])
        bayes = prof["bayesian_fusion"]
        route = bayes["recommended_route"]
        s1 = prof["step1"]
        if route == "NEGATIVE" or not s1.get("top_hmm_hits"):
            ans = {
                "is_valid_is": False,
                "assigned_route": "NEGATIVE",
                "contig_id": contig_id,
                "strand": None,
                "ncr_side": None,
                "rna_start": None,
                "rna_end": None,
                "rna_len": None,
            }
            p_neg = float(bayes["posterior"].get("OTHER_OR_NEG", 0.0))
            scored_choices.append(((1, round(p_neg * 1.5 + 1.0, 6)), o_idx, ans, None))
            continue

        side = "RE" if route == "IS1111" else "LE"
        bag = prof["re_candidates"] if side == "RE" else prof["le_candidates"]
        if not bag:
            ans = {
                "is_valid_is": False,
                "assigned_route": "NEGATIVE",
                "contig_id": contig_id,
                "strand": None,
                "ncr_side": None,
                "rna_start": None,
                "rna_end": None,
                "rna_len": None,
            }
            scored_choices.append(((1, 1.5), o_idx, ans, None))
            continue

        c0 = bag[0]
        s2_conf = str(prof["step2"].get("confidence", ""))
        high_dna_tags = ("minimap2", "high_conf", "subterminal_ir_mm0", "subterminal_ir_mm1")
        cond_dna_tags = high_dna_tags + (("subterminal_ir_mm2", "cond_2mm") if side == "RE" else ())
        if s2_conf in ("high", "medium", "subterminal_ir_high_conf"):
            exact_s2 = next(
                (c for c in bag if c.get("bridge_fold_valid") and any(tag in str(c.get("source", "")) for tag in high_dna_tags)),
                None,
            )
            if exact_s2 is not None:
                c0 = exact_s2
        elif s2_conf == "subterminal_ir_cond_2mm" and side == "RE":
            exact_s2 = next(
                (c for c in bag if c.get("bridge_fold_valid") and any(tag in str(c.get("source", "")) for tag in cond_dna_tags)),
                None,
            )
            if exact_s2 is not None:
                c0 = exact_s2
        else:
            # 无强 DNA 锚点时：优先信任经过 1D-CNN Top1 / PPO 锚定 ORF 边界的正常尺度候选，
            # 仅当束搜索变体也在正常尺度 (>=185 nt) 且假发夹率显著下降 (>=0.12) 时采用
            anchor_c = next(
                (
                    c for c in bag
                    if c.get("bridge_fold_valid")
                    and (str(c.get("source", "")) == "cnn1d_top1" or str(c.get("source", "")) == "ppo_refined")
                ),
                None,
            )
            if anchor_c is not None and c0 is not anchor_c:
                fake_c0 = float((c0.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0))
                fake_anc = float((anchor_c.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0))
                if not ((fake_anc - fake_c0) >= 0.12 and int(c0.get("rna_len", 0) or 0) >= 185 and c0.get("bridge_fold_valid")):
                    c0 = anchor_c

        p_route = float(bayes["posterior"].get(route, 0.0))
        b_score = float(c0.get("beam_score", compute_beam_physical_score(c0)))
        dual_bonus = 0.15 if prof.get("is_dual_domain") else 0.0
        # 若主 ORF (orf_idx=0) 获高置信或 2-mm DNA 锚定，稳健保持主拷贝，防止微弱波动误跳次拷贝
        if o_idx == 0 and s2_conf in ("high", "medium", "subterminal_ir_high_conf"):
            primary_s2_bonus = 0.60
        elif o_idx == 0 and s2_conf == "subterminal_ir_cond_2mm":
            primary_s2_bonus = 0.35
        elif o_idx == 0:
            primary_s2_bonus = 0.10
        else:
            primary_s2_bonus = 0.0
        joint = p_route * 1.5 + b_score + dual_bonus + primary_s2_bonus
        fake_c0 = float((c0.get("cnn2d_probs") or {}).get("FAKE_HAIRPIN", 1.0))
        tier = 2 if (c0.get("bridge_fold_valid") and fake_c0 < 0.72) else 0
        ans = {
            "is_valid_is": True,
            "assigned_route": route,
            "contig_id": c0["contig_id"],
            "strand": c0["strand"],
            "ncr_side": side,
            "rna_start": int(c0["rna_start"]),
            "rna_end": int(c0["rna_end"]),
            "rna_len": int(c0["rna_len"]),
        }
        scored_choices.append(((tier, round(joint, 6)), o_idx, ans, c0))

    scored_choices.sort(key=lambda x: x[0], reverse=True)
    _, best_idx, best_ans, best_cand = scored_choices[0]
    return best_idx, best_ans, best_cand
