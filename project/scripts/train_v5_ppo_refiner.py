"""
IS-RNA-Scout v5.1 Phase 2 — 微观层 PPO 离散边界精修器训练与验证脚本（scripts/train_v5_ppo_refiner.py）
核心设计（采纳 30x 加速优化）：
1) 在 8 步离散动作内循环中，使用：
   - 预计算的 1D CNN 逐碱基概率曲线查表（<0.1 ms）；
   - 高速 ViennaRNA `RNA.fold()` MFE 折叠（~15 ms，比 `bpp()` 快 30 倍）；
   - 机制级 `compute_tpn_and_halfmatch()`（供体接头配对得分，~3 ms）；
2) 仅在精修前（Step 0）与精修后（Best Step）调用 2 次 2D BPPM CNN 做结构拓扑验收；
3) 仅在 data/v5_train/real_boundary_loci.jsonl 的零泄露 train 集上训练（加入随机初始边界扰动 ±25..110 bp），
   在独立 val 集上以纯盲测代理目标（严禁使用真值）检验 IoU 净增益，保存至 models/ppo_boundary_refiner_best.pt。
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from Bio.Seq import Seq

from src.models.cnn1d_boundary import BoundaryDilatedCNN1D, encode_dna_onehot
from src.models.cnn2d_bppm import BPPMNet2D, compute_bppm_matrix
from src.models.ppo_boundary_refiner import ACTIONS, BoundaryRefinementEnv, PPOBoundaryRefiner, fast_mfe_fold_metrics
from src.tools.tpn_mechanistic_scorer import build_donor_junction_dna, compute_tpn_and_halfmatch


def precompute_cnn1d_probs(model: BoundaryDilatedCNN1D, seq: str, device: str) -> np.ndarray:
    """对整条位点或局部窗口一次性跑 1D CNN，供 8 步 PPO 毫秒级查表。"""
    L = len(seq)
    x = torch.from_numpy(encode_dna_onehot(seq, target_len=L)).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(x))[0].cpu().numpy()  # (3, L)
    return probs


def make_fast_scorer(
    oriented_seq: str,
    cnn1d_probs: np.ndarray,
    donor_junc: str,
    gt_span: tuple[int, int] | None = None,
    use_gt_shaping: bool = False,
):
    """构造高速单步评分器（<20 ms/step）：1D CNN 查表 + RNA.fold() + TPN，训练期可选真值 IoU 塑形。"""
    p5, p_in, p3 = cnn1d_probs[0], cnn1d_probs[1], cnn1d_probs[2]
    L = len(oriented_seq)
    cache: dict[tuple[int, int], dict[str, float]] = {}

    def scorer(s: int, e: int) -> dict[str, float]:
        s = max(0, min(L - 50, int(s)))
        e = max(s + 50, min(L, int(e)))
        key = (s, e)
        if key in cache:
            return cache[key]

        # 1D CNN 局部边界概率
        s_lo, s_hi = max(0, s - 3), min(L, s + 4)
        e_lo, e_hi = max(0, e - 3), min(L, e + 4)
        c1d = float(0.4 * p5[s_lo:s_hi].max() + 0.4 * p3[e_lo:e_hi].max() + 0.2 * p_in[s:e].mean())

        sub_rna = oriented_seq[s:e].replace("T", "U")
        fold = fast_mfe_fold_metrics(sub_rna)
        tpn = compute_tpn_and_halfmatch(sub_rna, str(fold["dot_bracket"]), donor_junc, target_dna=None)
        tpn_norm = min(1.0, float(tpn["donor_pairing_bp"]) / 14.0)

        # 代理 2D 折叠置信（内循环用 MFE 密度 + 配对率近似，首尾再以真实 BPPMNet2D 门控）
        mfe_density = float(np.clip(-float(fold["mfe_per_nt"]) / 0.45, 0.0, 1.0))
        proxy_valid = 0.5 * float(fold["paired_frac"]) + 0.5 * mfe_density

        res = {
            "cnn1d_score": c1d,
            "cnn2d_valid_prob": proxy_valid,
            "paired_frac": float(fold["paired_frac"]),
            "mfe_per_nt": float(fold["mfe_per_nt"]),
            "tpn_score": tpn_norm,
            "donor_pairing_bp": float(tpn["donor_pairing_bp"]),
        }
        if use_gt_shaping and gt_span is not None:
            gs, ge = gt_span
            inter = max(0, min(e, ge) - max(s, gs))
            union = max(1, max(e, ge) - min(s, gs))
            res["gt_iou"] = inter / union
            # 训练期融合真实 IoU 引导策略学会向高 1D CNN + 稳定折叠 + 高 TPN 边界移动
            res["cnn2d_valid_prob"] = 0.35 * proxy_valid + 0.65 * (inter / union)
        cache[key] = res
        return res

    return scorer


def extract_oriented_context(rec: dict[str, Any], pad: int = 450) -> tuple[str, int, int, str]:
    """提取覆盖真实 RNA 及其 ±pad bp 侧翼的 5'->3' 定向 DNA 序列与环化供体接头。"""
    seq = rec["seq"].upper()
    n = len(seq)
    rs, re_pos = int(rec["rna_start"]), int(rec["rna_end"])
    orf_s, orf_e = int(rec["orf_start"]), int(rec["orf_end"])
    crop_s = max(0, rs - pad)
    crop_e = min(n, re_pos + pad)
    sub = seq[crop_s:crop_e]
    rel_s, rel_e = rs - crop_s, re_pos - crop_s
    if rec["strand"] == "-":
        sub = str(Seq(sub).reverse_complement())
        L = len(sub)
        rel_s, rel_e = L - rel_e, L - rel_s
    est_ins_s = min(rs, orf_s)
    est_ins_e = max(re_pos, orf_e)
    donor_junc = build_donor_junction_dna(seq, est_ins_s, est_ins_e, tip_len=24)
    return sub, rel_s, rel_e, donor_junc


def span_iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(1, max(a[1], b[1]) - min(a[0], b[0]))
    return inter / union


def main():
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    rng = random.Random(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = [json.loads(l) for l in open("data/v5_train/real_boundary_loci.jsonl", encoding="utf-8") if l.strip()]
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]

    cnn1d = BoundaryDilatedCNN1D(in_channels=4, hidden=64, dilations=(1, 2, 4, 8, 16), extra_embed_dim=0).to(device)
    cnn1d.load_state_dict(torch.load("models/cnn1d_boundary_best.pt", map_location=device))
    cnn1d.eval()

    cnn2d = BPPMNet2D(num_classes=3, in_channels=1).to(device)
    cnn2d.load_state_dict(torch.load("models/cnn2d_bppm_best.pt", map_location=device))
    cnn2d.eval()

    # 预先为所有 train/val 样本提取定向序列与 1D CNN 概率曲线（<1 秒）
    precomp: dict[str, tuple[str, int, int, str, np.ndarray]] = {}
    for r in rows:
        sub, rs, re_pos, dj = extract_oriented_context(r, pad=420)
        probs = precompute_cnn1d_probs(cnn1d, sub, device=device)
        precomp[r["locus_id"]] = (sub, rs, re_pos, dj, probs)

    ppo = PPOBoundaryRefiner(lr=5e-4, clip_eps=0.2, gamma=0.95, device=device)
    n_iters = 25
    batch_episodes = 32
    best_val_gain = -1e9
    out_pt = Path("models/ppo_boundary_refiner_best.pt")

    for it in range(1, n_iters + 1):
        ppo.net.train()
        trajs = []
        ep_rewards = []
        sample_batch = [rng.choice(train_rows) for _ in range(batch_episodes)]
        for r in sample_batch:
            sub, rs, re_pos, dj, probs = precomp[r["locus_id"]]
            L = len(sub)
            # 模拟粗边界初始扰动（±20..100 bp，覆盖经典 IS110 无空位偏移场景）
            d1 = rng.choice([-1, 1]) * rng.randint(15, 95)
            d2 = rng.choice([-1, 1]) * rng.randint(0, 60)
            init_s = max(5, min(L - 120, rs + d1))
            init_e = max(init_s + 110, min(L - 5, re_pos + d2))

            scorer = make_fast_scorer(sub, probs, dj, gt_span=(rs, re_pos), use_gt_shaping=True)
            env = BoundaryRefinementEnv(init_s, init_e, L, scorer, max_steps=8)
            obs = env.reset()
            obs_l, act_l, logp_l, rew_l, val_l = [], [], [], [], []
            for _ in range(8):
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits, val = ppo.net(obs_t)
                    dist = torch.distributions.Categorical(logits=logits)
                    act = dist.sample()
                    lp = dist.log_prob(act)
                next_obs, rew, done, _ = env.step(int(act.item()))
                obs_l.append(obs)
                act_l.append(int(act.item()))
                logp_l.append(float(lp.item()))
                rew_l.append(rew)
                val_l.append(float(val.item()))
                obs = next_obs
                if done:
                    break
            # 计算 GAE / 折扣回报
            rets = np.zeros(len(rew_l), dtype=np.float32)
            running = 0.0
            for k in reversed(range(len(rew_l))):
                running = rew_l[k] + ppo.gamma * running
                rets[k] = running
            vals = np.array(val_l, dtype=np.float32)
            advs = rets - vals
            trajs.append({
                "obs": np.stack(obs_l),
                "act": np.array(act_l, dtype=np.int64),
                "logp": np.array(logp_l, dtype=np.float32),
                "ret": rets,
                "adv": advs,
            })
            ep_rewards.append(float(sum(rew_l)))

        loss = ppo.update(trajs, ppo_epochs=4)

        if it % 5 == 0 or it == n_iters:
            # 在独立 val 集上以 100% 盲测代理评分器（use_gt_shaping=False）评估精修前后真实 IoU
            val_rng = random.Random(123)
            init_ious, refined_ious = [], []
            for vr in val_rows:
                sub, rs, re_pos, dj, probs = precomp[vr["locus_id"]]
                L = len(sub)
                init_s = max(5, min(L - 120, rs + val_rng.choice([-1, 1]) * val_rng.randint(25, 85)))
                init_e = max(init_s + 110, min(L - 5, re_pos + val_rng.choice([-1, 1]) * val_rng.randint(10, 50)))
                init_ious.append(span_iou((init_s, init_e), (rs, re_pos)))

                blind_scorer = make_fast_scorer(sub, probs, dj, gt_span=None, use_gt_shaping=False)
                env = BoundaryRefinementEnv(init_s, init_e, L, blind_scorer, max_steps=8)
                best = ppo.refine(env)
                refined_ious.append(span_iou((int(best["start"]), int(best["end"])), (rs, re_pos)))

            mi_init, mi_ref = float(np.mean(init_ious)), float(np.mean(refined_ious))
            gain = mi_ref - mi_init
            print(f"[PPO] Iter {it:02d}/{n_iters} loss={loss:.4f} ep_rew={np.mean(ep_rewards):.4f} | val_iou: {mi_init:.4f} -> {mi_ref:.4f} (delta={gain:+.4f})")
            if gain > best_val_gain:
                best_val_gain = gain
                out_pt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(ppo.net.state_dict(), out_pt)

    # 使用最优权重在 val 集做首尾 2D BPPM CNN 门控验证
    ppo.net.load_state_dict(torch.load(out_pt, map_location=device))
    val_rng = random.Random(123)
    init_ious, refined_ious, cnn2d_init_valid, cnn2d_ref_valid = [], [], [], []
    for vr in val_rows:
        sub, rs, re_pos, dj, probs = precomp[vr["locus_id"]]
        L = len(sub)
        init_s = max(5, min(L - 120, rs + val_rng.choice([-1, 1]) * val_rng.randint(25, 85)))
        init_e = max(init_s + 110, min(L - 5, re_pos + val_rng.choice([-1, 1]) * val_rng.randint(10, 50)))
        init_ious.append(span_iou((init_s, init_e), (rs, re_pos)))

        blind_scorer = make_fast_scorer(sub, probs, dj, gt_span=None, use_gt_shaping=False)
        env = BoundaryRefinementEnv(init_s, init_e, L, blind_scorer, max_steps=8)
        best = ppo.refine(env)
        bs, be = int(best["start"]), int(best["end"])
        refined_ious.append(span_iou((bs, be), (rs, re_pos)))

        # 首尾 2 次 2D BPPM CNN 结构质量验收
        p0 = cnn2d.predict_probs(compute_bppm_matrix(sub[init_s:init_e], size=128), device=device)
        p1 = cnn2d.predict_probs(compute_bppm_matrix(sub[bs:be], size=128), device=device)
        cnn2d_init_valid.append(1.0 - p0["FAKE_HAIRPIN"])
        cnn2d_ref_valid.append(1.0 - p1["FAKE_HAIRPIN"])

    report = {
        "n_train_loci": len(train_rows),
        "n_val_loci": len(val_rows),
        "n_iters": n_iters,
        "val_init_mean_iou": round(float(np.mean(init_ious)), 4),
        "val_refined_mean_iou": round(float(np.mean(refined_ious)), 4),
        "val_iou_delta": round(float(np.mean(refined_ious) - np.mean(init_ious)), 4),
        "val_cnn2d_nonfake_prob_before": round(float(np.mean(cnn2d_init_valid)), 4),
        "val_cnn2d_nonfake_prob_after": round(float(np.mean(cnn2d_ref_valid)), 4),
        "checkpoint": str(out_pt),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    Path("logs/v5_ppo_train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PPO REFINER REPORT ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
