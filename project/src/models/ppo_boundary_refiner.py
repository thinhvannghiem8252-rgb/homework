"""
IS-RNA-Scout v5.0 — 微观层 PPO（Proximal Policy Optimization）边界精修智能体
核心职责：
在 DeepSeek-7B 选定目标 ORF 与 LE/RE 侧翼并给出粗边界 [start, end) 后，
在局部邻域执行最多 8 步离散动作精修（5'/3' ±5/20 bp 或 STOP），
最大化 [1D CNN 边界概率 + 2D BPPM 真实拓扑概率 + 折叠自由能密度] 复合目标。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIONS = (
    (0, 0),      # 0: STOP
    (-20, 0),    # 1: 5' left 20 bp
    (-5, 0),     # 2: 5' left 5 bp
    (5, 0),      # 3: 5' right 5 bp
    (20, 0),     # 4: 5' right 20 bp
    (0, -20),    # 5: 3' left 20 bp
    (0, -5),     # 6: 3' left 5 bp
    (0, 5),      # 7: 3' right 5 bp
    (0, 20),     # 8: 3' right 20 bp
)


def fast_mfe_fold_metrics(rna_seq: str) -> dict[str, float | str]:
    """
    v5.1 高速内循环折叠引擎：调用 ViennaRNA `RNA.fold()` (~15 ms，比 `bpp()` 快 30 倍)，
    避免在 PPO 8 步离散动作循环内反复运行 O(L^3) 配分函数。
    """
    seq_u = rna_seq.upper().replace("T", "U")
    if len(seq_u) < 20:
        return {"dot_bracket": "." * len(seq_u), "mfe_kcal_mol": 0.0, "paired_frac": 0.0, "mfe_per_nt": 0.0}
    try:
        import RNA  # type: ignore

        db, mfe = RNA.fold(seq_u)
    except Exception:
        db, mfe = "." * len(seq_u), 0.0
    n_pairs = db.count("(") + db.count(")")
    paired_frac = n_pairs / max(1, len(db))
    return {
        "dot_bracket": db,
        "mfe_kcal_mol": float(mfe),
        "paired_frac": round(float(paired_frac), 4),
        "mfe_per_nt": round(float(mfe) / max(1, len(db)), 4),
    }


@dataclass
class RefineState:
    start: int
    end: int
    contig_len: int
    step: int
    max_steps: int = 8
    min_len: int = 100
    max_len: int = 450


class BoundaryRefinementEnv:
    """离散边界精修 MDP 环境：接受外部评分回调 scorer(start, end) -> dict。"""

    def __init__(self, init_start: int, init_end: int, contig_len: int, scorer: Callable[[int, int], dict[str, float]], max_steps: int = 8):
        self.init_start = init_start
        self.init_end = init_end
        self.contig_len = contig_len
        self.scorer = scorer
        self.max_steps = max_steps
        self.state = RefineState(init_start, init_end, contig_len, 0, max_steps)
        self.prev_score = 0.0

    def _obs(self, metrics: dict[str, float]) -> np.ndarray:
        wlen = self.state.end - self.state.start
        tpn_val = float(metrics.get("tpn_score", metrics.get("duplex_score", 0.0)))
        return np.array([
            float(metrics.get("cnn1d_score", 0.5)),
            float(metrics.get("cnn2d_valid_prob", 0.5)),
            float(metrics.get("paired_frac", 0.5)),
            float(np.clip(-metrics.get("mfe_per_nt", -0.25), 0.0, 1.0)),
            float(np.clip(tpn_val, 0.0, 1.0)),
            float((wlen - 100.0) / 350.0),
            float((self.state.start - self.init_start) / 200.0),
            float((self.state.end - self.init_end) / 200.0),
            float(self.state.step / max(1, self.max_steps)),
            1.0 if (100 <= wlen <= 450) else 0.0,
        ], dtype=np.float32)

    def _composite(self, m: dict[str, float]) -> float:
        wlen = self.state.end - self.state.start
        len_pen = 0.0 if (100 <= wlen <= 450) else -1.5
        tpn_val = float(np.clip(m.get("tpn_score", m.get("duplex_score", 0.0)), 0.0, 1.0))
        return (
            0.35 * float(m.get("cnn1d_score", 0.5))
            + 0.30 * float(m.get("cnn2d_valid_prob", 0.5))
            + 0.20 * float(m.get("paired_frac", 0.5))
            + 0.15 * tpn_val
            + len_pen
        )

    def reset(self) -> np.ndarray:
        self.state = RefineState(self.init_start, self.init_end, self.contig_len, 0, self.max_steps)
        m = self.scorer(self.state.start, self.state.end)
        self.prev_score = self._composite(m)
        return self._obs(m)

    def step(self, action_idx: int) -> tuple[np.ndarray, float, bool, dict[str, float]]:
        ds, de = ACTIONS[int(action_idx)]
        self.state.step += 1
        done = (action_idx == 0) or (self.state.step >= self.max_steps)

        if action_idx != 0:
            ns = max(0, min(self.contig_len - 50, self.state.start + ds))
            ne = max(ns + 50, min(self.contig_len, self.state.end + de))
            self.state.start, self.state.end = ns, ne

        m = self.scorer(self.state.start, self.state.end)
        cur_score = self._composite(m)
        reward = (cur_score - self.prev_score) - (0.01 if action_idx != 0 else 0.0)
        self.prev_score = cur_score
        return self._obs(m), float(reward), done, {"start": self.state.start, "end": self.state.end, "score": cur_score}


class ActorCriticNet(nn.Module):
    def __init__(self, obs_dim: int = 10, hidden: int = 64, n_actions: int = len(ACTIONS)):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        return self.actor(h), self.critic(h).squeeze(-1)


class PPOBoundaryRefiner:
    """轻量 Clipped-PPO 边界精修训练与推理封装。"""

    def __init__(self, lr: float = 3e-4, clip_eps: float = 0.2, gamma: float = 0.95, device: str = "cpu"):
        self.device = device
        self.net = ActorCriticNet().to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.clip_eps = clip_eps
        self.gamma = gamma

    def update(self, trajectories: list[dict[str, np.ndarray]], ppo_epochs: int = 4) -> float:
        obs = torch.from_numpy(np.concatenate([t["obs"] for t in trajectories])).to(self.device)
        act = torch.from_numpy(np.concatenate([t["act"] for t in trajectories])).long().to(self.device)
        old_logp = torch.from_numpy(np.concatenate([t["logp"] for t in trajectories])).to(self.device)
        ret = torch.from_numpy(np.concatenate([t["ret"] for t in trajectories])).to(self.device)
        adv = torch.from_numpy(np.concatenate([t["adv"] for t in trajectories])).to(self.device)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        last_loss = 0.0
        for _ in range(ppo_epochs):
            logits, val = self.net(obs)
            dist = torch.distributions.Categorical(logits=logits)
            new_logp = dist.log_prob(act)
            ratio = torch.exp(new_logp - old_logp)
            s1 = ratio * adv
            s2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
            policy_loss = -torch.min(s1, s2).mean()
            value_loss = F.mse_loss(val, ret)
            entropy = dist.entropy().mean()
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            last_loss = float(loss.item())
        return last_loss

    @torch.no_grad()
    def refine(self, env: BoundaryRefinementEnv) -> dict[str, int | float]:
        self.net.eval()
        obs = env.reset()
        best = {"start": env.state.start, "end": env.state.end, "score": env.prev_score}
        for _ in range(env.max_steps):
            logits, _ = self.net(torch.from_numpy(obs).unsqueeze(0).to(self.device))
            act = int(torch.argmax(logits, dim=-1).item())
            obs, _, done, info = env.step(act)
            if info["score"] > best["score"]:
                best = {"start": int(info["start"]), "end": int(info["end"]), "score": float(info["score"])}
            if done:
                break
        return best
