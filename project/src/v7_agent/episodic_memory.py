"""
IS-RNA-Scout v7.x — 轻量级跨位点情景记忆模块（Episodic & Procedural Memory）。

解决两个真实痛点：
1. 同基因组多拷贝冗余记忆（Locus Signature Memory）：
   对已确证的阳性系统按 (assembly, protein_sha1) 建立签名索引；同一基因组再次遇到完全相同蛋白拷贝
   （如 Pseudomonas bambusae 中的 L2_01227/L2_01229/L2_01231）时快速命中记忆、标注 paralog_of，
   并交由调用方对新拷贝实际基因组侧翼做毫秒级 verifier 物理复核（区分完好活性拷贝与侧翼截短退化拷贝），
   兼顾提速、去重与生物学严谨性。
2. 失败模式反思记忆（Failure Reflection Memory）：
   将 verifier.py 拦截后经特定工具链成功自修复的轨迹沉淀为结构化经验，
   在后续疑难位点进入 Guarded ReAct 时按特征标签检索 Top-K 经验注入上下文。
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any


def compute_protein_sha1(aa_seq: str) -> str:
    """计算蛋白氨基酸序列的标准化 SHA-1 短摘要（16 位十六进制）。"""
    cleaned = "".join(ch for ch in (aa_seq or "").upper() if ch.isalpha())
    return hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:16]


class EpisodicMemoryStore:
    """线程安全、零外部依赖的 JSONL 持久化情景记忆库。"""

    def __init__(self, store_dir: str | Path = "results/agent_memory"):
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.sig_path = self.store_dir / "locus_signatures.jsonl"
        self.refl_path = self.store_dir / "failure_reflections.jsonl"

        self._lock = threading.Lock()
        self.signatures: dict[str, dict[str, Any]] = {}
        self.reflections: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.sig_path.exists():
            for ln in self.sig_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    key = str(rec.get("signature_key") or "")
                    if key:
                        self.signatures[key] = rec
                except json.JSONDecodeError:
                    continue
        if self.refl_path.exists():
            for ln in self.refl_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    if isinstance(rec, dict) and rec.get("lesson"):
                        self.reflections.append(rec)
                except json.JSONDecodeError:
                    continue

    @staticmethod
    def make_signature_key(assembly: str, aa_seq: str) -> str:
        asm = (assembly or "UNKNOWN_ASM").strip()
        sha = compute_protein_sha1(aa_seq)
        return f"{asm}::{sha}"

    def lookup_paralog(self, assembly: str, aa_seq: str) -> dict[str, Any] | None:
        """检索同基因组完全同源蛋白的已确证记忆；未命中返回 None。"""
        if not aa_seq or len(aa_seq.strip()) < 50:
            return None
        key = self.make_signature_key(assembly, aa_seq)
        with self._lock:
            hit = self.signatures.get(key)
            return dict(hit) if hit is not None else None

    def record_verified_locus(
        self,
        locus_id: str,
        assembly: str,
        aa_seq: str,
        route: str,
        ncr_side: str,
        rna_len: int,
        mfe_kcal_mol: float | None = None,
        foldseek_top1: str | None = None,
    ) -> dict[str, Any]:
        """写入一条已通过 verifier.py 的高置信阳性位点签名记忆。"""
        key = self.make_signature_key(assembly, aa_seq)
        rec = {
            "signature_key": key,
            "canonical_locus_id": locus_id,
            "assembly": assembly,
            "protein_sha1": compute_protein_sha1(aa_seq),
            "protein_len": len(aa_seq.strip()),
            "route": route,
            "ncr_side": ncr_side,
            "rna_len": int(rna_len),
            "mfe_kcal_mol": mfe_kcal_mol,
            "foldseek_top1": foldseek_top1,
            "recorded_at": round(time.time(), 2),
        }
        with self._lock:
            self.signatures[key] = rec
            with self.sig_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def record_reflection(
        self,
        locus_id: str,
        tags: list[str],
        initial_errors: list[str],
        tool_chain: list[str],
        outcome: str,
        lesson: str,
    ) -> dict[str, Any]:
        """将一次失败自修复或典型假阳性拦截沉淀为可复用的反思规则。"""
        norm_tags = sorted({str(t).strip().upper() for t in tags if str(t).strip()})
        rec = {
            "locus_id": locus_id,
            "tags": norm_tags,
            "initial_errors": list(initial_errors),
            "tool_chain": list(tool_chain),
            "outcome": outcome,
            "lesson": lesson.strip(),
            "recorded_at": round(time.time(), 2),
        }
        with self._lock:
            self.reflections.append(rec)
            with self.refl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def retrieve_reflections(self, query_tags: list[str], top_k: int = 2) -> list[dict[str, Any]]:
        """按标签交集重叠度检索最相关的 Top-K 历史反思经验。"""
        qset = {str(t).strip().upper() for t in query_tags if str(t).strip()}
        if not qset:
            return []
        with self._lock:
            refs = list(self.reflections)
        if not refs:
            return []
        scored: list[tuple[int, float, dict[str, Any]]] = []
        for rec in refs:
            rset = set(rec.get("tags") or [])
            overlap = len(qset & rset)
            if overlap > 0:
                scored.append((overlap, float(rec.get("recorded_at", 0.0)), rec))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [x[2] for x in scored[:top_k]]

    def format_reflections_for_prompt(self, query_tags: list[str], top_k: int = 2) -> str:
        hits = self.retrieve_reflections(query_tags, top_k=top_k)
        if not hits:
            return ""
        lines = ["[Episodic Memory — 相似历史案例反思]"]
        for i, h in enumerate(hits, 1):
            chain = " -> ".join(h.get("tool_chain") or ["none"])
            lines.append(
                f"{i}. ({h.get('locus_id')}, outcome={h.get('outcome')}, tools={chain}): {h.get('lesson')}"
            )
        return "\n".join(lines)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "n_locus_signatures": len(self.signatures),
                "n_failure_reflections": len(self.reflections),
            }
