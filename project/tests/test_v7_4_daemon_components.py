"""单元测试：验证 v7.4 阶段式守护套件与全部 6 处修复（AIMD、SQLite 队列、同前缀 Step-DPO、LATS-lite、真实侧翼洗牌）。"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from scripts.run_v7_4_staged_daemon import (
    _find_first_same_prefix_divergence,
    build_step_dpo_and_sft_dataset,
)
from src.v7_agent.adversarial_decoys import (
    dinucleotide_shuffle,
    mutate_dedd_catalytic_motif,
    splice_shuffled_flank_sequence,
)
from src.v7_agent.aimd_client import AIMDAdaptiveClient, DEFAULT_GENAI_URL
from src.v7_agent.daemon_queue import SQLiteStageQueue
from src.v7_agent.lats_tree_search import (
    compute_scaling_curve,
    run_lats_pvs_search,
    unbiased_pass_at_k,
)


def test_aimd_default_url_matches_shanghaitech_gateway():
    assert "shanghaitech.edu.cn" in DEFAULT_GENAI_URL
    c = AIMDAdaptiveClient(api_key="dummy")
    assert "shanghaitech.edu.cn" in c.api_url


def test_dinucleotide_shuffle_preserves_exact_frequencies():
    seq = "ACGTAGCTAGCATGCGTACGTAGCATCGATCGATCGTAGCTAGCTAGCATGC"
    shuf = dinucleotide_shuffle(seq, seed=42)
    assert len(shuf) == len(seq)
    assert shuf[0] == seq[0] and shuf[-1] == seq[-1]
    assert Counter(zip(seq[:-1], seq[1:])) == Counter(zip(shuf[:-1], shuf[1:]))
    assert shuf != seq


def test_splice_shuffled_flank_preserves_orf_and_dinuc():
    le = "ACGTAGCATGCGTACGTAGCTAGCTAGCATGCGTACGTAGCTAGCATGCGTACG"
    orf = "ATG" + "GCTAAAGGTCCG" * 15 + "TAA"
    re_ = "TGCATGCGTACGATCGATGCTAGCATGCGTACGTAGCTAGCTAGCATGCGTACG"
    full = le + orf + re_
    res = splice_shuffled_flank_sequence(
        full_seq=full,
        orf_start=len(le),
        orf_end=len(le) + len(orf),
        strand="+",
        ncr_side="LE",
        flank_window_bp=450,
        seed=7,
    )
    assert res["orf_preserved"] is True
    assert res["dinuc_exact_match"] is True
    assert res["sequence_changed"] is True
    assert len(res["decoy_seq"]) == len(full)
    assert res["decoy_seq"][len(le) : len(le) + len(orf)] == orf
    assert res["decoy_seq"][len(le) + len(orf) :] == re_


def test_dedd_mutation_mutates_four_acidic_residues():
    aa = "M" + "DGEKTLAVS" * 20
    mut, pos = mutate_dedd_catalytic_motif(aa, seed=7)
    assert len(pos) == 4
    for i in pos:
        assert aa[i] in ("D", "E")
        assert mut[i] == "A"


def test_unbiased_pass_at_k_and_curve():
    assert abs(unbiased_pass_at_k(10, 0, 5) - 0.0) < 1e-9
    assert abs(unbiased_pass_at_k(10, 10, 1) - 1.0) < 1e-9
    assert abs(unbiased_pass_at_k(4, 1, 2) - 0.5) < 1e-9

    rolls = {
        "L1": [
            {"is_correct": False, "verifier_passed": False, "pvs_score": 0.1, "gt_subtype": "IS110", "assigned_route": "NEGATIVE", "boundary_iou": 0.0},
            {"is_correct": True, "verifier_passed": True, "pvs_score": 0.9, "gt_subtype": "IS110", "assigned_route": "IS110", "boundary_iou": 0.85},
        ]
    }
    curve = compute_scaling_curve(rolls, k_values=(1, 2))
    assert curve["K=1"]["oracle_pass_at_k"] == 0.5
    assert curve["K=2"]["oracle_pass_at_k"] == 1.0
    assert curve["K=2"]["pvs_bon_acc"] == 1.0
    assert curve["K=2"]["pvs_bon_macro_f1"] == 1.0
    assert curve["K=2"]["pvs_bon_mean_iou"] == 0.85


def test_aimd_backoff_and_recovery():
    c = AIMDAdaptiveClient(init_interval=2.0, min_interval=0.5, max_interval=6.0, api_key="dummy")
    c._on_rate_limit(retry_after=None)
    assert c.current_interval > 2.0 and c.current_interval <= 6.0
    peak = c.current_interval
    for _ in range(6):
        c._on_success()
    assert c.current_interval < peak


def test_sqlite_queue_idempotency_and_retry(tmp_path: Path):
    q = SQLiteStageQueue(tmp_path / "q.sqlite", lease_timeout_sec=0.01)
    n1 = q.enqueue_many([{"task_id": "s1::L1::k0", "stage": "s1", "locus_id": "L1", "rollout_k": 0, "payload": {}}])
    n2 = q.enqueue_many([{"task_id": "s1::L1::k0", "stage": "s1", "locus_id": "L1", "rollout_k": 0, "payload": {}}])
    assert n1 == 1 and n2 == 0

    t = q.lease_next("s1")
    assert t is not None and t["task_id"] == "s1::L1::k0"
    q.mark_retry(t["task_id"], "429", delay_sec=0.0)
    t2 = q.lease_next("s1")
    assert t2 is not None and t2["attempts"] == 2
    q.mark_done(t2["task_id"], {"ok": True}, prompt_tokens=1000, completion_tokens=400)
    assert q.total_tokens_used() == 1400
    q.close()


def test_same_prefix_dpo_rejects_off_prefix_and_splits_multiturn(tmp_path: Path):
    # 1) 严格同前缀分叉测试：不同 user 观测前缀后不得强行配对
    w_diff = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u0"},
        {"role": "assistant", "content": "same_tool"},
        {"role": "user", "content": "obs_A"},
        {"role": "assistant", "content": "good_final"},
    ]
    l_diff = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u0"},
        {"role": "assistant", "content": "same_tool"},
        {"role": "user", "content": "obs_B"},
        {"role": "assistant", "content": "bad_final"},
    ]
    assert _find_first_same_prefix_divergence(w_diff, l_diff) is None

    # 2) 同前缀首轮分叉测试：合法提取
    w_same = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u0"},
        {"role": "assistant", "content": "tool_good"},
    ]
    l_same = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u0"},
        {"role": "assistant", "content": "tool_bad"},
    ]
    div = _find_first_same_prefix_divergence(w_same, l_same)
    assert div is not None
    pref, ch, rj = div
    assert len(pref) == 2 and ch["content"] == "tool_good" and rj["content"] == "tool_bad"

    # 3) build_step_dpo_and_sft_dataset 多轮拆分验证
    s2_in = tmp_path / "s2.jsonl"
    recs = [
        {
            "locus_id": "L_MT",
            "result": {
                "track": "multiturn_react",
                "gt_subtype": "IS110",
                "ok_gt": True,
                "verifier_passed": True,
                "quality_score": 2.0,
                "messages": w_diff,
            },
        },
        {
            "locus_id": "L_MT",
            "result": {
                "track": "multiturn_react",
                "gt_subtype": "IS110",
                "ok_gt": False,
                "verifier_passed": False,
                "quality_score": 0.2,
                "messages": l_same,
            },
        },
    ]
    s2_in.write_text("\n".join(json.dumps(x) for x in recs) + "\n", encoding="utf-8")
    stats = build_step_dpo_and_sft_dataset(s2_in, tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl")
    assert stats["sft_multiturn_step_count"] == 2
    assert stats["dpo_count"] == 1
    assert stats["dpo_same_prefix_guaranteed"] is True


def test_lats_lite_search_recovers_after_feedback():
    calls = {"n": 0}

    def llm_factory(temp: float):
        def _call(msgs):
            calls["n"] += 1
            if calls["n"] <= 2:
                return '{"assigned_route": "IS110", "bad": true}'
            return '{"assigned_route": "IS110", "good": true}'

        return _call

    def parse_fn(raw: str):
        return None, json.loads(raw)

    def verify_fn(dec):
        if dec.get("good"):
            return True, 0.95, "OK"
        return False, 0.2, "ERR_COORD_FIX"

    out = run_lats_pvs_search(
        [{"role": "user", "content": "init"}],
        llm_call_factory=llm_factory,
        step_executor=lambda n, a: {"ok": True},
        parse_fn=parse_fn,
        verify_and_score_fn=verify_fn,
        beam_width=2,
        max_depth=2,
    )
    assert out["verifier_passed"] is True
    assert out["pvs_score"] == 0.95


def test_staged_daemon_dry_run_end_to_end(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(root / "scripts/run_v7_4_staged_daemon.py"),
        "--stage",
        "all",
        "--db",
        str(tmp_path / "daemon.sqlite"),
        "--manifest-dir",
        str(tmp_path / "manifests"),
        "--out-dir",
        str(tmp_path / "exports"),
        "--workers",
        "2",
        "--dry-run",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert (tmp_path / "exports/v7_4_scaling_law_summary.json").exists()
    assert (tmp_path / "exports/v7_4_multiturn_sft.jsonl").exists()
    assert (tmp_path / "exports/v7_4_balanced_step_dpo.jsonl").exists()
    assert (tmp_path / "exports/v7_4_stage4_redteam_summary.json").exists()
    assert "stage4_redteam" in res.stdout


def test_compact_react_messages_shrinks_bloat_and_preserves_assistant():
    from src.v7_agent.compact_react_v7_4 import compact_react_messages

    raw_msgs = [
        {"role": "system", "content": "LONG SYSTEM PROMPT " * 80},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "initial_observation": {
                        "locus_id": "L1",
                        "contig_id": "C1",
                        "seq_len": 4000,
                        "n_pfam_orfs_available": 1,
                        "all_pfam_orfs": [{"start": 1000, "end": 2000, "strand": "+", "aa_len": 333, "is_dual_domain": True}],
                        "active_orf_idx": 0,
                        "step1_protein": {"esm2_probs": {"OTHER_OR_NEG": 0.01, "IS110": 0.95, "IS1111": 0.04}},
                        "step2_dna_boundary": {"confidence": "high", "empty_site_hits": 1, "le_len": 210, "re_len": 20},
                        "bayesian_fusion": {"posterior": {"OTHER_OR_NEG": 0.005, "IS110": 0.96, "IS1111": 0.035}, "recommended_route": "IS110", "entropy_total": 0.18, "modal_kl": 0.02},
                        "le_candidates_summary": [{"ncr_side": "LE", "rna_start": 790, "rna_end": 1000, "rna_len": 210, "source": "minimap2", "bridge_fold_valid": True, "mfe_kcal_mol": -68.2, "cnn2d_fake_prob": 0.02, "rna_seq": "A" * 210}],
                        "re_candidates_summary": [],
                    }
                }
            ),
        },
        {"role": "assistant", "content": '```tool_call {"tool": "run_counterfactual_check", "args": {"orf_idx": 0}}```'},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "tool_observation": {"hypothesis_IS110_LE_best": {"ncr_side": "LE", "rna_start": 790, "rna_end": 1000, "rna_len": 210, "bridge_fold_valid": True, "mfe_kcal_mol": -68.2, "rna_seq": "G" * 210}},
                    "remaining_turns": 3,
                }
            ),
        },
        {"role": "assistant", "content": '```json\n{"assigned_route": "IS110", "is_valid_is": true}\n```'},
    ]
    comp = compact_react_messages(raw_msgs)
    assert len(comp) == len(raw_msgs)
    assert comp[2] == raw_msgs[2]
    assert comp[4] == raw_msgs[4]
    assert "A" * 100 not in comp[1]["content"]
    assert "G" * 100 not in comp[3]["content"]
    assert len(comp[1]["content"]) < len(raw_msgs[1]["content"])
    assert '"s":790,"e":1000' in comp[1]["content"]

