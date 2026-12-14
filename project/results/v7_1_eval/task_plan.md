# IS-RNA-Scout v7.1 (Phase A -> Gate -> Phase B) Task Plan

## Overview & Scientific Anti-Leakage Discipline
- Strictly isolated workspace outputs: `src/v7_agent/`, `scripts/v7_1/`, `results/v7_1_eval/`, `data/foldseek_db/`, `models/deepseek_r1_7b_v7_1_*`.
- **FROZEN**: Never modify `v6.1` files (`report.md`, `README.md`, `results/results.csv`, `results/v6_1_scale_1000/*`, `C:\Users\yang\Desktop\IS-RNA-Scout_v6_1_Project_Eval.zip`).
- **Anti-leakage redline 1**: Audit `v7.0` hyperparameter provenance (`t_in`, `t_ood`, `cnn2d_likelihood_power`, `cnn2d_class_prior`, `EscalationPolicy`) and recalibrate strictly on `Layer 2` (`val_internal_60` / `rft_pool_300`), locking parameters in `results/v7_1_eval/v7_1_calibration_provenance.json` before running any L3/L3b evaluation.
- **Anti-leakage redline 2**: Label all `Layer 3 (n=50)` and `Layer 3b (n=30)` metrics strictly as **Dev / Diagnostic**. Never write per-locus hardcoded rules.

## Phases & Status
- [x] Step 1: Audit workspace & existing `v7.0` modules (`react_cloud_agent.py`, `bayesian_calibrator.py`, `verifier.py`, `train_v6_1_hotfix.py`) + verify remote paths (`val60_full`, `cnn2d_bppm_dataset.jsonl`, `AF3 CIF` for `S1K_01157` & `L2_01230`).
- [ ] Step 2 (Redline 0): Run pure Layer 2 grid calibration script (`scripts/v7_1/calibrate_v7_1_layer2.py`), lock `(t_in, t_ood, cnn2d_likelihood_power, cnn2d_class_prior, escalation_policy)`, save provenance JSON.
- [ ] Step 3 (Architecture Phase A): Implement:
  - `src/v7_agent/multi_orf_evidence.py`: Multi-ORF candidate extraction (`E <= 1e-5, aa_len >= 220`, fallback `E <= 1e-3, aa_len >= 180`, dual-domain status) + deterministic Boundary Beam Search (`delta in [-30, -15, 0, +15, +30]`, `[100, 450] nt`, within non-coding bounds without crossing ORF boundaries, joint scoring on `1 - FAKE_HAIRPIN`, `mfe_per_nt`, `tpn_total / sqrt(rna_len)`), Top-3 LE + Top-3 RE per ORF.
  - `src/v7_agent/counterfactual_judge.py`: Full-bag (`LE Top-3 + RE Top-3`) multi-ORF counterfactual judge (`--cloud_mode all|selective`), NO long raw ACGT strings in prompt, explicit `H1 (IS110-LE)` / `H2 (IS1111-RE)` / `H0 (NEGATIVE)` evaluation, tightened `ESM-2 >= 0.85` override guardrail, `v7.0 verify_online` + optional legal `trim_unpaired_tail` + debiased `balanced PVS-BoN-3` (with multi-ORF diversity across trajectories).
- [ ] Step 4 (Infra): Install static `foldseek` + offline `PDB` DB in `data/foldseek_db/`, write minimal search script (`scripts/v7_1/verify_offline_foldseek.py`), evaluate Top-3 structural hits for `S1K_01157` and `L2_01230`, export `results/v7_1_eval/offline_foldseek_hits.json`.
- [ ] Step 5 (Local Tests + Phase A Eval + Gate): Add `tests/test_v7_1_pipeline.py`, run `pytest` & `ruff` locally, sync `src/` & `scripts/v7_1/` & `tests/` to remote, run remote Phase A (`v7.0-NoLLM`, `v7.1-NoLLM`, `v7.1-Selective-CF-BoN3`, `v7.1-Full-CF-BoN3`) on `Layer 3 (50)` & `Layer 3b (30)` -> `results/v7_1_eval/v7_1_benchmark_summary.json`. Verify Gate: `L3 Macro-F1 >= 0.86`, `Mean IoU >= 0.62`, `FPR == 0.0%`, no negative cloud escalation vs `v7.1-NoLLM`.
- [ ] Step 6 (Phase B Auto-Chain): Upon Gate PASS:
  - Build expanded zero-leakage pool (`scripts/v7_1/run_v7_1_phase_b_distill.py`): relax `IS1111` filter to `8-mer < 0.80, FAKE < 0.50`, keep all 29 pseudogenes, assert `0/0` MMseqs2 leaks vs `L3` & `L3b`;
  - Distill `v7.1` Counterfactual Judge format into `data/v7_1_distill_sft.jsonl` & `data/v7_1_distill_dpo.jsonl`;
  - Train 3-epoch `completion_only_loss=True` SFT -> `max_length=3072` DPO (`eval_ratio=0.15`) -> `models/deepseek_r1_7b_v7_1_dpo`;
  - Evaluate `v7.1-Local-7B` and `v7.1-Dual-Brain` on Dev/Diagnostic `Layer 3 (50)` & `Layer 3b (30)` -> `results/v7_1_eval/v7_1_phase_b_summary.json`.
- [ ] Step 7: Final audit & concise Chinese report covering: (1) Calibration provenance; (2) Phase A 4-way comparison; (3) Offline Foldseek Top-3 hits; (4) Gate & Phase B local 7B + Dual-Brain results.
