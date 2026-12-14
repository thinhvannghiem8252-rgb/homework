# Findings & Provenance Log (IS-RNA-Scout v7.1)

## 1. Hyperparameter Provenance Audit (Remote Checked 2026-12-03)
- `models/esm2_temp_scaler.json`: `temperature = 0.85` fitted on `val_30` (`n=320`, `ece_before=0.0125 -> ece_after=0.0074`, `val_30_macro_f1=0.9449`). Zero leakage into L3/L3b.
- `models/bayesian_empirical_params.json`: `n_records = 174` (Layer 2). Zero leakage into L3/L3b.
- `data/v5_train/cnn2d_bppm_dataset.jsonl`: 510 samples -> `FAKE_HAIRPIN=360 (0.7059)`, `IS110_FOLD=90 (0.1765)`, `IS1111_FOLD=60 (0.1176)`. Notice `v7.0` previously used heuristic `[0.50, 0.25, 0.25]`, `t_ood=1.65`, `cnn2d_likelihood_power=0.65`. Must formally recalibrate & lock strictly on pure Layer 2 (`results/v6_cache/v6_evidence_val60_full.json`, balanced 20/20/20, and `v6_evidence_rft_pool_300.json`, balanced 100/100/100).
- AF3 CIF models for offline Foldseek check exist on remote:
  - `results/v6_1_scale_1000/af3/outputs/s1k_s1k_01157/s1k_s1k_01157_model.cif`
  - `results/v6_1_af3/outputs/af3_l2_01230/af3_l2_01230_model.cif`
- Static Foldseek binary URL `https://mmseqs.com/foldseek/foldseek-linux-avx2.tar.gz` verified reachable (`HTTP 200`, `12,345,438` bytes), remote CPU supports `avx2` and `avx512bw`.

## 2. Key Smoke & Multi-ORF Observations Guiding v7.1
- Multi-ORF loci (`ISEc11`, `IS4321L`) failed under `v7.0` single-ORF default (`IoU=0.0`) because `ORF 0` had low LE `FAKE_HAIRPIN` (`0.0039`), causing DeepSeek to flip `ESM-2=0.88-1.00 IS1111` to `IS110(LE)`, whereas `ORF 1` (`orf7`) `RE0` gave `IoU=0.721` (`ISEc11`) and `0.988` (`IS4321L`).
- Parallel candidate bags across all qualifying Pfam ORFs (`multi_orf_evidence.py`) + deterministic boundary beam search (`tpn_total / sqrt(rna_len)`) + counterfactual guardrail when `ESM-2 >= 0.85` solve both defects without exposing long raw ACGT strings.
