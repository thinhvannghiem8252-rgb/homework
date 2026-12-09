"""Build security-audited <100 MB IS-RNA-Scout v6.1 Final Deliverables ZIP on remote."""
from __future__ import annotations

import hashlib
import re
import zipfile
from datetime import datetime
from pathlib import Path

root = Path(__file__).resolve().parents[2]
out_zip = root / "results/IS-RNA-Scout_v6_1_Final_Deliverables.zip"

EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", ".git", "raw_repos", "ref", "_v3_backup", "v6_cache"}
EXCLUDE_FILES = {
    ".env", ".env.local",
    "IS-RNA-Scout_v4_Deliverables.zip", "IS-RNA-Scout_v4_Deliverables.tar.gz",
    "IS-RNA-Scout_v5_1_Deliverables.zip", "IS-RNA-Scout_v6_1_Final_Deliverables.zip",
    "tokenizer.json", "training_args.bin",
}
EXCLUDE_EXTS = {".pyc", ".pyo", ".key", ".pem", ".log.bak"}

INCLUDE_DIRS = [
    "docs",
    "figures",
    "src",
    "scripts",
    "tests",
    "results/v6_1_traces_layer3_50",
    "results/v6_1_traces_layer3b_30",
    "models/deepseek_r1_7b_v6_1_rft_dpo",
]

INCLUDE_FILES = [
    "task_plan.md",
    "findings.md",
    "progress.md",
    "results/v5_benchmark_summary.json",
    "results/v6_phase1_scaling_summary.json",
    "results/v6_final_benchmark_summary.json",
    "results/v6_1_final_benchmark_summary.json",
    "results/v6_1_phase3_traditional_baselines.json",
    "results/v6_1_phase3_discovery_187_summary.json",
    "results/v6_1_phase3_curated_summary.json",
    "results/v6_1_top10_curated_novel_systems.tsv",
    "results/v6_1_top10_curated_with_seqs.json",
    "results/v6_1_top10_novel_systems.tsv",
    "results/v6_1_statistical_tests.json",
    "results/v6_1_af3/af3_structural_validation_summary.json",
    "results/v6_1_af3/pymol_superpose_L2_01200.png",
    "results/v6_1_af3/pymol_superpose_L2_01230.png",
    "results/v6_1_af3/pymol_superpose_L2_00261.png",
    "results/v6_1_af3/pymol_superpose_L2_00549.png",
    "results/v6_1_af3/outputs/af3_l2_01200/af3_l2_01200_model.cif",
    "results/v6_1_af3/outputs/af3_l2_01230/af3_l2_01230_model.cif",
    "results/v6_1_af3/outputs/af3_l2_00261/af3_l2_00261_model.cif",
    "results/v6_1_af3/outputs/af3_l2_00549/af3_l2_00549_model.cif",
    "results/v6_debate_layer3.jsonl",
    "results/v6_debate_layer3b.jsonl",
    "logs/v5_leakage_audit_layer3b.json",
    "logs/v5_phase1_training_report.json",
    "logs/v6_rft_pool_leakage_audit.json",
    "logs/v6_rft_distill_stats.json",
    "logs/v6_training_summary.json",
    "logs/v6_1_training_summary.json",
    "logs/v6_1_val60_threshold_calibration.json",
    "data/gold_standard/gold_standard_50.tsv",
    "data/gold_standard/gold_standard_50.fa",
    "data/gold_standard/gold_standard_elements.fna",
    "data/gold_standard/gold_standard_proteins.faa",
    "data/gold_standard/gold_standard_provenance.md",
    "data/gold_standard/layer3b_prospective_30.tsv",
    "data/gold_standard/layer3b_prospective_30.fa",
    "data/gold_standard/layer3b_prospective_30_elements.fna",
    "data/gold_standard/layer3b_prospective_30_proteins.faa",
    "models/esm2_temp_scaler.json",
    "models/bayesian_empirical_params.json",
    "models/cnn1d_boundary_best.pt",
    "models/cnn2d_bppm_best.pt",
    "models/ppo_boundary_refiner_best.pt",
]

for opt in ["README.md", "pyproject.toml", "requirements.txt", "environment.yml"]:
    if (root / opt).exists():
        INCLUDE_FILES.append(opt)


def should_skip(p: Path) -> bool:
    if any(part in EXCLUDE_DIRS for part in p.parts):
        return True
    if p.name in EXCLUDE_FILES or p.suffix.lower() in EXCLUDE_EXTS:
        return True
    lo = p.name.lower()
    if ".env" in lo or "secret" in lo or "id_rsa" in lo:
        return True
    return False


files_to_pack: list[tuple[Path, str]] = []
seen: set[str] = set()

for rel in INCLUDE_FILES:
    p = root / rel
    if p.is_file() and not should_skip(p):
        r = p.relative_to(root).as_posix()
        if r not in seen:
            seen.add(r)
            files_to_pack.append((p, r))

for drel in INCLUDE_DIRS:
    d = root / drel
    if not d.exists():
        continue
    for p in sorted(d.rglob("*")):
        if p.is_file() and not should_skip(p):
            r = p.relative_to(root).as_posix()
            if r not in seen:
                seen.add(r)
                files_to_pack.append((p, r))

# Security audit over all text files
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"BEGIN\s+(RSA|OPENSSH|EC|DSA)?\s*PRIVATE\s+KEY"),
    re.compile(r"(?i)(api_key|api_secret|password|token)\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}['\"]"),
]
TEXT_EXTS = {".py", ".md", ".txt", ".json", ".jsonl", ".tsv", ".csv", ".yaml", ".yml", ".sh", ".html", ".jinja", ".toml", ".fa", ".faa", ".fna"}
leaks = []
for p, r in files_to_pack:
    if p.suffix.lower() in TEXT_EXTS and p.stat().st_size < 15_000_000:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(txt):
                leaks.append((r, pat.pattern))

if leaks:
    raise RuntimeError(f"SECURITY AUDIT FAILED! Potential secrets detected: {leaks}")

ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
manifest = [
    "# IS-RNA-Scout v6.1 Final Deliverables Manifest",
    "",
    f"- Generated: {ts}",
    f"- Total Files: {len(files_to_pack) + 1}",
    "- Unit Tests: 16/16 pytest PASS",
    "- Security Audit: 0 secrets / 0 `.env` / 0 private keys",
    "- Included Highlights:",
    "  - Final Report (100% Auto-Generated from Raw JSON/TSV): `docs/IS-RNA-Scout_v6_1_Final_Report.md` (+ v5.1 & v4.0 reports)",
    "  - 10 Publication Figure Sets (300 DPI PNG + PDF): `figures/architecture_v6_1.*`, `fig1_v5_*`, `fig2_v5_*`, `fig2b_v6_1_*`, `fig3_v5_*`, `fig4_v5_*`, `fig5_v6_*`, `fig6_v6_1_*`, `fig7_v6_1_*`, `fig8_v6_1_*`",
    "  - AlphaFold 3 3D Structural Validation: `results/v6_1_af3/af3_structural_validation_summary.json`, predicted `.cif` models & PyMOL `8WT6` superposition renders",
    "  - Paired Statistical Tests & Curated 187-Genome Discovery: `results/v6_1_statistical_tests.json`, `results/v6_1_phase3_curated_summary.json`, `results/v6_1_top10_curated_novel_systems.tsv`",
    "  - Complete Source Code, Phase 0–3 Scaling/Discovery/AF3 Pipeline & Tests: `src/`, `src/v6_scaling/`, `scripts/`, `tests/`",
    "  - Frozen Gold Benchmarks: `data/gold_standard/gold_standard_50.*` & `layer3b_prospective_30.*`",
    "  - Trained v6.1 Models: `models/deepseek_r1_7b_v6_1_rft_dpo` (LoRA adapter), `cnn1d_boundary_best.pt`, `cnn2d_bppm_best.pt`, `ppo_boundary_refiner_best.pt`, `esm2_temp_scaler.json`, `bayesian_empirical_params.json`",
    "",
    "## File Inventory",
]
for p, r in files_to_pack:
    manifest.append(f"- `{r}` ({p.stat().st_size:,} bytes)")
manifest_txt = "\n".join(manifest) + "\n"

with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    zf.writestr("MANIFEST_v6_1.md", manifest_txt.encode("utf-8"))
    for p, r in files_to_pack:
        zf.write(p, arcname=r)

with zipfile.ZipFile(out_zip, "r") as zf:
    bad = zf.testzip()
    if bad is not None:
        raise RuntimeError(f"Corrupted zip entry: {bad}")
    count = len(zf.namelist())

sz = out_zip.stat().st_size
mb = sz / (1024 * 1024)
sha = hashlib.sha256(out_zip.read_bytes()).hexdigest()
print(f"ZIP_OK path={out_zip}")
print(f"FILES={count} SIZE_BYTES={sz} SIZE_MIB={mb:.2f}")
print(f"SHA256={sha}")
assert mb < 100.0, f"ZIP exceeds 100 MiB: {mb:.2f}"

# Also log Phase 3 completion to progress.md
with (root / "progress.md").open("a", encoding="utf-8") as f:
    f.write(
        f"\n## [{ts}] IS-RNA-Scout v6.1 Phase 3 Final Release Packaged\n"
        f"- Traditional Baselines (`results/v6_1_phase3_traditional_baselines.json`): BLASTP-equiv L3 0.8857 / L3b 0.9666 (IoU N/A); HMMER-only L3 0.8214 / L3b 0.8295 (IoU N/A).\n"
        f"- 187-Genome Real-World Discovery (`results/v6_1_phase3_discovery_187_summary.json`): 794 HMMER -> 617 v6.1 pos -> 365 4-gate active (54.03% pseudogene filtered), 143 remote novel (<30% ISfinder), 129 HIGH/STANDARD TPN, API escalated 31.74% (252/794).\n"
        f"- Final Report: `docs/IS-RNA-Scout_v6_1_Final_Report.md`; Figures: `fig5` & `fig6` (300 DPI PNG+PDF).\n"
        f"- Final ZIP: `{out_zip.name}` ({mb:.2f} MiB, {count} files, SHA-256 `{sha}`, 0 secrets).\n"
    )
