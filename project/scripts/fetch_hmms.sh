#!/usr/bin/env bash
set -euo pipefail

# 自动从 EBI InterPro API 拉取 IS110/IS1111 核心 Pfam HMM 模型（v4.0）
# - PF01548: DEDD_Tnp_IS110 (IS110/IS1111 DEDD 催化域)
# - PF02371: Transposase_20 (IS110/IS1111 家族核心域)

OUT_DIR="${1:-data/hmms}"
mkdir -p "${OUT_DIR}"
MERGED_HMM="${OUT_DIR}/is_transposase.hmm"
: > "${MERGED_HMM}"

PFAM_IDS=("PF01548" "PF02371")

download_hmm() {
  local pfam_id="$1"
  local url="https://www.ebi.ac.uk/interpro/wwwapi//entry/pfam/${pfam_id}?annotation=hmm"
  local gz_path="${OUT_DIR}/${pfam_id}.hmm.gz"
  local hmm_path="${OUT_DIR}/${pfam_id}.hmm"

  if [ -f "${hmm_path}" ] && grep -q "^HMMER3" "${hmm_path}"; then
    echo "[CACHE] Using existing valid ${hmm_path}"
  else
    echo "[INFO] Fetching ${pfam_id} from EBI InterPro..."
    curl -fsSL --retry 3 --max-time 60 "${url}" -o "${gz_path}"
    python3 - "${gz_path}" "${hmm_path}" << 'PY'
import gzip, sys
src, dst = sys.argv[1], sys.argv[2]
with open(src, "rb") as f:
    magic = f.read(2)
if magic == b"\x1f\x8b":
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        fout.write(fin.read())
else:
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        fout.write(fin.read())
PY
    rm -f "${gz_path}"
  fi

  if ! grep -q "^HMMER3" "${hmm_path}"; then
    echo "[ERROR] ${pfam_id} is not a valid HMMER3 profile." >&2
    exit 1
  fi
  cat "${hmm_path}" >> "${MERGED_HMM}"
  echo "[OK] ${pfam_id} -> $(grep -m1 '^NAME' "${hmm_path}")"
}

for pid in "${PFAM_IDS[@]}"; do
  download_hmm "${pid}"
done

if command -v hmmpress >/dev/null 2>&1; then
  hmmpress -f "${MERGED_HMM}" >/dev/null
  echo "[OK] hmmpress indexed ${MERGED_HMM}"
fi

echo "[DONE] Combined $(grep -c '^HMMER3' "${MERGED_HMM}") Pfam HMMs -> ${MERGED_HMM}"
