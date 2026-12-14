#!/usr/bin/env bash
set -euo pipefail

# NCBI 200 基因组精简库构建脚本（v3.1）
# - 按“属 + 种”两词聚合实现跨种均衡轮询抽样（每属最多 20 株）
# - 使用官方 --dehydrated + rehydrate --gzip 断点续传机制降低临时磁盘峰值
# - 合并 FASTA 时统一为 "${acc}|${contig_id}" 防止跨基因组 contig ID 冲突，完成后立刻清理 raw/ 与 .zip

OUT_DIR="data/ncbi_compact_db"
mkdir -p "${OUT_DIR}/raw"

# 使用明确的原核属名或 NCBI TaxID（注：Bacillus 同时对应竹节虫 55087 与细菌 1386，故锁定细菌 TaxID 1386）
GENERA=(
  "Escherichia" "Pseudomonas" "Deinococcus" "Streptomyces" "Klebsiella"
  "1386" "Acinetobacter" "Salmonella" "Sulfolobus" "Haloferax"
)

: > "${OUT_DIR}/accessions_dedup.txt"

for genus in "${GENERA[@]}"; do
  echo "[INFO] Querying RefSeq complete genomes for ${genus}..."
  datasets summary genome taxon "${genus}" \
    --assembly-level complete \
    --assembly-source refseq \
    --as-json-lines > "${OUT_DIR}/${genus}_meta.jsonl"

  python3 - "${OUT_DIR}/${genus}_meta.jsonl" >> "${OUT_DIR}/accessions_dedup.txt" << 'PY'
import json, random, sys

random.seed(42)
by_species = {}
with open(sys.argv[1], encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        obj = json.loads(line)
        acc = obj.get("accession")
        org = obj.get("organism", {}).get("organism_name", "unknown").strip()
        # 按“属 + 种”两词去重聚合，避免同一物种不同菌株挤占全部名额
        parts = org.split()
        sp_key = " ".join(parts[:2]) if len(parts) >= 2 else org
        if acc:
            by_species.setdefault(sp_key, []).append(acc)

selected = []
species_list = sorted(by_species.keys())
random.shuffle(species_list)
for sp in species_list:
    random.shuffle(by_species[sp])

while len(selected) < 20 and species_list:
    next_round = []
    for sp in species_list:
        if len(selected) >= 20:
            break
        if by_species[sp]:
            selected.append(by_species[sp].pop(0))
            if by_species[sp]:
                next_round.append(sp)
    species_list = next_round

for acc in selected:
    print(acc)
PY
  rm -f "${OUT_DIR}/${genus}_meta.jsonl"
done

sort -u "${OUT_DIR}/accessions_dedup.txt" -o "${OUT_DIR}/accessions_dedup.txt"
echo "[INFO] Total selected assemblies: $(wc -l < "${OUT_DIR}/accessions_dedup.txt")"

# 官方推荐断点续传模式：先下 dehydrated 包，再多线程 rehydrate --gzip
datasets download genome accession \
  --inputfile "${OUT_DIR}/accessions_dedup.txt" \
  --include genome \
  --dehydrated \
  --filename "${OUT_DIR}/compact_genomes.zip"

unzip -q -o "${OUT_DIR}/compact_genomes.zip" -d "${OUT_DIR}/raw"

MAX_RETRY=3
for attempt in $(seq 1 ${MAX_RETRY}); do
  echo "[INFO] Rehydrating genomes (attempt ${attempt}/${MAX_RETRY})..."
  if datasets rehydrate --directory "${OUT_DIR}/raw" --gzip --max-workers 4; then
    break
  fi
  if [ "${attempt}" -eq "${MAX_RETRY}" ]; then
    echo "[ERROR] datasets rehydrate failed after ${MAX_RETRY} attempts." >&2
    exit 1
  fi
  sleep 5
done

python3 - "${OUT_DIR}/raw/ncbi_dataset/data" "${OUT_DIR}/compact_db.fa" << 'PY'
import glob, gzip, os, sys
from Bio import SeqIO

data_root, out_fa = sys.argv[1], sys.argv[2]
count = 0
patterns = [
    os.path.join(data_root, "GCF_*", "*.fna.gz"),
    os.path.join(data_root, "GCF_*", "*.fna"),
]
files = sorted({p for pat in patterns for p in glob.glob(pat)})

with open(out_fa, "w", encoding="utf-8") as out_h:
    for fna in files:
        acc = os.path.basename(os.path.dirname(fna))
        opener = gzip.open if fna.endswith(".gz") else open
        with opener(fna, "rt", encoding="utf-8") as in_h:
            for rec in SeqIO.parse(in_h, "fasta"):
                rec.id = f"{acc}|{rec.id}"
                rec.description = ""
                SeqIO.write(rec, out_h, "fasta")
                count += 1
print(f"[INFO] Merged {count} contigs from {len(files)} assemblies into {out_fa}")
PY

samtools faidx "${OUT_DIR}/compact_db.fa"
rm -rf "${OUT_DIR}/raw" "${OUT_DIR}/compact_genomes.zip"
echo "[DONE] compact_db.fa & .fai ready. Disk usage: $(du -sh "${OUT_DIR}" | cut -f1)"
