"""
Layer 1 蛋白三分类数据集公开自动构建脚本（v4.0 —— OTHER_OR_NEG / IS110 / IS1111）：
1) 权威亚型种子（IS110 vs IS1111）：
   - AtaideLab/Targets (IS110_complete.fasta, ISfinder 官方亚型标签)
   - Durrant et al. (Nature 2024) SupplementaryTable5.xlsx (Fig. 6C Phylogenetic Tree Info)
   - 按国际标准 UniRef30/MMseqs2 口径 (--min-seq-id 0.3 -c 0.5 --cov-mode 0) 严格剔除任何与
     Layer 3 金标准蛋白重叠的序列，形成零泄露权威亚型锚点种子。
2) UniProtKB 跨门远源 PF01548 / PF02371 大规模扩充：
   - 跨越古菌、放线菌、厚壁菌、蓝细菌、拟杆菌、变形菌等门类拉取多样化原核蛋白；
   - 先剔除与 Layer 3 金标准蛋白 (>=30%, -c 0.5) 重叠序列；
   - 再以零泄露权威种子为参考通过 MMseqs2 显著优势比（evalue<=1e-10 且 best_bits>=1.15*second_bits, 差值>=15）
     赋予高置信 IS110 或 IS1111 标签。
3) OTHER_OR_NEG 困难负样本（UniProtKB）：
   - IS200/IS605 (PF01385 TnpB / PF01797 Y1_Tnp) —— 头号 RNA 引导 IS 困难负样本
   - 普通 DDE 转座酶 (PF01609 / PF00665 / PF01527)
   - 非 IS RuvC 解离酶 (PF02075) 与截断短片段
全部序列随后仍须通过 scripts/run_leakage_audit.py 执行终审 MMseqs2 零泄露核验与 30% 聚类分层 8:2 划分。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlencode

import openpyxl
import pandas as pd
import pyrodigal
import requests
from Bio import SeqIO

UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
STD_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
TMP_DIR = Path("data/_tmp_l1_v4")

# 跨门采样 IS110/IS1111 候选（最大化跨门远源多样性，自然避开模式菌近缘拷贝）
IS110_TAXON_QUERIES = [
    ("Archaea", '(xref:pfam-PF01548 OR xref:pfam-PF02371) AND taxonomy_id:2157 AND length:[200 TO 600] NOT fragment:true', 600),
    ("Actinomycetota", '(xref:pfam-PF01548 OR xref:pfam-PF02371) AND taxonomy_id:201174 AND length:[200 TO 600] NOT fragment:true', 900),
    ("Bacillota", '(xref:pfam-PF01548 OR xref:pfam-PF02371) AND taxonomy_id:1239 AND length:[200 TO 600] NOT fragment:true', 900),
    ("Cyanobacteriota", '(xref:pfam-PF01548 OR xref:pfam-PF02371) AND taxonomy_id:1117 AND length:[200 TO 600] NOT fragment:true', 700),
    ("Bacteroidota", '(xref:pfam-PF01548 OR xref:pfam-PF02371) AND taxonomy_id:976 AND length:[200 TO 600] NOT fragment:true', 800),
    ("Chloroflexota_Plancto", '(xref:pfam-PF01548 OR xref:pfam-PF02371) AND (taxonomy_id:200795 OR taxonomy_id:203682 OR taxonomy_id:203691) AND length:[200 TO 600] NOT fragment:true', 600),
    ("Pseudomonadota_IS1111", '(xref:pfam-PF01548 OR xref:pfam-PF02371) AND "IS1111" AND taxonomy_id:2 AND length:[200 TO 600] NOT fragment:true', 100),
    ("Pseudomonadota_PF02371", '(xref:pfam-PF02371) AND taxonomy_id:1224 AND length:[200 TO 600] NOT fragment:true', 900),
]

NEG_QUERY_SPECS = [
    (
        "NEG_IS200_TnpB_PF01385",
        "(xref:pfam-PF01385) AND (taxonomy_id:2 OR taxonomy_id:2157) AND length:[180 TO 700] NOT xref:pfam-PF01548 NOT xref:pfam-PF02371 NOT fragment:true",
        260,
        180,
        700,
    ),
    (
        "NEG_IS200_Y1Tnp_PF01797",
        "(xref:pfam-PF01797) AND (taxonomy_id:2 OR taxonomy_id:2157) AND length:[100 TO 450] NOT xref:pfam-PF01548 NOT xref:pfam-PF02371 NOT fragment:true",
        160,
        100,
        450,
    ),
    (
        "NEG_DDE_PF01609",
        "(xref:pfam-PF01609) AND (taxonomy_id:2 OR taxonomy_id:2157) AND length:[150 TO 650] NOT xref:pfam-PF01548 NOT xref:pfam-PF02371 NOT fragment:true",
        220,
        150,
        650,
    ),
    (
        "NEG_DDE_rve_PF00665",
        "(xref:pfam-PF00665 OR xref:pfam-PF01527) AND (taxonomy_id:2 OR taxonomy_id:2157) AND length:[150 TO 650] NOT xref:pfam-PF01548 NOT xref:pfam-PF02371 NOT fragment:true",
        220,
        150,
        650,
    ),
    (
        "NEG_RuvC_Resolvase_PF02075",
        "(xref:pfam-PF02075) AND (taxonomy_id:2 OR taxonomy_id:2157) AND length:[120 TO 400] NOT xref:pfam-PF01548 NOT xref:pfam-PF02371 NOT fragment:true",
        180,
        120,
        400,
    ),
    (
        "NEG_Truncated_Fragments",
        "(xref:pfam-PF01609 OR xref:pfam-PF01527) AND fragment:true AND length:[45 TO 115] AND (taxonomy_id:2)",
        120,
        45,
        115,
    ),
]


def fetch_uniprot_batch(query: str, limit: int, min_len: int, max_len: int, subclass: str, label: str, max_pages: int = 4) -> list[dict]:
    """按游标分页从 UniProtKB REST API 拉取标准氨基酸序列。"""
    rows: list[dict] = []
    seen_seqs: set[str] = set()
    params = {
        "query": query,
        "format": "json",
        "fields": "accession,organism_name,sequence,xref_pfam,protein_name",
        "size": 500,
    }
    url = f"{UNIPROT_SEARCH_URL}?{urlencode(params)}"
    pages = 0
    while url and len(rows) < limit and pages < max_pages:
        pages += 1
        try:
            resp = requests.get(url, headers={"User-Agent": "is-rna-scout/4.0"}, timeout=60)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            print(f"[WARN] UniProt page {pages} failed for {subclass}: {exc}")
            break
        for entry in data.get("results", []):
            acc = entry.get("primaryAccession", "")
            seq = entry.get("sequence", {}).get("value", "").upper()
            org = entry.get("organism", {}).get("scientificName", "unknown")
            pfams = [x.get("id", "") for x in entry.get("uniProtKBCrossReferences", []) if x.get("database") == "Pfam"]
            pd_obj = entry.get("proteinDescription", {})
            pname = pd_obj.get("recommendedName", {}).get("fullName", {}).get("value") or ""
            if not pname and pd_obj.get("submissionNames"):
                pname = pd_obj["submissionNames"][0].get("fullName", {}).get("value") or ""
            if not (min_len <= len(seq) <= max_len):
                continue
            if not STD_AA_RE.match(seq) or seq in seen_seqs:
                continue
            seen_seqs.add(seq)
            rows.append({
                "protein_id": acc,
                "label": label,
                "subclass": subclass,
                "pfams": ";".join(pfams),
                "organism": org,
                "protein_name": pname,
                "length": len(seq),
                "sequence": seq,
            })
            if len(rows) >= limit:
                break
        link = resp.headers.get("Link", "")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
        if url:
            time.sleep(0.2)
    return rows


def extract_authoritative_seeds() -> list[dict]:
    """从已下载的 AtaideLab/Targets 与 Durrant 2024 Table 5 提取带权威 IS110/IS1111 亚型标签的蛋白。"""
    rows: list[dict] = []
    seen_seq: set[str] = set()
    gf = pyrodigal.GeneFinder(meta=True)

    targets_fa = Path("data/gold_standard/raw_repos/Targets/Input/IS110_complete.fasta")
    for rec in SeqIO.parse(str(targets_fa), "fasta"):
        dna = str(rec.seq).upper()
        genes = list(gf.find_genes(dna))
        if not genes:
            continue
        main_orf = max(genes, key=lambda g: g.end - g.begin)
        aa = main_orf.translate().upper().rstrip("*")
        if not (200 <= len(aa) <= 650) or not STD_AA_RE.match(aa) or aa in seen_seq:
            continue
        seen_seq.add(aa)
        lbl = "IS1111" if "IS1111" in rec.id else "IS110"
        rows.append({
            "protein_id": f"TARGETS_{rec.id}",
            "label": lbl,
            "subclass": f"Targets_{lbl}",
            "pfams": "PF01548;PF02371",
            "organism": "ISfinder_Targets",
            "length": len(aa),
            "sequence": aa,
        })

    durrant_t5 = Path("data/gold_standard/supp_tables/durrant_unzipped/2023-09-16026B-s3/2023-09-16026B-SupplementaryTable5.xlsx")
    wb = openpyxl.load_workbook(durrant_t5, read_only=True, data_only=True)
    ws = wb["Fig. 6C Phylogenetic Tree Info"]
    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if i == 0 or not r or not r[0]:
            continue
        grp = str(r[2]).strip() if r[2] else ""
        if grp not in ("IS110", "IS1111"):
            continue
        aa = re.sub(r"[^A-Z]", "", str(r[4]).upper()) if r[4] else ""
        if not (200 <= len(aa) <= 650) or not STD_AA_RE.match(aa) or aa in seen_seq:
            continue
        seen_seq.add(aa)
        elem = re.sub(r"\s+", "_", str(r[0]).strip())
        rows.append({
            "protein_id": f"DURRANT_{elem}",
            "label": grp,
            "subclass": f"Durrant2024_{grp}",
            "pfams": "PF01548;PF02371",
            "organism": "Durrant2024_Fig6C",
            "length": len(aa),
            "sequence": aa,
        })
    wb.close()
    return rows


def mmseqs_filter_against_gold(rows: list[dict], gold_prot_fa: Path, tag: str) -> list[dict]:
    """按国际标准 UniRef30/MMseqs2 口径 (--min-seq-id 0.3 -c 0.5 --cov-mode 0) 剔除与 Layer 3 金标准重叠的蛋白。"""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    q_fa = TMP_DIR / f"{tag}_q.faa"
    m8 = TMP_DIR / f"{tag}_vs_gold.m8"
    sub = TMP_DIR / f"sub_{tag}"
    shutil.rmtree(sub, ignore_errors=True)
    with q_fa.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(f">{r['protein_id']}\n{r['sequence']}\n")

    subprocess.run(
        [
            "mmseqs", "easy-search", str(q_fa), str(gold_prot_fa), str(m8), str(sub),
            "--min-seq-id", "0.3", "-c", "0.5", "--cov-mode", "0", "-s", "7.5", "-e", "1e-3",
            "--format-output", "query,target,pident,alnlen,evalue",
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    leaks: set[str] = set()
    if m8.exists():
        for ln in m8.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            cols = ln.split("\t")
            if float(cols[2]) >= 30.0:
                leaks.add(cols[0])
    shutil.rmtree(sub, ignore_errors=True)
    return [r for r in rows if r["protein_id"] not in leaks]


def assign_uniprot_subtypes_with_clean_seeds(uniprot_rows: list[dict], clean_seeds: list[dict]) -> list[dict]:
    """利用零泄露的权威种子集（Targets + Durrant，已剔除 Layer 3 >=30% 序列）为跨门 UniProt 蛋白赋予高置信亚型标签。"""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    q_fa = TMP_DIR / "uniprot_cand.faa"
    t_fa = TMP_DIR / "clean_seeds.faa"
    m8 = TMP_DIR / "uniprot_vs_seeds.m8"
    sub = TMP_DIR / "sub_assign"
    shutil.rmtree(sub, ignore_errors=True)

    seed_label = {r["protein_id"]: r["label"] for r in clean_seeds}
    with q_fa.open("w", encoding="utf-8") as fh:
        for r in uniprot_rows:
            fh.write(f">{r['protein_id']}\n{r['sequence']}\n")
    with t_fa.open("w", encoding="utf-8") as fh:
        for r in clean_seeds:
            fh.write(f">{r['protein_id']}\n{r['sequence']}\n")

    subprocess.run(
        [
            "mmseqs", "easy-search", str(q_fa), str(t_fa), str(m8), str(sub),
            "-s", "7.5", "-e", "1e-8",
            "--format-output", "query,target,pident,alnlen,evalue,bits",
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    best_by_q_lbl: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    if m8.exists():
        for ln in m8.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            q, t, pident, alnlen, ev, bits = ln.split("\t")
            lbl = seed_label.get(t)
            if not lbl:
                continue
            ev_f, bits_f = float(ev), float(bits)
            prev = best_by_q_lbl[q].get(lbl)
            if prev is None or bits_f > prev[0]:
                best_by_q_lbl[q][lbl] = (bits_f, ev_f)

    shutil.rmtree(sub, ignore_errors=True)

    assigned: list[dict] = []
    for r in uniprot_rows:
        pid = r["protein_id"]
        pname = r.get("protein_name", "")
        if "IS1111" in pname.upper():
            nr = dict(r)
            nr["label"] = "IS1111"
            nr["subclass"] = "UniProt_Text_IS1111"
            assigned.append(nr)
            continue

        scores = best_by_q_lbl.get(pid, {})
        if not scores:
            continue
        b110, e110 = scores.get("IS110", (0.0, 1.0))
        b1111, e1111 = scores.get("IS1111", (0.0, 1.0))
        # 高置信亚型判别：最佳命中 evalue <= 1e-10，相对对立亚型 bitscore 比值 >= 1.15 且差值 >= 15
        if b110 > b1111 and e110 <= 1e-10 and (b1111 == 0.0 or (b110 >= 1.15 * b1111 and b110 - b1111 >= 15.0)):
            nr = dict(r)
            nr["label"] = "IS110"
            nr["subclass"] = f"UniProt_SeedTyped_IS110_{r['subclass']}"
            assigned.append(nr)
        elif b1111 > b110 and e1111 <= 1e-10 and (b110 == 0.0 or (b1111 >= 1.15 * b110 and b1111 - b110 >= 15.0)):
            nr = dict(r)
            nr["label"] = "IS1111"
            nr["subclass"] = f"UniProt_SeedTyped_IS1111_{r['subclass']}"
            assigned.append(nr)
    return assigned


def main():
    parser = argparse.ArgumentParser(description="构建 v4.0 Layer 1 三分类集 (OTHER_OR_NEG / IS110 / IS1111)")
    parser.add_argument("--out_dir", default="data/layer1")
    parser.add_argument("--gold_prot_fa", default="data/gold_standard/gold_standard_proteins.faa")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_prot_fa = Path(args.gold_prot_fa)
    assert gold_prot_fa.exists(), f"Missing {gold_prot_fa}; build Layer 3 gold standard first!"

    print("[1/4] Extracting authoritative IS110/IS1111 seeds from Targets + Durrant 2024...")
    raw_seeds = extract_authoritative_seeds()
    clean_seeds = mmseqs_filter_against_gold(raw_seeds, gold_prot_fa, tag="seeds")
    print(f"  -> raw_seeds={len(raw_seeds)}, clean_seeds={len(clean_seeds)} ({pd.Series([r['label'] for r in clean_seeds]).value_counts().to_dict()})")

    seed_fa = out_dir / "clean_subtype_seeds.faa"
    with seed_fa.open("w", encoding="utf-8") as fh:
        for r in clean_seeds:
            fh.write(f">{r['protein_id']}|{r['label']}\n{r['sequence']}\n")

    print("[2/4] Fetching cross-phylum UniProtKB PF01548 / PF02371 pool for subtype expansion...")
    u_pool = []
    for taxon_tag, q, lim in IS110_TAXON_QUERIES:
        batch = fetch_uniprot_batch(q, limit=lim, min_len=200, max_len=600, subclass=taxon_tag, label="UNASSIGNED", max_pages=3)
        print(f"  -> taxon {taxon_tag}: fetched {len(batch)}")
        u_pool.extend(batch)

    dedup_u = []
    seen_u_acc, seen_u_seq = set(), {r["sequence"] for r in clean_seeds}
    for r in u_pool:
        if r["protein_id"] not in seen_u_acc and r["sequence"] not in seen_u_seq:
            seen_u_acc.add(r["protein_id"])
            seen_u_seq.add(r["sequence"])
            dedup_u.append(r)

    clean_u = mmseqs_filter_against_gold(dedup_u, gold_prot_fa, tag="uniprot_is110")
    typed_u = assign_uniprot_subtypes_with_clean_seeds(clean_u, clean_seeds)
    print(f"  -> fetched_unique={len(dedup_u)}, post_gold_filter={len(clean_u)}, high_conf_typed={len(typed_u)} ({pd.Series([r['label'] for r in typed_u]).value_counts().to_dict()})")

    print("[3/4] Fetching OTHER_OR_NEG hard negatives (IS200/605 TnpB + DDE + RuvC + Fragments)...")
    neg_rows = []
    seen_neg_acc, seen_neg_seq = set(), set()
    for subclass, q, limit, min_l, max_l in NEG_QUERY_SPECS:
        batch = fetch_uniprot_batch(q, limit, min_l, max_l, subclass, "OTHER_OR_NEG", max_pages=3)
        for r in batch:
            if r["protein_id"] not in seen_neg_acc and r["sequence"] not in seen_neg_seq:
                seen_neg_acc.add(r["protein_id"])
                seen_neg_seq.add(r["sequence"])
                neg_rows.append(r)
    clean_neg = mmseqs_filter_against_gold(neg_rows, gold_prot_fa, tag="neg")
    print(f"  -> neg_fetched={len(neg_rows)}, post_gold_filter={len(clean_neg)}")

    print("[4/4] Balancing OTHER_OR_NEG / IS110 / IS1111 and writing outputs...")
    all_rows = clean_seeds + typed_u + clean_neg
    df = pd.DataFrame(all_rows).drop_duplicates(subset=["sequence"]).reset_index(drop=True)
    if "protein_name" in df.columns:
        df = df.drop(columns=["protein_name"])

    raw_counts = df["label"].value_counts().to_dict()
    print(f"  -> pre-balance class counts: {raw_counts}")
    min_cls = min(raw_counts.values())
    cap = min(650, int(min_cls * 1.25))

    parts = []
    for lbl, grp in df.groupby("label"):
        if len(grp) > cap:
            is_seed = grp["subclass"].str.startswith(("Targets_", "Durrant2024_"))
            seed_part = grp[is_seed]
            other_part = grp[~is_seed]
            need = max(0, cap - len(seed_part))
            if need > 0 and len(other_part) > need:
                other_part = other_part.sample(n=need, random_state=args.seed)
            parts.append(pd.concat([seed_part, other_part], ignore_index=True))
        else:
            parts.append(grp)
    balanced = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    csv_path = out_dir / "proteins_raw.csv"
    faa_path = out_dir / "proteins_raw.faa"
    summary_path = out_dir / "layer1_summary.json"

    balanced.to_csv(csv_path, index=False)
    with faa_path.open("w", encoding="utf-8") as fh:
        for _, row in balanced.iterrows():
            fh.write(f">{row['protein_id']}|{row['label']}|{row['subclass']}\n{row['sequence']}\n")

    shutil.rmtree(TMP_DIR, ignore_errors=True)

    summary = {
        "version": "v4.0",
        "anti_leakage_pre_filter": "MMseqs2 --min-seq-id 0.3 -c 0.5 --cov-mode 0",
        "total_sequences": int(len(balanced)),
        "class_counts": balanced["label"].value_counts().to_dict(),
        "subclass_counts": balanced["subclass"].value_counts().to_dict(),
        "csv": str(csv_path),
        "fasta": str(faa_path),
        "clean_subtype_seeds_faa": str(seed_fa),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DONE] v4.0 Layer 1 protein dataset built:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
