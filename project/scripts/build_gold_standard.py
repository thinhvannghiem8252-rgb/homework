"""
Layer 3（50 例零虚构文献金标准）全自动公开构建脚本（v4.0 —— 全面聚焦 IS110 / IS1111）：
严格禁止凭记忆编造任何序列或坐标，全部 50 条位点 100% 溯源至公开论文附表、官方仓库与 NCBI RefSeq/GenBank：
1) 15 例 IS110（Bridge RNA，LE 极性）：
   - IS621：Durrant et al. (Nature 2024) SupplementaryTable2.xlsx 实测 177 nt bridge_RNA_T-WT_D-WT
   - 其余 14 例：Siddiquee et al. (Nat Commun 2024, AtaideLab/Targets) 100% 全长命中 NCBI 真实基因组，
     经 PyHMMER (PF01548/PF02371) 验证全长转座酶且 LE >= 120 nt > RE，不同基因组 accession 去冗余。
2) 15 例 IS1111（seekRNA，RE 极性）：
   - ISEc11：Siddiquee et al. (Nat Commun 2024) MOESM3 pSFA76 实测 271 nt seekRNA (1127-1397, RE)
   - 其余 14 例：Siddiquee et al. (Nat Commun 2024, AtaideLab/Targets) 100% 全长命中 NCBI 真实基因组，
     经 PyHMMER (PF01548/PF02371) 验证全长转座酶且 RE >= 120 nt > LE，不同基因组 accession 去冗余。
3) 20 例困难阴性对照（NEGATIVE）：
   - 6 例 IS200/IS605（TnpB ωRNA 系统，来自 Xiang 2024 / Altae-Tran 2021 真实 RefSeq 位点，验证不误判其他 RNA 引导 IS）
   - 7 例普通 DDE 转座酶（E. coli K-12 MG1655 IS1/IS2/IS3/IS5/IS30/IS186）
   - 7 例非 IS 持家/核酸酶（RuvC/RecG/EndoV/UvrC/lac/dnaA）
   全部 20 例阴性均经 IS110/IS1111 专属 HMM (PF01548 + PF02371) 严格核验 0 显著命中 (E < 1e-3)。
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import openpyxl
import pandas as pd
import pyhmmer
import pyrodigal
import requests
from Bio import SeqIO
from Bio.Seq import Seq

EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

OUT_DIR = Path("data/gold_standard")
BACKUP_DIR = OUT_DIR / "_v3_backup"
SUPP_DIR = OUT_DIR / "supp_tables"
REPO_DIR = OUT_DIR / "raw_repos"


def fetch_ncbi_nuccore_window(acc: str, start_1b: int, stop_1b: int) -> tuple[str, str]:
    """通过 NCBI E-utilities efetch 拉取指定核酸 accession 的 [start_1b, stop_1b] 真实基因组切片。"""
    params = {
        "db": "nuccore",
        "id": acc,
        "rettype": "fasta",
        "retmode": "text",
        "seq_start": max(1, int(start_1b)),
        "seq_stop": max(1, int(stop_1b)),
    }
    for attempt in range(4):
        try:
            r = requests.get(EFETCH_URL, params=params, headers={"User-Agent": "is-rna-scout/4.0"}, timeout=45)
            r.raise_for_status()
            lines = [ln.strip() for ln in r.text.splitlines() if ln.strip()]
            if lines and lines[0].startswith(">"):
                header = lines[0][1:].split()[0]
                seq = "".join(lines[1:]).upper()
                if len(seq) >= 500:
                    return header, seq
        except Exception:
            pass
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed efetch for {acc}:{start_1b}-{stop_1b}")


def find_exact_on_seq(genome_seq: str, query_dna: str) -> tuple[int, int, str] | None:
    """在 genome_seq 正链或负链上执行 100% 精确子串定位，返回 0-based (start, end, strand)。"""
    q = query_dna.upper().replace("U", "T")
    pos = genome_seq.find(q)
    if pos != -1:
        return pos, pos + len(q), "+"
    rc_q = str(Seq(q).reverse_complement())
    pos_rc = genome_seq.find(rc_q)
    if pos_rc != -1:
        return pos_rc, pos_rc + len(q), "-"
    return None


def load_v3_cache() -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    """加载 v3.1 已拉取并校验过的基因组窗口与蛋白缓存，避免重复请求 NCBI。"""
    tsv_p = BACKUP_DIR / "gold_standard_50.tsv"
    fa_p = BACKUP_DIR / "gold_standard_50.fa"
    prot_p = BACKUP_DIR / "gold_standard_proteins.faa"
    if not (tsv_p.exists() and fa_p.exists()):
        return pd.DataFrame(), {}, {}
    df_old = pd.read_csv(tsv_p, sep="\t")
    fa_old = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(fa_p), "fasta")}
    prot_old = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(prot_p), "fasta")} if prot_p.exists() else {}
    return df_old, fa_old, prot_old


def has_is110_hmm_hit(aa_seqs: list[str], hmms: list) -> bool:
    """核验蛋白列表是否命中 IS110/IS1111 专属 HMM (PF01548 / PF02371, E < 1e-3)。"""
    if not aa_seqs:
        return False
    alphabet = pyhmmer.easel.Alphabet.amino()
    dseqs = [
        pyhmmer.easel.TextSequence(name=f"s{i}".encode(), sequence=aa).digitize(alphabet)
        for i, aa in enumerate(aa_seqs)
        if aa
    ]
    if not dseqs:
        return False
    for th in pyhmmer.hmmsearch(hmms, dseqs, cpus=2, E=1e-3):
        if len(th) > 0:
            return True
    return False


def build_is110_and_is1111_30(
    hmms: list,
    fa_cache: dict[str, str],
) -> tuple[list[dict], list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """
    构建 30 例阳性金标准：15 例 IS110 (LE) + 15 例 IS1111 (RE)。
    严格要求：100% NCBI 精确匹配、经 PF01548/PF02371 验证、不同基因组 accession 与非重复 RNA/蛋白。
    """
    wb_d = openpyxl.load_workbook(
        SUPP_DIR / "durrant_unzipped/2023-09-16026B-s3/2023-09-16026B-SupplementaryTable2.xlsx",
        read_only=True,
        data_only=True,
    )
    is621_brna_dna = None
    for r in wb_d["Key bridge RNAs Used"].iter_rows(values_only=True):
        if r and r[0] and "T-WT_D-WT" in str(r[0]):
            is621_brna_dna = re.sub(r"\s+", "", str(r[3])).upper().replace("U", "T")
            break
    wb_d.close()
    assert is621_brna_dna, "Failed to parse IS621 bridge_RNA_T-WT_D-WT from Durrant 2024!"

    elem_seqs = {
        rec.id: str(rec.seq).upper()
        for rec in SeqIO.parse(str(REPO_DIR / "Targets/Input/IS110_complete.fasta"), "fasta")
    }
    df_b = pd.read_csv(
        REPO_DIR / "Targets/Output/IS110_complete_Ident95_E0.bacterial_archaeal.blast.filtered",
        sep="\t",
    )
    df_b.columns = [c.lstrip("#") for c in df_b.columns]
    exact = df_b[(df_b["pident"] == 100.0) & (df_b["length"] == df_b["qlen"]) & (df_b["slen"] >= 10000)].copy()

    # 精选名录（优先保留 v3.1 已验证高口碑元件，排除 IS1000B/IS1492a/IS4321R 等重复拷贝）
    preferred_is110 = [
        "IS621", "IS1000A", "IS1547", "IS1663", "IS2112", "IS492", "ISAar16",
        "ISAfe3", "ISAisp4", "ISAli16", "ISArsp3", "ISAzo22", "ISBcen8",
        "ISBlma5", "ISBth166", "ISCARN2", "ISChy1", "ISCps5", "ISDesp5", "ISDsa1",
    ]
    preferred_is1111 = [
        "ISEc11", "ISPa11", "IS1111A", "IS4321L", "IS1492", "IS1618", "IS1111C",
        "IS884", "ISAcp5", "ISAfe1", "ISAs16", "ISAve1", "ISAzs32", "ISAzvi2",
        "ISBf1", "ISBli2", "ISCARN11", "ISCth1", "ISDrdi1", "ISFtu1",
    ]

    def pick_ordered_candidates(prefixes: list[str], is_1111: bool) -> list[pd.Series]:
        picked: list[pd.Series] = []
        used_q: set[str] = set()
        for pref in prefixes:
            sub = exact[exact["qseqid"].str.startswith(pref + "_")]
            if len(sub) > 0:
                r0 = sub.iloc[0]
                if r0["qseqid"] not in used_q and (("IS1111" in r0["qseqid"]) == is_1111):
                    picked.append(r0)
                    used_q.add(r0["qseqid"])
        for _, row in exact.iterrows():
            qid = row["qseqid"]
            if qid in used_q:
                continue
            if ("IS1111" in qid) == is_1111:
                picked.append(row)
                used_q.add(qid)
        return picked

    cands_110 = pick_ordered_candidates(preferred_is110, is_1111=False)
    cands_1111 = pick_ordered_candidates(preferred_is1111, is_1111=True)

    rows, fasta_recs, prot_recs, elem_recs = [], [], [], []
    gf = pyrodigal.GeneFinder(meta=True)
    used_sacc: set[str] = set()
    used_rna: set[str] = set()
    used_aa: set[str] = set()
    used_elem_prefix: set[str] = set()

    def process_group(cands: list[pd.Series], subtype: str, target_n: int, prefix_tag: str):
        count = 0
        for r0 in cands:
            if count >= target_n:
                break
            qid = r0["qseqid"]
            elem_name = qid.split("_")[0]
            # 避免同一家族同名变体（如 IS1000A/IS1000B, IS1492/IS1492a, IS4321/IS4321L）
            norm_prefix = re.sub(r"[a-zA-Z]$", "", elem_name) if elem_name not in ("IS621", "ISEc11", "ISPa11", "IS1111A", "IS1111C", "IS4321L") else elem_name
            if elem_name in used_elem_prefix or norm_prefix in used_elem_prefix:
                continue

            sacc = str(r0["sacc"])
            if sacc in used_sacc:
                continue

            elem_dna = elem_seqs[qid]
            elem_genes = list(gf.find_genes(elem_dna))
            if not elem_genes:
                continue
            main_orf = max(elem_genes, key=lambda g: g.end - g.begin)
            if main_orf.strand == -1:
                elem_dna = str(Seq(elem_dna).reverse_complement())
                elem_genes = list(gf.find_genes(elem_dna))
                main_orf = max(elem_genes, key=lambda g: g.end - g.begin)

            aa = main_orf.translate()
            if len(aa) < 250 or aa in used_aa:
                continue
            if not has_is110_hmm_hit([aa], hmms):
                continue

            orf_s, orf_e = main_orf.begin - 1, main_orf.end
            le_seq = elem_dna[:orf_s]
            re_seq = elem_dna[orf_e:]

            if elem_name == "IS621":
                ncr_side = "LE"
                expected_dna = is621_brna_dna
                citation = "Durrant et al., Nature 2024 (MOESM3 Table 1-2, IS621 bridge_RNA_T-WT_D-WT); Siddiquee et al., Nat Commun 2024"
            elif elem_name == "ISEc11":
                ncr_side = "RE"
                expected_dna = elem_seqs[qid][1126:1397]
                citation = "Siddiquee et al., Nat Commun 2024 (MOESM3 pSFA76 ISEc11 seekRNA 1127-1397 & AtaideLab/Targets)"
            else:
                if subtype == "IS110":
                    if len(le_seq) < 120 or len(le_seq) > 450 or len(le_seq) <= len(re_seq) + 20:
                        continue
                    ncr_side = "LE"
                    expected_dna = le_seq
                else:
                    if len(re_seq) < 120 or len(re_seq) > 450 or len(re_seq) <= len(le_seq) + 20:
                        continue
                    ncr_side = "RE"
                    expected_dna = re_seq
                citation = f"Siddiquee et al., Nat Commun 2024 (AtaideLab/Targets IS110_complete & 100% NCBI hit {sacc})"

            if expected_dna in used_rna:
                continue

            cid = f"GS_{subtype}_{elem_name}_{sacc}"
            s1, s2 = int(r0["sstart"]), int(r0["send"])
            lo, hi = min(s1, s2), max(s1, s2)
            slen = int(r0["slen"])
            win_lo = max(1, lo - 4000)
            win_hi = min(slen, hi + 4000)

            if cid in fa_cache:
                win_seq = fa_cache[cid]
            else:
                try:
                    _, win_seq = fetch_ncbi_nuccore_window(sacc, win_lo, win_hi)
                except Exception as exc:
                    print(f"[WARN] efetch failed for {elem_name} ({sacc}): {exc}")
                    continue

            ehit = find_exact_on_seq(win_seq, elem_dna)
            rna_hit = find_exact_on_seq(win_seq, expected_dna)
            if not ehit or not rna_hit:
                print(f"[WARN] Exact match failed for {elem_name} on {sacc}")
                continue

            rs, re_pos, rstrand = rna_hit
            count += 1
            used_sacc.add(sacc)
            used_rna.add(expected_dna)
            used_aa.add(aa)
            used_elem_prefix.add(elem_name)
            used_elem_prefix.add(norm_prefix)

            rows.append({
                "locus_id": f"GS_{prefix_tag}_{count:02d}_{elem_name}",
                "element_name": elem_name,
                "contig_id": cid,
                "strand": rstrand,
                "family": subtype,
                "subtype": subtype,
                "neg_category": "",
                "is_valid_is": True,
                "ncr_side": ncr_side,
                "rna_start": rs,
                "rna_end": re_pos,
                "rna_len": re_pos - rs,
                "expected_rna_seq": expected_dna.replace("T", "U"),
                "genome_accession": f"{sacc}:{win_lo}-{win_hi}",
                "source_citation": citation,
            })
            fasta_recs.append((cid, win_seq))
            prot_recs.append((f"{cid}_{subtype}", aa))
            elem_recs.append((f"{cid}_elem", elem_dna))
            print(f"[GS-{subtype} {count:02d}/15] {elem_name} on {sacc} [{rs}:{re_pos}] ({rstrand}) side={ncr_side} len={re_pos-rs}")

    process_group(cands_110, subtype="IS110", target_n=15, prefix_tag="IS110")
    process_group(cands_1111, subtype="IS1111", target_n=15, prefix_tag="IS1111")
    return rows, fasta_recs, prot_recs, elem_recs


def build_hard_negatives_20(
    hmms: list,
    df_old: pd.DataFrame,
    fa_cache: dict[str, str],
    prot_cache: dict[str, str],
) -> tuple[list[dict], list[tuple[str, str]], list[tuple[str, str]]]:
    """
    构建 20 例困难阴性对照（全部经 PF01548 + PF02371 严格核验 0 显著命中）：
    - 6 例 IS200/IS605 (TnpB)
    - 7 例普通 DDE 转座酶
    - 7 例非 IS 持家/核酸酶
    返回 (rows, fasta_recs, neg_is200_prot_recs) —— 将 6 例 IS200 蛋白也导出供 Layer 1 防泄露。
    """
    gf = pyrodigal.GeneFinder(meta=True)

    is200_names = ["ISDra2", "ISDge10", "ISNsp7", "ISTva1", "ISAepa1", "ISAam1"]
    dde_names = [
        "NEG_DDE_IS1_insA1",
        "NEG_DDE_IS1_insA2",
        "NEG_DDE_IS2_insC",
        "NEG_DDE_IS3_insE",
        "NEG_DDE_IS5_insH1",
        "NEG_DDE_IS30_insI",
        "NEG_DDE_IS186",
    ]
    hk_names = [
        "NEG_RecG_Ecoli",
        "NEG_RuvC_Bsub",
        "NEG_RuvC_Pae",
        "NEG_EndoV_Ecoli",
        "NEG_UvrC_Bsub",
        "NEG_Ctrl_Ecoli_lac",
        "NEG_Ctrl_Ecoli_dnaA",
    ]

    old_by_elem = {str(r["element_name"]): r for _, r in df_old.iterrows()}
    rows: list[dict] = []
    fasta_recs: list[tuple[str, str]] = []
    neg_prot_recs: list[tuple[str, str]] = []

    def add_neg(elem_name: str, neg_cat: str):
        assert elem_name in old_by_elem, f"Missing cached v3 element: {elem_name}"
        r = old_by_elem[elem_name]
        old_cid = str(r["contig_id"])
        seq = fa_cache[old_cid]
        genes = list(gf.find_genes(seq))
        aas = [g.translate() for g in genes]
        assert not has_is110_hmm_hit(aas, hmms), f"Negative {elem_name} unexpectedly hit IS110/IS1111 HMM!"

        idx = len(rows) + 1
        cid = f"GS_NEG_{idx:02d}_{neg_cat}_{elem_name}"
        citation = str(r["source_citation"]).replace("non-IS200/IS110", "non-IS110/IS1111")
        if neg_cat == "IS200_IS605_TnpB":
            citation = f"Hard Negative (IS200/605 TnpB control): {citation}; PyHMMER(PF01548/PF02371) verified 0 hits"
            # 同时导出该 TnpB 蛋白，供 Layer 1 OTHER_OR_NEG 防泄露过滤
            old_pid = f"{old_cid}_TnpB"
            if old_pid in prot_cache:
                neg_prot_recs.append((f"{cid}_TnpB", prot_cache[old_pid]))

        rows.append({
            "locus_id": f"GS_NEG_{idx:02d}_{elem_name}",
            "element_name": elem_name,
            "contig_id": cid,
            "strand": "+",
            "family": "NEGATIVE",
            "subtype": "NEGATIVE",
            "neg_category": neg_cat,
            "is_valid_is": False,
            "ncr_side": "",
            "rna_start": -1,
            "rna_end": -1,
            "rna_len": 0,
            "expected_rna_seq": "",
            "genome_accession": str(r["genome_accession"]),
            "source_citation": citation,
        })
        fasta_recs.append((cid, seq))
        print(f"[GS-NEG {idx:02d}/20] ({neg_cat}) {elem_name} len={len(seq)} (0 IS110/IS1111 HMM hits)")

    for name in is200_names:
        add_neg(name, "IS200_IS605_TnpB")
    for name in dde_names:
        add_neg(name, "DDE_transposase")
    for name in hk_names:
        add_neg(name, "Housekeeping_or_Nuclease")

    return rows, fasta_recs, neg_prot_recs


def main():
    hmm_path = "data/hmms/is_transposase.hmm"
    with pyhmmer.plan7.HMMFile(hmm_path) as hf:
        hmms = list(hf)
    assert len(hmms) == 2, f"Expected 2 IS110/IS1111 HMMs (PF01548/PF02371), got {len(hmms)}"

    df_old, fa_cache, prot_cache = load_v3_cache()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [1/2] Building 30 Positive Gold Standards (15 IS110 LE + 15 IS1111 RE) ===")
    r_pos, fa_pos, p_pos, e_pos = build_is110_and_is1111_30(hmms, fa_cache)

    print("=== [2/2] Building 20 Hard Negative Controls (6 IS200/605 + 7 DDE + 7 Housekeeping/Nuclease) ===")
    r_neg, fa_neg, p_neg_is200 = build_hard_negatives_20(hmms, df_old, fa_cache, prot_cache)

    all_rows = r_pos + r_neg
    all_fa = fa_pos + fa_neg
    # 将 30 例 IS110/IS1111 蛋白 + 6 例 IS200/605 困难阴性蛋白一并写入防泄露蛋白黑名单
    all_prots = p_pos + p_neg_is200
    all_elems = e_pos

    df = pd.DataFrame(all_rows)
    tsv_path = OUT_DIR / "gold_standard_50.tsv"
    fa_path = OUT_DIR / "gold_standard_50.fa"
    prot_path = OUT_DIR / "gold_standard_proteins.faa"
    elem_path = OUT_DIR / "gold_standard_elements.fna"
    prov_path = OUT_DIR / "gold_standard_provenance.md"

    df.to_csv(tsv_path, sep="\t", index=False)
    with fa_path.open("w", encoding="utf-8") as fh:
        for cid, seq in all_fa:
            fh.write(f">{cid}\n{seq}\n")
    with prot_path.open("w", encoding="utf-8") as fh:
        for pid, aa in all_prots:
            fh.write(f">{pid}\n{aa}\n")
    with elem_path.open("w", encoding="utf-8") as fh:
        for eid, dna in all_elems:
            fh.write(f">{eid}\n{dna}\n")

    n_110 = int((df["subtype"] == "IS110").sum())
    n_1111 = int((df["subtype"] == "IS1111").sum())
    n_neg = int((df["subtype"] == "NEGATIVE").sum())
    neg_breakdown = df[df["subtype"] == "NEGATIVE"]["neg_category"].value_counts().to_dict()

    md_lines = [
        "# Layer 3 金标准来源与坐标溯源清单（v4.0，50 例聚焦 IS110/IS1111，100% 实测/公开文献映射）\n",
        f"- 总计：**{len(df)}** 例（`IS110 (LE)`: {n_110}，`IS1111 (RE)`: {n_1111}，`NEGATIVE`: {n_neg} -> {neg_breakdown}）\n",
        "| # | locus_id | element | subtype | neg_category | strand | 0-based [start, end) | len | ncr_side | genome_accession | source_citation |",
        "|---|---|---|---|---|---|---:|---:|---|---|---|",
    ]
    for i, row in df.iterrows():
        coord = f"[{row['rna_start']}, {row['rna_end']})" if row["is_valid_is"] else "N/A"
        md_lines.append(
            f"| {i+1} | `{row['locus_id']}` | {row['element_name']} | {row['subtype']} | {row['neg_category'] or '-'} | `{row['strand']}` | `{coord}` | {row['rna_len']} | {row['ncr_side'] or '-'} | `{row['genome_accession']}` | {row['source_citation']} |"
        )
    prov_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\n[DONE] Built v4.0 Gold Standard: total={len(df)} (IS110={n_110}, IS1111={n_1111}, NEG={n_neg} {neg_breakdown})")
    assert n_110 == 15 and n_1111 == 15 and n_neg == 20, f"Expected 15/15/20, got {n_110}/{n_1111}/{n_neg}"


if __name__ == "__main__":
    main()
