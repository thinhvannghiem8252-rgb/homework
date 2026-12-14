"""
Stage 2 双口径 MMseqs2 防泄露审计与数据集切分脚本（v4.0 —— 聚焦 IS110 / IS1111）：
1) Layer 1 蛋白三分类集（OTHER_OR_NEG / IS110 / IS1111）vs Layer 3 新 50 例金标准：
   - 统一采用国际标准 UniRef30/MMseqs2 口径（--min-seq-id 0.3 -c 0.5 --cov-mode 0），含直接检索与全量联合聚类双剔除；
   - 按 30% 聚类簇分层 8:2 划分 data/splits/train_30.csv 与 data/splits/val_30.csv；
   - 终审复检确认 Layer 1 清洗集与 Layer 3 重叠严格为 0，且 train_30 与 val_30 重叠簇严格为 0。
2) Layer 2 (187 株 NCBI 精简库) vs Layer 3 新 50 例金标准（双口径隔离）：
   - 【口径 A：RLVR 训练集严格去重】仅保留 IS110/IS1111 专属 HMM (PF01548 / PF02371) 候选位点
     （自动复用已扫全量缓存以加速，或无缓存时完整重扫 compact_db.fa），执行双向 MMseqs2 过滤
     （蛋白 >=30%, -c 0.5 或转座子核酸 >=80% 一律剔除），终审复检重叠严格为 0；
   - 【口径 B：Step 2 检索参考库去自身留空位】用 minimap2 标注 compact_db.fa 中与 Layer 3 相同的自拷贝 contig，
     输出 data/layer2/ref_db_self_exclude.json 供盲测时仅排除原菌株自拷贝、保留近缘无插入空位基因组。
3) 全部审计结果与复检证明写入 logs/leakage_audit.txt。
"""
from __future__ import annotations

import json
import random
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pyhmmer
import pyrodigal
from Bio import SeqIO

TMP_DIR = Path("data/_tmp_mmseqs")
LOG_PATH = Path("logs/leakage_audit.txt")
IS110_HMM_SET = {"PF01548", "PF02371", "DEDD_Tnp_IS110", "Transposase_20"}


def run_mmseqs_search(query_fa: Path, target_fa: Path, out_m8: Path, min_seq_id: float, is_nuc: bool = False) -> set[str]:
    """执行严格 MMseqs2 easy-search（蛋白标准口径 -c 0.5 --cov-mode 0，核酸 -c 0.0 且 alnlen>=50）返回命中 query ID。"""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_sub = TMP_DIR / f"sub_{out_m8.stem}"
    shutil.rmtree(tmp_sub, ignore_errors=True)
    cmd = [
        "mmseqs",
        "easy-search",
        str(query_fa),
        str(target_fa),
        str(out_m8),
        str(tmp_sub),
        "--min-seq-id",
        str(min_seq_id),
        "--format-output",
        "query,target,pident,alnlen,evalue",
    ]
    if is_nuc:
        cmd += ["-c", "0.0", "--search-type", "3", "-e", "1e-3"]
    else:
        cmd += ["-c", "0.5", "--cov-mode", "0", "-s", "7.5", "-e", "1e-3"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    hits: set[str] = set()
    if out_m8.exists():
        for line in out_m8.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cols = line.split("\t")
            q, pident, alnlen = cols[0], float(cols[2]), int(cols[3])
            min_len = 50 if is_nuc else 50
            if pident >= min_seq_id * 100.0 and alnlen >= min_len:
                hits.add(q)
    shutil.rmtree(tmp_sub, ignore_errors=True)
    return hits


def cluster_proteins_30(faa_path: Path, prefix: Path) -> dict[str, str]:
    """用 MMseqs2 30% 一致性 (-c 0.5 --cov-mode 0) 聚类，返回 {member_id: rep_id}。"""
    tmp_sub = TMP_DIR / f"clu_{prefix.name}"
    shutil.rmtree(tmp_sub, ignore_errors=True)
    cmd = [
        "mmseqs",
        "easy-cluster",
        str(faa_path),
        str(prefix),
        str(tmp_sub),
        "--min-seq-id",
        "0.3",
        "-c",
        "0.5",
        "--cov-mode",
        "0",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tsv = Path(f"{prefix}_cluster.tsv")
    mem2rep: dict[str, str] = {}
    for line in tsv.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rep, mem = line.split("\t")[:2]
            mem2rep[mem] = rep
    shutil.rmtree(tmp_sub, ignore_errors=True)
    return mem2rep


def audit_layer1_and_split(gold_prot_fa: Path) -> dict:
    l1_csv = Path("data/layer1/proteins_raw.csv")
    df = pd.read_csv(l1_csv)
    clean_query_fa = TMP_DIR / "l1_query.faa"
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    with clean_query_fa.open("w", encoding="utf-8") as fh:
        for _, r in df.iterrows():
            fh.write(f">{r['protein_id']}\n{r['sequence']}\n")

    direct_leaks = run_mmseqs_search(clean_query_fa, gold_prot_fa, TMP_DIR / "l1_vs_l3.m8", min_seq_id=0.3, is_nuc=False)

    joint_fa = TMP_DIR / "l1_plus_l3.faa"
    gold_ids: set[str] = set()
    with joint_fa.open("w", encoding="utf-8") as fh:
        for _, r in df.iterrows():
            fh.write(f">{r['protein_id']}\n{r['sequence']}\n")
        for rec in SeqIO.parse(str(gold_prot_fa), "fasta"):
            gid = f"GOLD__{rec.id}"
            gold_ids.add(gid)
            fh.write(f">{gid}\n{str(rec.seq)}\n")

    mem2rep = cluster_proteins_30(joint_fa, TMP_DIR / "joint_l1_l3")
    gold_reps = {mem2rep[g] for g in gold_ids if g in mem2rep}
    cluster_leaks = {m for m, rep in mem2rep.items() if rep in gold_reps and m not in gold_ids}

    all_leaks = direct_leaks | cluster_leaks
    df_clean = df[~df["protein_id"].isin(all_leaks)].reset_index(drop=True)

    l1_clean_fa = Path("data/layer1/proteins_clean.faa")
    with l1_clean_fa.open("w", encoding="utf-8") as fh:
        for _, r in df_clean.iterrows():
            fh.write(f">{r['protein_id']}\n{r['sequence']}\n")

    clean_mem2rep = cluster_proteins_30(l1_clean_fa, TMP_DIR / "l1_clean_clu")
    df_clean["cluster_rep"] = df_clean["protein_id"].map(lambda x: clean_mem2rep.get(x, x))

    rng = random.Random(42)
    train_reps: set[str] = set()
    val_reps: set[str] = set()
    rep_groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for rep, grp in df_clean.groupby("cluster_rep"):
        maj_label = grp["label"].mode().iloc[0]
        rep_groups[maj_label].append((rep, len(grp)))

    for lbl, rep_sizes in sorted(rep_groups.items()):
        rng.shuffle(rep_sizes)
        total_n = sum(sz for _, sz in rep_sizes)
        target_val = max(1, int(round(total_n * 0.2)))
        cur_val = 0
        for rep, sz in rep_sizes:
            if cur_val < target_val and (cur_val + sz <= target_val * 1.35 or cur_val == 0):
                val_reps.add(rep)
                cur_val += sz
            else:
                train_reps.add(rep)

    train_df = df_clean[df_clean["cluster_rep"].isin(train_reps)].reset_index(drop=True)
    val_df = df_clean[df_clean["cluster_rep"].isin(val_reps)].reset_index(drop=True)

    splits_dir = Path("data/splits")
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train_30.csv", index=False)
    val_df.to_csv(splits_dir / "val_30.csv", index=False)

    post_leaks = run_mmseqs_search(l1_clean_fa, gold_prot_fa, TMP_DIR / "l1_post_audit.m8", min_seq_id=0.3, is_nuc=False)
    # 同时复检联合聚类 0 重叠
    post_joint_fa = TMP_DIR / "l1_clean_plus_l3.faa"
    with post_joint_fa.open("w", encoding="utf-8") as fh:
        for _, r in df_clean.iterrows():
            fh.write(f">{r['protein_id']}\n{r['sequence']}\n")
        for rec in SeqIO.parse(str(gold_prot_fa), "fasta"):
            fh.write(f">GOLD__{rec.id}\n{str(rec.seq)}\n")
    post_m2r = cluster_proteins_30(post_joint_fa, TMP_DIR / "post_joint_l1_l3")
    post_greps = {post_m2r[g] for g in gold_ids if g in post_m2r}
    post_clu_leaks = {m for m, rep in post_m2r.items() if rep in post_greps and m not in gold_ids}

    train_val_cluster_overlap = len(set(train_df["cluster_rep"]) & set(val_df["cluster_rep"]))
    assert len(post_leaks) == 0 and len(post_clu_leaks) == 0, f"Post-clean Layer 1 leakage: direct={len(post_leaks)}, clu={len(post_clu_leaks)}"
    assert train_val_cluster_overlap == 0, "Train/Val cluster overlap non-zero!"

    return {
        "raw_count": int(len(df)),
        "removed_direct_30pct": len(direct_leaks),
        "removed_cluster_30pct": len(cluster_leaks),
        "removed_total": len(all_leaks),
        "clean_count": int(len(df_clean)),
        "train_30_count": int(len(train_df)),
        "val_30_count": int(len(val_df)),
        "train_class_counts": train_df["label"].value_counts().to_dict(),
        "val_class_counts": val_df["label"].value_counts().to_dict(),
        "post_audit_overlaps_vs_layer3": len(post_leaks) + len(post_clu_leaks),
        "train_val_cluster_overlap": train_val_cluster_overlap,
    }


def annotate_l2_subtypes(clean_faa: Path, seeds_faa: Path) -> dict[str, str]:
    """利用零泄露的 Layer 1 权威种子对安全 Layer 2 候选蛋白给出初步 IS110 / IS1111 亚型提示。"""
    if not seeds_faa.exists():
        return {}
    m8 = TMP_DIR / "l2_vs_seeds.m8"
    sub = TMP_DIR / "sub_l2_type"
    shutil.rmtree(sub, ignore_errors=True)
    subprocess.run(
        [
            "mmseqs", "easy-search", str(clean_faa), str(seeds_faa), str(m8), str(sub),
            "-s", "7.5", "-e", "1e-5",
            "--format-output", "query,target,pident,alnlen,evalue,bits",
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    best: dict[str, tuple[float, str]] = {}
    if m8.exists():
        for ln in m8.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            q, t, _, _, _, bits = ln.split("\t")
            lbl = t.split("|")[-1] if "|" in t else "IS110"
            bf = float(bits)
            if q not in best or bf > best[q][0]:
                best[q] = (bf, lbl)
    shutil.rmtree(sub, ignore_errors=True)
    return {q: v[1] for q, v in best.items()}


def load_or_scan_layer2_is110(compact_db_fa: Path, hmm_path: Path, l2_dir: Path) -> tuple[int, pd.DataFrame, list[tuple[str, str]], list[tuple[str, str]]]:
    """若已存在全量 compact_db 扫描缓存（含 PF01548/PF02371），直接过滤复用；否则执行全量扫描。"""
    cache_tsv = l2_dir / "_v3_all_candidates_raw.tsv"
    cache_faa = l2_dir / "_v3_all_candidates_raw.faa"
    cache_fna = l2_dir / "_v3_all_candidates_raw.fna"

    # 若尚未归档原始全量扫描结果，先将现有 l2_candidates_raw.* 备份为只读缓存
    orig_tsv = l2_dir / "l2_candidates_raw.tsv"
    if not cache_tsv.exists() and orig_tsv.exists():
        shutil.copy2(orig_tsv, cache_tsv)
        shutil.copy2(l2_dir / "l2_candidates_raw.faa", cache_faa)
        shutil.copy2(l2_dir / "l2_candidates_raw.fna", cache_fna)

    if cache_tsv.exists() and cache_faa.exists() and cache_fna.exists():
        print("[CACHE] Reusing full 520-contig scan cache and filtering strictly to PF01548/PF02371 (IS110/IS1111)...")
        df_all = pd.read_csv(cache_tsv, sep="\t")
        mask = df_all["hmm_acc"].isin(IS110_HMM_SET) | df_all["hmm_name"].isin(IS110_HMM_SET)
        df_l2 = df_all[mask].copy().reset_index(drop=True)
        keep_ids = set(df_l2["locus_id"])
        prots = [(r.id, str(r.seq)) for r in SeqIO.parse(str(cache_faa), "fasta") if r.id in keep_ids]
        dnas = [(r.id, str(r.seq)) for r in SeqIO.parse(str(cache_fna), "fasta") if r.id in keep_ids]
        n_contigs = sum(1 for _ in (compact_db_fa.parent / "compact_db.fa.fai").read_text().splitlines() if _.strip())
        return n_contigs, df_l2, prots, dnas

    with pyhmmer.plan7.HMMFile(str(hmm_path)) as hf:
        hmms = list(hf)
    alphabet = pyhmmer.easel.Alphabet.amino()
    gf = pyrodigal.GeneFinder(meta=True)
    loci_rows, loci_prots, loci_dnas = [], [], []
    contig_idx = 0
    for rec in SeqIO.parse(str(compact_db_fa), "fasta"):
        contig_idx += 1
        seq_str = str(rec.seq).upper()
        if len(seq_str) < 3000:
            continue
        genes = list(gf.find_genes(seq_str))
        if not genes:
            continue
        orf_map, dseqs = {}, []
        for gi, g in enumerate(genes):
            aa = g.translate()
            if len(aa) < 70:
                continue
            oid = f"c{contig_idx}_g{gi}"
            orf_map[oid] = (g.begin - 1, g.end, "+" if g.strand == 1 else "-", aa)
            dseqs.append(pyhmmer.easel.TextSequence(name=oid.encode(), sequence=aa).digitize(alphabet))
        if not dseqs:
            continue
        best_per_orf = {}
        for th in pyhmmer.hmmsearch(hmms, dseqs, cpus=4, E=1e-2):
            qname = th.query.name.decode() if isinstance(th.query.name, bytes) else str(th.query.name)
            qacc_raw = getattr(th.query, "accession", None)
            qacc = (qacc_raw.decode() if isinstance(qacc_raw, bytes) else str(qacc_raw)).split(".")[0] if qacc_raw else qname
            for h in th:
                hname = h.name.decode() if isinstance(h.name, bytes) else str(h.name)
                ev = float(h.evalue)
                if hname not in best_per_orf or ev < best_per_orf[hname][0]:
                    best_per_orf[hname] = (ev, qname, qacc, float(h.score))
        for oid, (ev, qname, qacc, score) in best_per_orf.items():
            s, e, strand, aa = orf_map[oid]
            if not ({qname, qacc} & IS110_HMM_SET):
                continue
            lid = f"L2_{len(loci_rows)+1:05d}"
            win_s, win_e = max(0, s - 2000), min(len(seq_str), e + 2000)
            loci_rows.append({
                "locus_id": lid, "contig_id": rec.id, "assembly": rec.id.split("|")[0],
                "orf_start": s, "orf_end": e, "strand": strand, "win_start": win_s, "win_end": win_e,
                "hmm_name": qname, "hmm_acc": qacc, "evalue": ev, "score": score,
                "prelim_route": "IS110", "aa_len": len(aa),
            })
            loci_prots.append((lid, aa))
            loci_dnas.append((lid, seq_str[win_s:win_e]))
    return contig_idx, pd.DataFrame(loci_rows), loci_prots, loci_dnas


def scan_layer2_and_audit(compact_db_fa: Path, hmm_path: Path, gold_prot_fa: Path, gold_elem_fa: Path) -> dict:
    """对 Layer 2 全部 IS110/IS1111 候选位点执行双口径防泄露过滤与复检。"""
    l2_dir = Path("data/layer2")
    l2_dir.mkdir(parents=True, exist_ok=True)

    contig_idx, df_l2, loci_prots, loci_dnas = load_or_scan_layer2_is110(compact_db_fa, hmm_path, l2_dir)

    raw_faa = l2_dir / "l2_candidates_raw.faa"
    raw_fna = l2_dir / "l2_candidates_raw.fna"
    with raw_faa.open("w", encoding="utf-8") as fh:
        for lid, aa in loci_prots:
            fh.write(f">{lid}\n{aa}\n")
    with raw_fna.open("w", encoding="utf-8") as fh:
        for lid, dna in loci_dnas:
            fh.write(f">{lid}\n{dna}\n")
    df_l2.to_csv(l2_dir / "l2_candidates_raw.tsv", sep="\t", index=False)

    # 口径 A：RLVR 训练集严格双向防泄露（蛋白 >=30% (-c 0.5) 或转座子核酸 >=80% 一律剔除）
    prot_leaks = run_mmseqs_search(raw_faa, gold_prot_fa, TMP_DIR / "l2_prot_vs_l3.m8", min_seq_id=0.3, is_nuc=False)
    nuc_leaks = run_mmseqs_search(raw_fna, gold_elem_fa, TMP_DIR / "l2_nuc_vs_l3.m8", min_seq_id=0.8, is_nuc=True)
    all_l2_leaks = prot_leaks | nuc_leaks

    df_l2_clean = df_l2[~df_l2["locus_id"].isin(all_l2_leaks)].reset_index(drop=True)
    clean_ids = set(df_l2_clean["locus_id"])
    clean_faa = l2_dir / "l2_rlvr_clean.faa"
    clean_fna = l2_dir / "l2_rlvr_clean.fna"
    with clean_faa.open("w", encoding="utf-8") as fh:
        for lid, aa in loci_prots:
            if lid in clean_ids:
                fh.write(f">{lid}\n{aa}\n")
    with clean_fna.open("w", encoding="utf-8") as fh:
        for lid, dna in loci_dnas:
            if lid in clean_ids:
                fh.write(f">{lid}\n{dna}\n")

    subtype_hints = annotate_l2_subtypes(clean_faa, Path("data/layer1/clean_subtype_seeds.faa"))
    df_l2_clean["prelim_route"] = df_l2_clean["locus_id"].map(lambda x: subtype_hints.get(x, "IS110"))
    df_l2_clean.to_csv(l2_dir / "l2_rlvr_clean.tsv", sep="\t", index=False)

    # 终审复检：清洗后 Layer 2 RLVR 位点与 Layer 3 蛋白 (>=30%) 及核酸 (>=80%) 重叠严格为 0
    post_prot = run_mmseqs_search(clean_faa, gold_prot_fa, TMP_DIR / "l2_post_prot.m8", min_seq_id=0.3, is_nuc=False)
    post_nuc = run_mmseqs_search(clean_fna, gold_elem_fa, TMP_DIR / "l2_post_nuc.m8", min_seq_id=0.8, is_nuc=True)
    assert len(post_prot) == 0 and len(post_nuc) == 0, f"Post-clean L2 leakage: prot={len(post_prot)}, nuc={len(post_nuc)}"

    # 口径 B：Step 2 检索参考库去自身留空位
    proc = subprocess.run(
        ["minimap2", "-x", "asm5", str(compact_db_fa), str(gold_elem_fa)],
        capture_output=True,
        text=True,
        check=True,
    )
    self_exclude: dict[str, list[str]] = defaultdict(list)
    for line in proc.stdout.splitlines():
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        qname, qlen = cols[0], int(cols[1])
        qcov = (int(cols[3]) - int(cols[2])) / max(1, qlen)
        tname = cols[5]
        nmatch, blen = int(cols[9]), int(cols[10])
        ident = nmatch / max(1, blen)
        if ident >= 0.99 and qcov >= 0.90:
            if tname not in self_exclude[qname]:
                self_exclude[qname].append(tname)

    (l2_dir / "ref_db_self_exclude.json").write_text(
        json.dumps(dict(self_exclude), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "scanned_contigs": contig_idx,
        "raw_candidate_loci": int(len(df_l2)),
        "removed_prot_30pct": len(prot_leaks),
        "removed_nuc_80pct": len(nuc_leaks),
        "removed_union": len(all_l2_leaks),
        "clean_rlvr_loci": int(len(df_l2_clean)),
        "clean_route_counts": df_l2_clean["prelim_route"].value_counts().to_dict(),
        "post_audit_prot_overlaps": len(post_prot),
        "post_audit_nuc_overlaps": len(post_nuc),
        "ref_db_self_copy_elements_flagged": len(self_exclude),
        "ref_db_self_copy_contigs_total": sum(len(v) for v in self_exclude.values()),
    }


def main():
    gold_prot_fa = Path("data/gold_standard/gold_standard_proteins.faa")
    gold_elem_fa = Path("data/gold_standard/gold_standard_elements.fna")
    compact_db_fa = Path("data/ncbi_compact_db/compact_db.fa")
    hmm_path = Path("data/hmms/is_transposase.hmm")

    l1_res = audit_layer1_and_split(gold_prot_fa)
    l2_res = scan_layer2_and_audit(compact_db_fa, hmm_path, gold_prot_fa, gold_elem_fa)

    shutil.rmtree(TMP_DIR, ignore_errors=True)

    report = {
        "version": "v4.0",
        "policy": "v4.0 Dual-Policy Anti-Leakage (IS110/IS1111 Focused: MMseqs2 30% -c 0.5 + 80% nuc Dedup vs Self-Excluded RefDB Preserving Empty Sites)",
        "layer1_audit": l1_res,
        "layer2_audit": l2_res,
        "hard_gate_zero_overlap_passed": (
            l1_res["post_audit_overlaps_vs_layer3"] == 0
            and l1_res["train_val_cluster_overlap"] == 0
            and l2_res["post_audit_prot_overlaps"] == 0
            and l2_res["post_audit_nuc_overlaps"] == 0
        ),
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "========================================================================",
        "IS-RNA-Scout v4.0 MMseqs2 双口径防泄露审计报告 (logs/leakage_audit.txt)",
        "========================================================================",
        "",
        "[1] Layer 1 (OTHER_OR_NEG / IS110 / IS1111 三分类蛋白集) vs Layer 3 (50 例金标准)",
        f"  - 防泄露口径：MMseqs2 --min-seq-id 0.3 -c 0.5 --cov-mode 0 (直搜 + 30% 联合聚类)",
        f"  - 原始序列数：{l1_res['raw_count']}",
        f"  - 剔除蛋白一致性 >= 30% 直接命中：{l1_res['removed_direct_30pct']}",
        f"  - 剔除与 Layer 3 同 30% 聚类簇：{l1_res['removed_cluster_30pct']}",
        f"  - 合计剔除：{l1_res['removed_total']} | 清洗后保留：{l1_res['clean_count']}",
        f"  - 30% 聚类分层 8:2 划分：train_30={l1_res['train_30_count']} {l1_res['train_class_counts']}, val_30={l1_res['val_30_count']} {l1_res['val_class_counts']}",
        f"  - 【终审复检】清洗后与 Layer 3 重叠数（直搜+聚类）：{l1_res['post_audit_overlaps_vs_layer3']} (要求严格为 0)",
        f"  - 【终审复检】train_30 与 val_30 重叠簇数：{l1_res['train_val_cluster_overlap']} (要求严格为 0)",
        "",
        "[2] Layer 2 (187 株 NCBI 精简库 IS110/IS1111 专属扫描) vs Layer 3 (50 例金标准)",
        f"  - 扫描 contig 数：{l2_res['scanned_contigs']} | 检出 IS110/IS1111 候选位点数：{l2_res['raw_candidate_loci']}",
        "  - 口径 A（RLVR 训练集严格双向去重）：",
        f"    * 剔除蛋白一致性 >= 30% (-c 0.5)：{l2_res['removed_prot_30pct']}",
        f"    * 剔除核酸一致性 >= 80%：{l2_res['removed_nuc_80pct']}",
        f"    * 合计剔除（并集）：{l2_res['removed_union']} | 清洗后安全 RLVR 候选位点：{l2_res['clean_rlvr_loci']} {l2_res['clean_route_counts']}",
        f"    * 【终审复检】清洗后蛋白重叠数：{l2_res['post_audit_prot_overlaps']} | 核酸重叠数：{l2_res['post_audit_nuc_overlaps']} (要求严格为 0)",
        "  - 口径 B（Step 2 检索参考库去自身留空位）：",
        f"    * 已标注 Layer 3 自拷贝命中元件数：{l2_res['ref_db_self_copy_elements_flagged']}（共 {l2_res['ref_db_self_copy_contigs_total']} 条自拷贝 contig 记录于 data/layer2/ref_db_self_exclude.json）",
        "    * 其余近缘无插入空位基因组完整保留于 compact_db.fa 以支撑 minimap2 空位分解",
        "",
        f"[FINAL GATE] ZERO_LEAKAGE_PASSED = {report['hard_gate_zero_overlap_passed']}",
        "========================================================================",
        json.dumps(report, ensure_ascii=False, indent=2),
    ]
    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:30]))
    assert report["hard_gate_zero_overlap_passed"], "Hard gate failed!"


if __name__ == "__main__":
    main()
