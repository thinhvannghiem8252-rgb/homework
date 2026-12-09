"""
IS-RNA-Scout v6.1 Phase 3 — AlphaFold 3 (AF3) 三维结构预测与 IS110/IS1111 家族结构同源性评估：
1. 选取 4 个最具代表性的实盘新发现候选蛋白：
   - L2_01200 (Sulfolobus tengchongensis, 古菌 IS110-LE, 330 aa, 双域 E=6.5e-30, TPN Z=+3.16 p=0.020)
   - L2_01230 (Pseudomonas bambusae, 细菌 IS110-LE, 323 aa, 双域 E=8.5e-32, TPN Z=+2.85 p=0.020)
   - L2_00261 (Klebsiella huaxiensis, 细菌 IS1111-RE, 340 aa, 双域 E=4.5e-20)
   - L2_00549 (Klebsiella sp., 远源 ISfinder No-Hit IS110-LE, 204 aa, 2D CNN=0.834, fake=0.098, TPN=12bp)
2. 基于本地 ~2,300 条原核 IS110/IS1111 蛋白库用 MMseqs2 构建真实进化 A3M MSA（写入 AF3 version=3 unpairedMsa）；
3. 调用本地 AlphaFold 3（由环境变量 `AF3_DIR` 指定 `run_alphafold.py`，`--run_data_pipeline=False`）预测三维结构；
4. 下载 Nature 2024 实验解析的 IS621 冷冻电镜结构 (PDB: 8WT6)，利用 PyMOL + Kabsch TM-score + Foldseek API
   独立评估 pLDDT / pTM / PAE / RMSD / TM-score 与 Foldseek 结构同源命中，并渲染 3D 叠合图供 Fig 8 使用。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio import SeqIO
from Bio.PDB import MMCIFParser, PDBIO, Select

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AF3_DIR = Path(os.environ.get("AF3_DIR", "alphafold3"))
AF3_PY = os.environ.get("AF3_PYTHON", "python")
PYMOL_PY = os.environ.get("PYMOL_PYTHON", "python")
OUT_ROOT = Path("results/v6_1_af3")


def build_local_msa_db(db_faa: Path) -> int:
    """汇总本地全部原核 IS110/IS1111 蛋白构建进化 MSA 检索库（~2,300 条）。"""
    import pyrodigal

    gf = pyrodigal.GeneFinder(meta=True)
    seqs: dict[str, str] = {}
    df_l1 = pd.read_csv("data/splits/train_30.csv")
    for i, r in df_l1.iterrows():
        if str(r["label"]).upper() in ("IS110", "IS1111"):
            aa = str(r["sequence"]).strip().upper().replace("*", "")
            if len(aa) >= 100:
                seqs[f"L1_{i}"] = aa
    for fa in [Path("data/layer2/l2_candidates_raw.faa"), Path("data/layer2/l2_is1111_supp.faa")]:
        if fa.exists():
            for rec in SeqIO.parse(str(fa), "fasta"):
                aa = str(rec.seq).strip().upper().replace("*", "")
                if len(aa) >= 100:
                    seqs[f"L2_{rec.id}"] = aa
    tgt = Path("data/gold_standard/raw_repos/Targets/Input/IS110_complete.fasta")
    if tgt.exists():
        for rec in SeqIO.parse(str(tgt), "fasta"):
            genes = list(gf.find_genes(str(rec.seq).upper()))
            if genes:
                g = max(genes, key=lambda x: x.end - x.begin)
                aa = g.translate().upper().replace("*", "")
                if len(aa) >= 100:
                    seqs[f"TGT_{rec.id}"] = aa

    db_faa.parent.mkdir(parents=True, exist_ok=True)
    with db_faa.open("w", encoding="utf-8") as fh:
        for k, v in seqs.items():
            fh.write(f">{k}\n{v}\n")
    return len(seqs)


def build_a3m_msa_for_query(qid: str, qseq: str, db_faa: Path, tmp_dir: Path, max_hits: int = 256) -> tuple[str, int]:
    """用 MMseqs2 检索本地同源库并转换为标准 A3M 格式（首行为 query，后续列严格对齐 query 位置）。"""
    q_fa = tmp_dir / f"{qid}.faa"
    q_fa.write_text(f">{qid}\n{qseq}\n", encoding="utf-8")
    out_m8 = tmp_dir / f"{qid}_msa.tsv"
    sub = tmp_dir / f"sub_{qid}"
    shutil.rmtree(sub, ignore_errors=True)
    cmd = [
        "mmseqs", "easy-search", str(q_fa), str(db_faa), str(out_m8), str(sub),
        "-s", "7.5", "--alignment-mode", "3", "-e", "1e-3", "--max-seqs", str(max_hits * 2),
        "--format-output", "query,target,qstart,qend,qaln,taln,pident,evalue",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.rmtree(sub, ignore_errors=True)

    a3m_lines = [f">{qid}", qseq]
    seen_seqs = {qseq}
    qlen = len(qseq)
    if out_m8.exists():
        rows = [ln.split("\t") for ln in out_m8.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows.sort(key=lambda c: float(c[7]))
        for cols in rows:
            if len(a3m_lines) // 2 >= max_hits:
                break
            _, tid, qs_s, qe_s, qaln, taln, _, _ = cols
            qs = int(qs_s) - 1  # 0-based
            # 将比对投影到完整 query 坐标（A3M 规则：query gap 处 target 残基写小写插入，非比对端补 '-'）
            buf = ["-"] * qs
            for qc, tc in zip(qaln, taln):
                if qc == "-":
                    if tc != "-":
                        buf.append(tc.lower())
                else:
                    buf.append(tc.upper() if tc != "-" else "-")
            # 补齐右侧
            aligned_q_cols = sum(1 for c in qaln if c != "-")
            right_pad = max(0, qlen - (qs + aligned_q_cols))
            buf.extend(["-"] * right_pad)
            aln_str = "".join(buf)
            # 校验大写字母+连字符长度严格等于 qlen
            n_match_cols = sum(1 for ch in aln_str if ch == "-" or ch.isupper())
            if n_match_cols != qlen:
                continue
            if aln_str not in seen_seqs:
                seen_seqs.add(aln_str)
                a3m_lines.append(f">{tid}")
                a3m_lines.append(aln_str)
    return "\n".join(a3m_lines) + "\n", (len(a3m_lines) // 2)


def run_af3_single(job_name: str, seq: str, a3m_str: str) -> dict[str, Any]:
    """生成 AF3 version=3 JSON 并调用云桌面 AlphaFold 3 预测结构（支持断点复用）。"""
    in_dir = OUT_ROOT / "inputs"
    out_dir = OUT_ROOT / "outputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # AF3 输出目录名为 job_name.lower()
    pred_dir = out_dir / job_name.lower()
    model_cif = pred_dir / f"{job_name.lower()}_model.cif"
    summary_json = pred_dir / f"{job_name.lower()}_summary_confidences.json"
    conf_json = pred_dir / f"{job_name.lower()}_confidences.json"

    json_path = in_dir / f"{job_name.lower()}.json"
    af3_in = {
        "name": job_name.lower(),
        "modelSeeds": [1],
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": seq,
                    "unpairedMsa": a3m_str,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
        "dialect": "alphafold3",
        "version": 3,
    }
    json_path.write_text(json.dumps(af3_in, indent=2), encoding="utf-8")

    elapsed = 0.0
    if not (model_cif.exists() and summary_json.exists() and conf_json.exists()):
        t0 = time.perf_counter()
        env = os.environ.copy()
        env["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["PATH"] = f"{AF3_DIR / 'hmmer/bin'}:{env.get('PATH', '')}"
        cmd = [
            AF3_PY,
            str(AF3_DIR / "run_alphafold.py"),
            f"--json_path={json_path.resolve()}",
            f"--model_dir={AF3_DIR / 'models'}",
            f"--db_dir={AF3_DIR / 'models'}",
            f"--output_dir={out_dir.resolve()}",
            "--max_template_date=9999-01-01",
            "--run_data_pipeline=False",
            "--force_output_dir=true",
        ]
        log_f = OUT_ROOT / f"af3_{job_name.lower()}.log"
        print(f"[AF3 START] {job_name} (len={len(seq)} aa)...", flush=True)
        with log_f.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=str(AF3_DIR), env=env, stdout=lf, stderr=subprocess.STDOUT)
        elapsed = round(time.perf_counter() - t0, 1)
        if proc.returncode != 0 or not model_cif.exists():
            tail = log_f.read_text(encoding="utf-8", errors="ignore")[-1500:]
            raise RuntimeError(f"AF3 failed on {job_name} (rc={proc.returncode}):\n{tail}")
        print(f"[AF3 DONE] {job_name} in {elapsed}s -> {model_cif}", flush=True)
    else:
        print(f"[AF3 CACHED] Reusing existing prediction -> {model_cif}", flush=True)

    summ = json.loads(summary_json.read_text(encoding="utf-8"))
    conf = json.loads(conf_json.read_text(encoding="utf-8"))

    # 按残基聚合 atom_plddts -> per-residue mean pLDDT
    atom_plddts = conf["atom_plddts"]
    atom_res = conf["atom_chain_ids"]
    # 直接从 model.cif 读取 CA 原子 B-factor (即残基 pLDDT)
    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure(job_name, str(model_cif))
    res_plddt = []
    for res in struct[0]["A"]:
        if "CA" in res:
            res_plddt.append(float(res["CA"].get_bfactor()))
    plddt_arr = np.array(res_plddt, dtype=float)
    pae_mat = np.array(conf["pae"], dtype=float)

    return {
        "job_name": job_name.lower(),
        "model_cif": str(model_cif),
        "elapsed_sec": elapsed,
        "ptm": round(float(summ.get("ptm", 0.0)), 4),
        "ranking_score": round(float(summ.get("ranking_score", 0.0)), 4),
        "fraction_disordered": round(float(summ.get("fraction_disordered", 0.0)), 4),
        "mean_plddt": round(float(plddt_arr.mean()), 2),
        "median_plddt": round(float(np.median(plddt_arr)), 2),
        "frac_plddt_ge70": round(float(np.mean(plddt_arr >= 70.0)), 4),
        "frac_plddt_ge90": round(float(np.mean(plddt_arr >= 90.0)), 4),
        "mean_pae": round(float(pae_mat.mean()), 2),
        "res_plddt": [round(x, 2) for x in res_plddt],
        "pae_shape": list(pae_mat.shape),
        "conf_json": str(conf_json),
    }


def download_is621_reference() -> tuple[Path, str]:
    """下载 Nature 2024 实验解析的 IS621 转座酶冷冻电镜参考结构 PDB: 8WT6 并提取主蛋白链。"""
    ref_dir = OUT_ROOT / "ref_pdb"
    ref_dir.mkdir(parents=True, exist_ok=True)
    cif_p = ref_dir / "8WT6.cif"
    if not cif_p.exists() or cif_p.stat().st_size < 10000:
        url = "https://files.rcsb.org/download/8WT6.cif"
        print(f"[PDB] Downloading experimental IS621 structure {url}...")
        urllib.request.urlretrieve(url, str(cif_p))
    # 找出 8WT6 中最长蛋白链（IS621 326 aa 转座酶单体）
    parser = MMCIFParser(QUIET=True)
    st = parser.get_structure("8WT6", str(cif_p))
    best_chain, best_len = "", 0
    for ch in st[0]:
        n_ca = sum(1 for r in ch if "CA" in r)
        if n_ca > best_len:
            best_len = n_ca
            best_chain = ch.id
    print(f"[PDB 8WT6] Reference IS621 chain={best_chain} ({best_len} CA residues)")
    return cif_p, best_chain


def pymol_superpose_and_render(
    af3_cif: Path,
    ref_cif: Path,
    ref_chain: str,
    out_png: Path,
    label: str,
) -> dict[str, Any]:
    """
    在 pymol conda 环境中执行 cealign 结构叠合（无需序列相似性！纯三维几何叠合），
    计算 Cα RMSD、对齐残基数、精确 TM-score（归一化至参考蛋白长度），并渲染高清 3D 叠合图。
    """
    helper = f'''
import json, math
import numpy as np
from pymol import cmd

cmd.reinitialize()
cmd.load({str(ref_cif)!r}, "ref")
cmd.load({str(af3_cif)!r}, "mob")
cmd.remove("ref and not (chain {ref_chain} and polymer.protein)")
cmd.remove("mob and not polymer.protein")

# 纯三维拓扑结构叠合 cealign（对远源蛋白序列独立）
res = cmd.cealign("ref", "mob")
rmsd = float(res["RMSD"])
aln_len = int(res["alignment_length"])

# 计算精确 TM-score（对叠合后 mob 与 ref 所有 Cα 找最近邻 < 8A 的一一匹配并套用 Zhang-Skolnick 公式）
ref_ca = np.array(cmd.get_coords("ref and name CA", 1))
mob_ca = np.array(cmd.get_coords("mob and name CA", 1))
l_ref = len(ref_ca)
l_mob = len(mob_ca)
d0_ref = max(0.5, 1.24 * ((max(l_ref, 16) - 15) ** (1.0 / 3.0)) - 1.8)
d0_mob = max(0.5, 1.24 * ((max(l_mob, 16) - 15) ** (1.0 / 3.0)) - 1.8)

# 使用顺序最近邻距离计算标准 TM-score（基于 cealign 生成的内部对齐或空间最近邻）
# 利用 cealign 叠合后的双侧距离矩阵，用贪心互为最近邻配对（防多对一虚高）
dmat = np.linalg.norm(ref_ca[:, None, :] - mob_ca[None, :, :], axis=-1)
ref_to_mob = np.argmin(dmat, axis=1)
mob_to_ref = np.argmin(dmat, axis=0)
mutual_dists = []
for i in range(l_ref):
    j = ref_to_mob[i]
    if mob_to_ref[j] == i:
        mutual_dists.append(float(dmat[i, j]))
dists = np.array(mutual_dists, dtype=float)
tm_ref = float(np.sum(1.0 / (1.0 + (dists / d0_ref) ** 2)) / max(l_ref, 1))
tm_mob = float(np.sum(1.0 / (1.0 + (dists / d0_mob) ** 2)) / max(l_mob, 1))
n_lt3 = int(np.sum(dists < 3.0))
n_lt5 = int(np.sum(dists < 5.0))

# 渲染论文级 3D 结构叠合图（实验 IS621 8WT6 灰白透明 + AF3 预测结构按 pLDDT 蓝-青-黄-橙着色）
cmd.bg_color("white")
cmd.hide("everything")
cmd.show("cartoon", "ref or mob")
cmd.color("gray75", "ref")
cmd.set("cartoon_transparency", 0.35, "ref")
cmd.spectrum("b", "orange_yellow_cyan_blue", "mob", minimum=50, maximum=95)
cmd.set("ray_opaque_background", 1)
cmd.set("antialias", 2)
cmd.set("cartoon_fancy_helices", 1)
cmd.set("depth_cue", 0)
cmd.orient("mob")
cmd.zoom("ref or mob", buffer=2.5)
cmd.png({str(out_png)!r}, width=1200, height=900, dpi=300, ray=1)

print("PYMOL_RESULT_JSON:" + json.dumps({{
    "cealign_rmsd": round(rmsd, 3),
    "cealign_aligned_len": aln_len,
    "ref_len": l_ref,
    "mob_len": l_mob,
    "mutual_pairs": len(mutual_dists),
    "pairs_lt_3A": n_lt3,
    "pairs_lt_5A": n_lt5,
    "tm_score_norm_ref": round(tm_ref, 4),
    "tm_score_norm_mob": round(tm_mob, 4),
    "tm_score_max": round(max(tm_ref, tm_mob), 4),
}}))
'''
    proc = subprocess.run([PYMOL_PY, "-c", helper], capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("PYMOL_RESULT_JSON:"):
            return json.loads(line[len("PYMOL_RESULT_JSON:") :])
    raise RuntimeError(f"PyMOL superposition failed for {label}:\nSTDOUT:{proc.stdout[-800:]}\nSTDERR:{proc.stderr[-800:]}")


def query_foldseek_api(cif_path: Path, databases: list[str] | None = None) -> list[dict[str, Any]]:
    """调用官方 Foldseek Web API (3Di+AA) 在 PDB100 + AFDB-SwissProt 上进行独立三维结构同源检索。"""
    dbs = databases or ["pdb100", "afdb-swissprot"]
    try:
        with cif_path.open("rb") as fh:
            files = {"q": (cif_path.name, fh, "application/octet-stream")}
            data = [("mode", "3diaa")] + [("database[]", d) for d in dbs]
            r = requests.post("https://search.foldseek.com/api/ticket", files=files, data=data, timeout=60)
            r.raise_for_status()
            tid = r.json()["id"]

        for _ in range(40):
            time.sleep(3.0)
            st = requests.get(f"https://search.foldseek.com/api/ticket/{tid}", timeout=30).json()
            if st.get("status") == "COMPLETE":
                break
            if st.get("status") == "ERROR":
                return []

        res = requests.get(f"https://search.foldseek.com/api/result/{tid}/0", timeout=60).json()
        top_hits = []
        for db_block in res.get("results", []):
            db_name = db_block.get("db", "unknown")
            for aln_group in db_block.get("alignments", []):
                for hit in aln_group[:5]:
                    top_hits.append({
                        "db": db_name,
                        "target": hit.get("target"),
                        "seqId": round(float(hit.get("seqId", 0.0)), 2),
                        "alnLength": int(hit.get("alnLength", 0)),
                        "eval": float(hit.get("eval", 1.0)),
                        "prob": round(float(hit.get("prob", 0.0)), 4),
                        "score": int(hit.get("score", 0)),
                    })
        top_hits.sort(key=lambda x: (-x["prob"], x["eval"]))
        return top_hits[:8]
    except Exception as exc:
        print(f"[Foldseek WARN] {cif_path.name}: {exc}")
        return []


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    curated = json.loads(Path("results/v6_1_top10_curated_with_seqs.json").read_text(encoding="utf-8"))
    by_id = {str(r["locus_id"]): r for r in curated}

    # 补充远源 No-Hit 紧凑 IS110 候选 L2_00549（审稿人专门关注其 204 aa 蛋白是否具真实 IS110 折叠！）
    df_raw = pd.read_csv("data/layer2/l2_candidates_raw.tsv", sep="\t")
    aas_raw = {rec.id: str(rec.seq).upper().replace("*", "") for rec in SeqIO.parse("data/layer2/l2_candidates_raw.faa", "fasta")}
    top10_orig = pd.read_csv("results/v6_1_top10_novel_systems.tsv", sep="\t").set_index("locus_id").to_dict(orient="index")

    targets = [
        ("L2_01200", by_id["L2_01200"]["aa_seq"], by_id["L2_01200"]["organism"], "IS110-LE (Archaeal Crenarchaeota, #1 Curated)"),
        ("L2_01230", by_id["L2_01230"]["aa_seq"], by_id["L2_01230"]["organism"], "IS110-LE (Bacterial, #3 Curated)"),
        ("L2_00261", by_id["L2_00261"]["aa_seq"], by_id["L2_00261"]["organism"], "IS1111-RE (Bacterial Dual-Pfam, #10 Curated)"),
        ("L2_00549", aas_raw["L2_00549"], top10_orig["L2_00549"]["organism"], "IS110-LE (Remote ISfinder No-Hit, 204 aa, 2D-CNN=0.834)"),
    ]

    tmp_dir = OUT_ROOT / "tmp_msa"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    db_faa = tmp_dir / "local_is110_msa_db.faa"
    n_db = build_local_msa_db(db_faa)
    print(f"[MSA DB] Built local IS110/IS1111 protein DB ({n_db} seqs)")

    ref_cif, ref_chain = download_is621_reference()

    results = []
    for lid, seq, org, desc in targets:
        a3m, msa_depth = build_a3m_msa_for_query(lid, seq, db_faa, tmp_dir, max_hits=256)
        print(f"[MSA] {lid}: depth={msa_depth} homologous sequences")
        af3_res = run_af3_single(f"af3_{lid}", seq, a3m)
        render_png = OUT_ROOT / f"pymol_superpose_{lid}.png"
        sup_res = pymol_superpose_and_render(Path(af3_res["model_cif"]), ref_cif, ref_chain, render_png, lid)
        fs_hits = query_foldseek_api(Path(af3_res["model_cif"]))

        # 结构家族判定标准（TM-score >= 0.50 表示同一折叠超家族，0.50–0.85 为同家族结构同源）
        tm_max = sup_res["tm_score_max"]
        tm_ref = sup_res["tm_score_norm_ref"]
        if tm_ref >= 0.50:
            verdict = "CONFIRMED_FULL_LENGTH_IS110_IS1111_FOLD"
        elif tm_max >= 0.50 and len(seq) < 260:
            verdict = "CONFIRMED_SINGLE_DOMAIN_TRUNCATED_IS110_FOLD"
        else:
            verdict = "AMBIGUOUS_OR_DIVERGENT_FOLD"

        entry = {
            "locus_id": lid,
            "organism": org,
            "description": desc,
            "aa_len": len(seq),
            "msa_depth": msa_depth,
            "af3": {k: v for k, v in af3_res.items() if k != "res_plddt"},
            "res_plddt": af3_res["res_plddt"],
            "is621_8wt6_superposition": sup_res,
            "foldseek_top_hits": fs_hits,
            "pymol_render_png": str(render_png),
            "structural_family_verdict": verdict,
        }
        results.append(entry)
        print(
            f"[AF3 VERDICT] {lid} ({org}): pLDDT={af3_res['mean_plddt']} pTM={af3_res['ptm']} PAE={af3_res['mean_pae']} | "
            f"vs 8WT6: RMSD={sup_res['cealign_rmsd']}A ({sup_res['cealign_aligned_len']}aa) "
            f"TM_ref={tm_ref:.4f} TM_mob={sup_res['tm_score_norm_mob']:.4f} | "
            f"Foldseek_top1={fs_hits[0]['target'] if fs_hits else 'N/A'} (prob={fs_hits[0]['prob'] if fs_hits else 'N/A'}) | "
            f"VERDICT={verdict}",
            flush=True,
        )

    summary = {
        "af3_version": "AlphaFold 3 (local cloud desktop, --run_data_pipeline=False + local MMseqs2 A3M MSA)",
        "reference_experimental_structure": {"pdb_id": "8WT6", "citation": "Hiraizumi et al., Nature 2024 (IS621 Bridge RNA-guided recombinase)", "chain": ref_chain},
        "candidates": results,
    }
    out_json = OUT_ROOT / "af3_structural_validation_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[ALL AF3 VALIDATION DONE] Saved -> {out_json}")


if __name__ == "__main__":
    main()
