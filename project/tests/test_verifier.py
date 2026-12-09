"""
IS-RNA-Scout v4.0 确定性校验器与边界提取器单元测试（tests/test_verifier.py —— 聚焦 IS110 / IS1111）。
覆盖：
1. 多 contig FASTA 正链 IS110 (LE) 精确切片 + ViennaRNA 有效 Bridge/seekRNA 折叠通过
2. 负链 IS1111 (RE) 反向互补精确切片通过 + 链方向失配拦截 (ERR_SEQ_MISMATCH) + 极性冲突拦截 (ERR_WRONG_FLANK)
3. 非编码 RNA 物理长度门控 (100 <= rna_len <= 450 nt)：拦截过短 (<100 nt) 与异常过长 (如 505 nt > 450 nt) 切片并报 ERR_RNA_LEN_OUT_OF_RANGE
4. ViennaRNA Bridge/seekRNA 茎环/内环结构检查：放行有效多茎嵌套结构，拦截散乱/低配对/无内环折叠并报 ERR_POOR_BRIDGE_FOLD
5. 非法路由拦截（明确拒绝已废弃的 ROUTE_A_IS200_605）、非法 JSON 拦截与 </think> 后平衡花括号提取
6. 在线校验不锁死 DeepSeek 冲突仲裁权（推翻 Step 1 误判将 IS200/605 或假基因判为 NEGATIVE 仍通过物理校验）
7. evaluate_offline 对终判样本、阴性样本与 prior_error (ERR_WRONG_FLANK / ERR_POOR_BRIDGE_FOLD / ERR_RNA_LEN_OUT_OF_RANGE) 修复样本的独立评分
8. dna_boundary_caller：PAF 负链坐标翻转、split-alignment 配对检测、±4 bp Core/TSD 推断与 IS1111 亚末端 IR 扫描
"""
from __future__ import annotations

import json
from pathlib import Path
from Bio.Seq import Seq

from src.tools.dna_boundary_caller import (
    extract_core_flanks,
    parse_large_insertion_from_cigar,
    parse_paf_empty_site_candidates,
    scan_is1111_subterminal_ir,
)
from src.tools.verifier import (
    analyze_bridge_fold,
    evaluate_offline,
    extract_strict_json,
    has_valid_bridge_fold,
    verify_online,
)

VALID_BRIDGE_DB = "((((...((((....))))..((((...((((....))))...))))...))))"


def _write_multi_contig_fasta(tmp_path: Path) -> Path:
    fa = tmp_path / "test_multi.fa"
    ctg1 = ("AAACCCGGGTTTACGTACGTACGTACGTAAAATTTTCCCCGGGG" * 16)[:640]
    ctg2 = ("GGGGAAAATTTTCCGGTTAACCGGTTAACCGGTTAACCCCGGGG" * 16)[:640]
    fa.write_text(f">ctg1\n{ctg1}\n>ctg2\n{ctg2}\n", encoding="utf-8")
    return fa


def test_multi_contig_is110_plus_strand_pass(tmp_path: Path):
    fa = _write_multi_contig_fasta(tmp_path)
    ctg2 = ("GGGGAAAATTTTCCGGTTAACCGGTTAACCGGTTAACCCCGGGG" * 16)[:640]
    rna_seq = ctg2[20:200].replace("T", "U")
    state = {
        "input_fasta": str(fa),
        "step1_protein": {"prelim_route": "IS110"},
        "step2_dna_boundary": {"le_len": 210, "re_len": 35},
        "step3_rna_boundary": {
            "rna_start": 20,
            "rna_end": 200,
            "rna_len": 180,
            "rna_seq": rna_seq,
            "viennarna_dot_bracket": VALID_BRIDGE_DB,
            "mfe_kcal_mol": -14.2,
        },
    }
    output = (
        "<think>LE 非编码区 210 nt 显著长于 RE，折叠稳定，判定为 IS110 Bridge RNA。</think>\n"
        "```json\n"
        + json.dumps({
            "is_valid_is": True,
            "assigned_route": "IS110",
            "contig_id": "ctg2",
            "strand": "+",
            "ncr_side": "LE",
            "rna_start": 20,
            "rna_end": 200,
            "rna_len": 180,
        })
        + "\n```"
    )
    res = verify_online(state, output)
    assert res["passed"] is True
    assert res["error_codes"] == []


def test_is1111_negative_strand_mismatch_and_wrong_flank(tmp_path: Path):
    fa = _write_multi_contig_fasta(tmp_path)
    ctg1 = ("AAACCCGGGTTTACGTACGTACGTACGTAAAATTTTCCCCGGGG" * 16)[:640]
    raw = ctg1[50:290]
    rc_rna = str(Seq(raw).reverse_complement()).replace("T", "U")

    state = {
        "input_fasta": str(fa),
        "step1_protein": {"prelim_route": "IS1111"},
        "step2_dna_boundary": {"le_len": 55, "re_len": 270},
        "step3_rna_boundary": {
            "rna_start": 50,
            "rna_end": 290,
            "rna_len": 240,
            "rna_seq": rc_rna,
            "viennarna_dot_bracket": VALID_BRIDGE_DB,
            "mfe_kcal_mol": -15.0,
        },
    }
    good_out = "```json\n" + json.dumps({
        "is_valid_is": True,
        "assigned_route": "IS1111",
        "contig_id": "ctg1",
        "strand": "-",
        "ncr_side": "RE",
        "rna_start": 50,
        "rna_end": 290,
        "rna_len": 240,
    }) + "\n```"
    assert verify_online(state, good_out)["passed"] is True

    bad_strand = good_out.replace('"strand": "-"', '"strand": "+"')
    res_strand = verify_online(state, bad_strand)
    assert res_strand["passed"] is False
    assert "ERR_SEQ_MISMATCH" in res_strand["error_codes"]

    bad_flank = good_out.replace('"ncr_side": "RE"', '"ncr_side": "LE"')
    res_flank = verify_online(state, bad_flank)
    assert res_flank["passed"] is False
    assert "ERR_WRONG_FLANK" in res_flank["error_codes"]


def test_rna_len_range_gate_100_to_450(tmp_path: Path):
    fa = _write_multi_contig_fasta(tmp_path)
    ctg2 = ("GGGGAAAATTTTCCGGTTAACCGGTTAACCGGTTAACCCCGGGG" * 16)[:640]

    # 1) 拦截异常过长 505 nt (>450)
    state_long = {
        "input_fasta": str(fa),
        "step1_protein": {"prelim_route": "IS110"},
        "step2_dna_boundary": {"le_len": 505, "re_len": 30},
        "step3_rna_boundary": {
            "rna_start": 10,
            "rna_end": 515,
            "rna_len": 505,
            "rna_seq": ctg2[10:515].replace("T", "U"),
            "viennarna_dot_bracket": VALID_BRIDGE_DB,
            "mfe_kcal_mol": -15.0,
        },
    }
    out_long = "```json\n" + json.dumps({
        "is_valid_is": True,
        "assigned_route": "IS110",
        "contig_id": "ctg2",
        "strand": "+",
        "ncr_side": "LE",
        "rna_start": 10,
        "rna_end": 515,
        "rna_len": 505,
    }) + "\n```"
    res_long = verify_online(state_long, out_long)
    assert res_long["passed"] is False
    assert "ERR_RNA_LEN_OUT_OF_RANGE" in res_long["error_codes"]

    # 2) 拦截异常过短 60 nt (<100)
    state_short = {
        "input_fasta": str(fa),
        "step1_protein": {"prelim_route": "IS110"},
        "step2_dna_boundary": {"le_len": 200, "re_len": 30},
        "step3_rna_boundary": {
            "rna_start": 10,
            "rna_end": 70,
            "rna_len": 60,
            "rna_seq": ctg2[10:70].replace("T", "U"),
            "viennarna_dot_bracket": VALID_BRIDGE_DB,
            "mfe_kcal_mol": -15.0,
        },
    }
    out_short = "```json\n" + json.dumps({
        "is_valid_is": True,
        "assigned_route": "IS110",
        "contig_id": "ctg2",
        "strand": "+",
        "ncr_side": "LE",
        "rna_start": 10,
        "rna_end": 70,
        "rna_len": 60,
    }) + "\n```"
    res_short = verify_online(state_short, out_short)
    assert res_short["passed"] is False
    assert "ERR_RNA_LEN_OUT_OF_RANGE" in res_short["error_codes"]


def test_bridge_fold_checker_and_err_poor_bridge_fold(tmp_path: Path):
    assert has_valid_bridge_fold("." * 60, mfe_kcal_mol=0.0) is False
    assert has_valid_bridge_fold("..........((((......))))..........", mfe_kcal_mol=-6.0) is False
    info = analyze_bridge_fold(VALID_BRIDGE_DB, mfe_kcal_mol=-14.0)
    assert info["valid"] is True
    assert info["n_stems"] >= 2
    assert info["has_internal_or_nested_loop"] is True

    fa = _write_multi_contig_fasta(tmp_path)
    ctg2 = ("GGGGAAAATTTTCCGGTTAACCGGTTAACCGGTTAACCCCGGGG" * 16)[:640]
    state = {
        "input_fasta": str(fa),
        "step1_protein": {"prelim_route": "IS110"},
        "step2_dna_boundary": {"le_len": 200, "re_len": 30},
        "step3_rna_boundary": {
            "rna_start": 20,
            "rna_end": 200,
            "rna_len": 180,
            "rna_seq": ctg2[20:200].replace("T", "U"),
            "viennarna_dot_bracket": "." * 180,
            "mfe_kcal_mol": -0.5,
        },
    }
    out = "```json\n" + json.dumps({
        "is_valid_is": True,
        "assigned_route": "IS110",
        "contig_id": "ctg2",
        "strand": "+",
        "ncr_side": "LE",
        "rna_start": 20,
        "rna_end": 200,
        "rna_len": 180,
    }) + "\n```"
    res = verify_online(state, out)
    assert res["passed"] is False
    assert "ERR_POOR_BRIDGE_FOLD" in res["error_codes"]


def test_deprecated_route_a_rejected_and_json_extraction(tmp_path: Path):
    assert extract_strict_json("<think>ok</think> is_valid_is: true") is None
    text = (
        "<think>草稿 {\"is_valid_is\": true, \"assigned_route\": \"IS110\"} 修正</think>\n"
        "最终结论：{\"is_valid_is\": false, \"assigned_route\": \"NEGATIVE\"}"
    )
    obj = extract_strict_json(text)
    assert obj == {"is_valid_is": False, "assigned_route": "NEGATIVE"}

    fa = _write_multi_contig_fasta(tmp_path)
    state = {"input_fasta": str(fa), "step1_protein": {}, "step3_rna_boundary": {}}
    old_route_out = "```json\n" + json.dumps({
        "is_valid_is": True,
        "assigned_route": "ROUTE_A_IS200_605",
        "contig_id": "ctg1",
        "strand": "+",
        "ncr_side": "RE",
        "rna_start": 0,
        "rna_end": 180,
        "rna_len": 180,
    }) + "\n```"
    res = verify_online(state, old_route_out)
    assert res["passed"] is False
    assert "ERR_INVALID_ROUTE" in res["error_codes"]


def test_online_verifier_preserves_arbitration_authority(tmp_path: Path):
    fa = _write_multi_contig_fasta(tmp_path)
    state = {
        "input_fasta": str(fa),
        "step1_protein": {"prelim_route": "IS110", "gray_zone": True},
        "step3_rna_boundary": {},
    }
    override_out = (
        "<think>无 DEDD 基序且 ESM-2 负类概率 0.96，判定为非 IS110 对照。</think>\n"
        "```json\n{\"is_valid_is\": false, \"assigned_route\": \"NEGATIVE\"}\n```"
    )
    res = verify_online(state, override_out)
    assert res["passed"] is True
    assert res["error_codes"] == []


def test_evaluate_offline_final_and_prior_error_branches():
    gt_flank = {
        "is_valid_is": True,
        "assigned_route": "IS1111",
        "prior_error": "ERR_WRONG_FLANK",
        "expected_fix_ncr_side": "RE",
    }
    out_flank = "```json\n" + json.dumps({
        "is_valid_is": True,
        "assigned_route": "IS1111",
        "repair_action": {"ncr_side": "RE"},
    }) + "\n```"
    r1 = evaluate_offline(gt_flank, out_flank)
    assert r1["details"]["repair_match"] is True
    assert r1["reward"] == 3.5

    gt_fold = {
        "is_valid_is": True,
        "assigned_route": "IS110",
        "prior_error": "ERR_POOR_BRIDGE_FOLD",
    }
    out_fold = "```json\n" + json.dumps({
        "is_valid_is": True,
        "assigned_route": "IS110",
        "repair_action": {"search_window": 320},
    }) + "\n```"
    r2 = evaluate_offline(gt_fold, out_fold)
    assert r2["details"]["repair_match"] is True
    assert r2["reward"] == 3.5

    gt_len = {
        "is_valid_is": True,
        "assigned_route": "IS110",
        "prior_error": "ERR_RNA_LEN_OUT_OF_RANGE",
    }
    out_len = "```json\n" + json.dumps({
        "is_valid_is": True,
        "assigned_route": "IS110",
        "repair_action": {"search_window": 260},
    }) + "\n```"
    r_len = evaluate_offline(gt_len, out_len)
    assert r_len["details"]["repair_match"] is True
    assert r_len["reward"] == 3.5

    gt_final = {
        "is_valid_is": True,
        "assigned_route": "IS1111",
        "ncr_side": "RE",
        "rna_start": 4000,
        "rna_end": 4271,
        "rna_len": 271,
    }
    out_final = "```json\n" + json.dumps({
        "is_valid_is": True,
        "assigned_route": "IS1111",
        "contig_id": "ctg1",
        "strand": "-",
        "ncr_side": "RE",
        "rna_start": 4000,
        "rna_end": 4271,
        "rna_len": 271,
    }) + "\n```"
    r3 = evaluate_offline(gt_final, out_final)
    assert r3["details"]["route_match"] is True
    assert r3["details"]["ncr_match"] is True
    assert r3["details"]["len_match"] is True
    assert r3["reward"] == 4.5


def test_paf_reverse_cigar_split_alignment_and_is1111_subterminal_ir():
    span = parse_large_insertion_from_cigar("500M1500I800M", q_start=100, q_end=2900, strand="-", min_insert_bp=500)
    assert span == (900, 2400)

    paf_lines = [
        "q1\t3000\t2400\t2900\t-\tt1\t5000\t1000\t1500\t490\t500\t60",
        "q1\t3000\t100\t900\t-\tt1\t5000\t1502\t2300\t790\t800\t60",
    ]
    cands = parse_paf_empty_site_candidates(paf_lines, min_insert_bp=500, max_insert_bp=4000)
    assert len(cands) == 1
    assert cands[0]["source"] == "split_alignment"
    assert (cands[0]["insert_start"], cands[0]["insert_end"]) == (900, 2400)
    assert parse_paf_empty_site_candidates(paf_lines, exclude_contigs={"t1"}) == []

    seq = "AAAA" + "CT" + "G" * 20 + "CT" + "TTTT"
    flanks = extract_core_flanks(seq, 6, 26, pad=4)
    assert len(flanks["core_flank_left_pm4"]) == 8
    assert flanks["inferred_tsd_motif"] is not None

    ir_left = "ATGGACTCCCGGA"
    ir_right_exact = str(Seq(ir_left).reverse_complement())
    ir_right_1mm = ir_right_exact[:6] + ("T" if ir_right_exact[6] != "T" else "C") + ir_right_exact[7:]
    bg_unit = "ACGTCTGAACGTTGCA"
    def bg(n: int) -> str:
        return (bg_unit * (n // len(bg_unit) + 2))[:n]

    synth = bg(120) + ir_left + bg(80) + ("ATG" + bg(997)) + bg(250) + ir_right_1mm + bg(120)
    orf_s = 120 + len(ir_left) + 80
    orf_e = orf_s + 1000
    ir_hit = scan_is1111_subterminal_ir(synth, orf_start=orf_s, orf_end=orf_e, strand="+")
    assert ir_hit["found"] is True
    assert ir_hit["ir_len"] >= 12
    assert ir_hit["mismatches"] <= 2
    assert ir_hit["re_len"] > ir_hit["le_len"]
