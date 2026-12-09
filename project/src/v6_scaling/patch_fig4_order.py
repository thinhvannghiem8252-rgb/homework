from pathlib import Path

p = Path("scripts/plot_v5_figures.py")
txt = p.read_text(encoding="utf-8")
old = "    all_keys = sorted(set(tiers_l3.keys()) | set(tiers_l3b.keys()))"
new = (
    '    tier_order = ["HIGH_TPN_EDITING_CANDIDATE", "HIGH_DONOR_MATCH_NO_EMPTY_SITE", '
    '"STANDARD_BRIDGE_MATCH", "STANDARD_DONOR_MATCH_NO_EMPTY_SITE", '
    '"HALF_MATCH_EXPANDED_CANDIDATE", "WEAK", "UNKNOWN"]\n'
    "    present = set(tiers_l3.keys()) | set(tiers_l3b.keys())\n"
    "    all_keys = [k for k in tier_order if k in present] + sorted(present - set(tier_order))"
)
if old in txt:
    p.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print("PATCHED fig4 x-axis order")
elif "tier_order" in txt:
    print("ALREADY PATCHED")
else:
    raise RuntimeError("Target line not found")
