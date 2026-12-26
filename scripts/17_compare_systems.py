"""Cross-system comparison of automatic quality and failure-mode rates -> results/system_comparison.md

Two tables the paper needs:

1. Per system, on its own full output: corpus size, cross-script contamination (Finding 1),
   refusals (Finding 2), the sanity flags, and COMET-Kiwi when data/qe_full/comet_kiwi.parquet
   has the system. Raw output is reported, and the repaired/released file beside it when it exists.
2. Paired comparisons on the captions two systems share (default: the quantization ablation
   pairs in cocourdu.systems.ABLATION_PAIRS, e.g. Gemma 3 12B bf16 vs W4A16 on chunk 0): identical
   outputs, contamination in A only / B only / both with an exact McNemar test, and the
   per-trigger-word rates side by side.

  python scripts/17_compare_systems.py                       # every system with a file on disk
  python scripts/17_compare_systems.py --pair gemma27b qwen3_32b   # any two systems, on their shared uids
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cocourdu import DATA, RESULTS
from cocourdu.data import load_translations, translation_path
from cocourdu.refusals import is_refusal
from cocourdu.systems import ABLATION_PAIRS, SYSTEMS
from cocourdu.urdu_text import Lexicon, caption_checks, foreign_script_chars

TRIGGERS = ["frisbee", "owl", "jeans", "skirt", "snowboard", "tomato", "statue", "broccoli", "ski", "giraffe"]


def available(raw):
    out = []
    for s in SYSTEMS.values():
        if s.name == "seamless" or translation_path(s.name, raw=raw).exists():
            out.append(s.name)
    return out


def frame(system, raw):
    """uid, caption_en, ur for one system."""
    t = load_translations(system, raw=raw)
    col = f"ur_{system}"
    return t[["uid", "caption_en", col]].rename(columns={col: "ur"}).assign(ur=lambda d: d.ur.fillna(""))


def profile(df, lexicon, kiwi):
    checks = pd.DataFrame([caption_checks(e, u, lexicon) for e, u in zip(df.caption_en, df.ur)])
    row = {
        "captions": len(df),
        "foreign_script_%": 100 * checks.has_foreign_script.mean(),
        "refusal_%": 100 * df.ur.map(is_refusal).mean(),
        "untranslated_en_%": 100 * checks.has_untranslated_english.mean(),
        "repeated_trigram_%": 100 * checks.repeated_trigram.mean(),
        "len_ratio": checks.len_ratio.mean(),
    }
    if lexicon is not None:
        row["oov_token_%"] = 100 * checks.oov_rate.mean()
    if kiwi is not None:
        k = df.uid.map(kiwi).dropna()
        if len(k):
            row["kiwi_mean"] = k.mean(); row["kiwi_<0.7_%"] = 100 * (k < 0.7).mean(); row["kiwi_n"] = len(k)
    return row


def paired(a, b, name_a, name_b):
    m = frame(name_a, raw=True).merge(frame(name_b, raw=True), on="uid", suffixes=("_a", "_b"))
    m = m.rename(columns={"caption_en_a": "caption_en"}).drop(columns=["caption_en_b"])
    ca, cb = m.ur_a.map(lambda s: bool(foreign_script_chars(s))), m.ur_b.map(lambda s: bool(foreign_script_chars(s)))
    only_a, only_b, both = int((ca & ~cb).sum()), int((~ca & cb).sum()), int((ca & cb).sum())
    p = stats.binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else float("nan")
    md = [f"## Paired: {SYSTEMS[name_a].label} vs {SYSTEMS[name_b].label}", "",
          f"{len(m):,} shared captions (the intersection of both outputs; greedy decoding, same prompt).", "",
          "| | A: " + name_a + " | B: " + name_b + " |", "|---|---|---|",
          f"| contaminated captions | {int(ca.sum()):,} ({ca.mean():.3%}) | {int(cb.sum()):,} ({cb.mean():.3%}) |",
          f"| refusals | {int(m.ur_a.map(is_refusal).sum()):,} | {int(m.ur_b.map(is_refusal).sum()):,} |",
          f"| identical output | {(m.ur_a == m.ur_b).mean():.1%} of captions | |", "",
          f"Contaminated in A only: **{only_a:,}** · B only: **{only_b:,}** · both: {both:,} · "
          f"exact McNemar p = {p:.2g}", "",
          "| EN word | captions | A contaminated | B contaminated |", "|---|---|---|---|"]
    for w in TRIGGERS:
        sel = m.caption_en.str.contains(rf"\b{re.escape(w)}", case=False, regex=True)
        if sel.sum():
            md.append(f"| {w} | {int(sel.sum()):,} | {(ca & sel).sum() / sel.sum():.1%} | {(cb & sel).sum() / sel.sum():.1%} |")
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="+", default=None, help="default: every system with a file on disk")
    ap.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"), default=None,
                    help="paired comparison on shared uids; default: ABLATION_PAIRS that exist")
    ap.add_argument("--lexicon", default=str(DATA / "lexicon" / "urdu_words.txt"))
    args = ap.parse_args()

    lexicon = Lexicon.load(args.lexicon) if Path(args.lexicon).exists() else None
    kiwi_path = DATA / "qe_full" / "comet_kiwi.parquet"
    kiwi_all = pd.read_parquet(kiwi_path) if kiwi_path.exists() else None

    systems = args.systems or available(raw=True)
    rows = []
    for s in systems:
        kiwi = kiwi_all[kiwi_all.system == s].set_index("uid").score if kiwi_all is not None else None
        print(f"profiling {s} (raw)…", flush=True)
        rows.append({"system": s, "file": "raw", **profile(frame(s, raw=True), lexicon, kiwi)})
        if s != "seamless" and translation_path(s) != translation_path(s, raw=True):
            print(f"profiling {s} (released)…", flush=True)
            rows.append({"system": s, "file": "released", **profile(frame(s, raw=False), lexicon, kiwi)})
    table = pd.DataFrame(rows).set_index(["system", "file"])
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "system_comparison.csv")
    md = ["# System comparison", "",
          "Rates are per caption over each system's own output. `raw` is the model output as generated; "
          "`released` has the cross-script repairs applied and reviewed refusals excluded "
          "(`scripts/15_apply_repairs.py`). COMET-Kiwi is from `data/qe_full/comet_kiwi.parquet` where present.", "",
          table.round(3).to_markdown(), ""]

    pairs = args.pair or [p for p in ABLATION_PAIRS if all(translation_path(x, raw=True).exists() for x in p)]
    for a, b in pairs:
        if not all(translation_path(x, raw=True).exists() or x == "seamless" for x in (a, b)):
            md += [f"## Paired: {a} vs {b}", "", "_skipped: one of the files is missing_", ""]; continue
        md += paired(a, b, a, b) + [""]
    out = RESULTS / "system_comparison.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md)); print(f"\n-> {out}")


if __name__ == "__main__":
    main()
