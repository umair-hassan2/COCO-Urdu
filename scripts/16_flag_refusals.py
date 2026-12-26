"""Flag refusals and translator's notes in a system's output -> repairs/refusals_<system>.tsv for review.

An instruction-tuned translator sometimes answers instead of translating (docs/FINDINGS.md
Finding 2). The output is fluent Urdu of normal length, so only its content gives it away.
`cocourdu.refusals` matches first-person and policy phrases; a human then confirms each row,
because a few captions say these things legitimately ("No one can turn down a pizza pie").

  python scripts/16_flag_refusals.py --system qwen3_32b
  python scripts/16_flag_refusals.py --system gemma27b --seed-from repairs/excluded_refusals.tsv --preserve

Columns
  uid, caption_en, model_output   the evidence, verbatim
  reasons                         which patterns fired (cocourdu.refusals)
  language                        ur | en | mixed -- English refusals also break the target-language guarantee
  status                          proposed | excluded | keep   -- SET THIS. `excluded` rows are dropped by
                                  scripts/15_apply_repairs.py; `keep` marks a legitimate caption
  human_translation               optional: a hand translation kept as the record (not released)

--preserve keeps status/human_translation already in the file; --seed-from imports a previous
review (e.g. the 2026-11-14 hand pass) as `excluded` rows. Also writes results/refusals_<system>.md.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cocourdu import RESULTS, ROOT
from cocourdu.data import load_translations
from cocourdu.refusals import refusal_reasons
from cocourdu.systems import get as get_system
from cocourdu.urdu_text import ARABIC_BLOCK, LATIN

FIELDS = ["uid", "caption_en", "model_output", "reasons", "language", "status", "human_translation"]


def language(text):
    ar, la = bool(ARABIC_BLOCK.search(text)), bool(LATIN.search(text))
    return "mixed" if ar and la else "ur" if ar else "en" if la else "other"


def read_tsv(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--translations", default=None, help="parquet to scan; default: the system's RAW output")
    ap.add_argument("--seed-from", default=None, help="TSV with uid[, human_translation] to import as status=excluded")
    ap.add_argument("--preserve", action="store_true", help="keep status/human_translation of rows already in the output TSV")
    ap.add_argument("--show", type=int, default=25)
    args = ap.parse_args()

    system = get_system(args.system)
    t = pd.read_parquet(args.translations) if args.translations else load_translations(system.name, raw=True)
    col = system.column if system.column in t.columns else [c for c in t.columns if c.startswith("ur_")][0]
    t[col] = t[col].fillna("")
    t["reasons"] = t[col].map(refusal_reasons)
    hit = t[t.reasons.map(bool)].copy()
    hit["language"] = hit[col].map(language)

    out_tsv = ROOT / "repairs" / f"refusals_{system.name}.tsv"
    prior = {}
    if args.preserve and out_tsv.exists():
        prior = {r["uid"]: r for r in read_tsv(out_tsv)}
    seeded = {}
    if args.seed_from:
        for r in read_tsv(args.seed_from):
            seeded[r["uid"]] = r.get("human_translation", "")

    rows = []
    for r in hit.itertuples():
        p = prior.get(r.uid, {})
        status = p.get("status") or ("excluded" if r.uid in seeded else "proposed")
        rows.append({"uid": r.uid, "caption_en": r.caption_en, "model_output": getattr(r, col),
                     "reasons": ",".join(r.reasons), "language": r.language, "status": status,
                     "human_translation": p.get("human_translation") or seeded.get(r.uid, "")})
    # seeded rows the patterns did not fire on still belong in the file: they were refusals by inspection
    found = {r["uid"] for r in rows}
    if seeded:
        src = t.set_index("uid")
        for uid, ht in seeded.items():
            if uid in found or uid not in src.index:
                continue
            rows.append({"uid": uid, "caption_en": src.caption_en[uid], "model_output": src[col][uid],
                         "reasons": "manual", "language": language(src[col][uid]), "status": "excluded",
                         "human_translation": ht})
    rows.sort(key=lambda r: (r["status"] != "proposed", r["reasons"]))
    out_tsv.parent.mkdir(exist_ok=True)
    with out_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, delimiter="\t"); w.writeheader(); w.writerows(rows)

    n = len(t)
    by_status = Counter(r["status"] for r in rows)
    by_reason = Counter(x for r in rows for x in r["reasons"].split(","))
    by_lang = Counter(r["language"] for r in rows)
    md = [f"# Refusals and translator's notes: {system.name} ({system.label})", "",
          f"Scanned {n:,} captions in `{args.translations or 'the raw output'}`.",
          f"**{len(rows):,} flagged ({len(rows) / n:.3%})** -- status: " + ", ".join(f"{k} {v}" for k, v in by_status.most_common()),
          "", "| language of the output | rows |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in by_lang.most_common()]
    md += ["", "| pattern | rows |", "|---|---|"] + [f"| {k} | {v} |" for k, v in by_reason.most_common()]
    md += ["", f"## Examples ({min(args.show, len(rows))})", ""]
    md += [f"- EN: {r['caption_en']}\n  OUT: {r['model_output']}\n  ({r['reasons']}; {r['status']})" for r in rows[:args.show]]
    md += ["", f"Review file: `{out_tsv.relative_to(ROOT)}` -- set `status` to `excluded` or `keep`, then",
           f"`python scripts/15_apply_repairs.py --system {system.name}`."]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"refusals_{system.name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:12 + len(by_lang) + len(by_reason)]))
    print(f"\n-> {out_tsv}")


if __name__ == "__main__":
    main()
