"""Fix the recurring wrong words (cocourdu/wrong_words.py) -> gemma27b_repaired.parquet, the text we release.

Run after 15_apply_repairs.py and after dropping the uids in repairs/excluded_*.tsv. The text before this step is kept in gemma27b_repaired_before_word_fix.parquet and is
always the input, so rerunning is safe; delete that file if 15 is ever rerun. Every change is written, before and
after, to data/translations/word_fixes.parquet, and the table of words to results/wrong_words_fixed.md. The same
captions are updated in data/study/items.jsonl (old text kept in items_before_word_fix.jsonl). Then re-measure:
  python scripts/11_comet_full.py --systems gemma27b --rescore data/translations/word_fixes.parquet
  python scripts/06_score_qe.py --metrics siglip2     (after moving the old data/study/qe_scores.parquet away)

  python scripts/19_fix_wrong_words.py --dry-run
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cocourdu import DATA, ROOT
from cocourdu.wrong_words import BY_HAND, CAUSES, RULES, compiled, matching

D = DATA / "translations"
OUT, BEFORE, LOG = D / "gemma27b_repaired.parquet", D / "gemma27b_repaired_before_word_fix.parquet", D / "word_fixes.parquet"


def update_study(fixed: dict):
    """Put the fixed text in the study items; ratings given to the old text must then be collected again."""
    items, before = DATA / "study" / "items.jsonl", DATA / "study" / "items_before_word_fix.jsonl"
    if not items.exists():
        return
    if not before.exists():
        shutil.copy2(items, before)
    rows = [json.loads(line) for line in before.open(encoding="utf-8")]
    hit = [r for r in rows if r["uid"] in fixed]
    for r in hit:
        r["versions"]["gemma27b"] = fixed[r["uid"]]
    items.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(hit)} study items updated, to be rated again: {' '.join(r['item_id'] for r in hit)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    args = ap.parse_args()
    df = pd.read_parquet(BEFORE if BEFORE.exists() else OUT)
    rules, new, log = compiled(), [], []
    for uid, en, ur in zip(df.uid, df.caption_en, df.ur_gemma27b):
        hit, text = matching(en, ur, rules), ur
        for k in hit:
            text = RULES[k].fix(text, en.lower())
        text = BY_HAND.get(uid, text)
        if text != ur:
            log.append({"uid": uid, "caption_en": en, "before": ur, "after": text, "rules": [f"{RULES[k].en}: {RULES[k].means}" for k in hit]})
        new.append(text)
    log = pd.DataFrame(log)
    n = log.rules.explode().value_counts()
    print(f"{len(log):,} of {len(df):,} captions changed ({len(log) / len(df):.2%}), {log.uid.isin(BY_HAND).sum()} of them by hand")
    if args.dry_run:
        return
    if not BEFORE.exists():
        shutil.copy2(OUT, BEFORE)
    df.assign(ur_gemma27b=new).to_parquet(OUT, index=False)
    log.to_parquet(LOG, index=False)
    update_study(dict(zip(log.uid, log.after)))
    rows = sorted(RULES, key=lambda r: -n.get(f"{r.en}: {r.means}", 0))
    md = ["# Recurring wrong words, fixed", "",
          f"{len(log):,} of {len(df):,} captions ({len(log) / len(df):.2%}) changed by `scripts/19_fix_wrong_words.py`. "
          "A caption can count in two rows. Causes are our reading of the word pairs, not something we measured.", "",
          "| English | Wrong Urdu word(s) | It means | Now | Captions | Likely cause |", "|---|---|---|---|---:|---|"]
    md += [f"| {r.en} | {'، '.join(r.bad.replace(chr(92) + 's?', ' ').split('|')[:4])} | {r.means} | {r.right} | {n.get(f'{r.en}: {r.means}', 0):,} | {r.cause} |" for r in rows]
    tot = pd.Series({c: sum(n.get(f"{r.en}: {r.means}", 0) for r in RULES if r.cause == c) for c in CAUSES}).sort_values(ascending=False)
    md += ["", "| Likely cause | What it means | Captions |", "|---|---|---:|"] + [f"| {c} | {CAUSES[c]} | {v:,} |" for c, v in tot.items()]
    (ROOT / "results" / "wrong_words_fixed.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
