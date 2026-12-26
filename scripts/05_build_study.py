"""Sample the human-study items and write what the rating tool needs.

- N items stratified over full-corpus QE deciles (over-sampling low scores). Each item stores a `weight`
  (its decile's corpus size / sample size) so 07 can report means for the corpus, not for this harder sample.
- Each item carries the released Urdu of every --systems entry (the repaired file when there is one).
- A 'core' subset (rated by ALL raters, for agreement) + the rest assigned to exactly 2 raters.
Output: data/study/items.jsonl (one item per line), data/study/assignment.json
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cocourdu import DATA
from cocourdu.data import coco_image_url, load_translations_wide


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--core", type=int, default=100, help="items every rater rates (agreement subset)")
    ap.add_argument("--raters", nargs="+", required=True, help="rater ids, e.g. rater1 rater2 rater3")
    ap.add_argument("--systems", nargs="+", default=["gemma27b"], help="systems to rate (see cocourdu/systems.py)")
    ap.add_argument("--low-share", type=float, default=0.4, help="share of items drawn from the bottom 3 deciles")
    ap.add_argument("--qe-metric", default="comet_kiwi", help="file in data/qe_full/ whose scores define the strata")
    ap.add_argument("--qe-system", default="gemma27b", help="which system's scores define the strata")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if len(args.raters) < 2:
        ap.error("--raters needs at least 2 ids: every item is rated at least twice")

    systems = args.systems
    # only captions that every system translated
    ok = load_translations_wide(systems).dropna(subset=[f"ur_{s}" for s in systems])
    # strata come from the full-corpus QE run, not v1's final_score
    qe_path = DATA / "qe_full" / f"{args.qe_metric}.parquet"
    qe = pd.read_parquet(qe_path)
    qe = qe[qe.system == args.qe_system].drop_duplicates("uid").set_index("uid").score
    if qe.empty:
        sys.exit(f"{qe_path} has no rows for system {args.qe_system!r} (have: {sorted(pd.read_parquet(qe_path).system.unique())})")
    ok["qe"] = ok.uid.map(qe)
    n_missing = int(ok.qe.isna().sum())
    ok = ok.dropna(subset=["qe"])
    print(f"{len(ok):,} candidates scored by {args.qe_metric}[{args.qe_system}] ({n_missing:,} dropped: no score)")
    ok["decile"] = pd.qcut(ok.qe.rank(method="first"), 10, labels=False)
    n_low = int(args.n * args.low_share); n_rest = args.n - n_low
    low = ok[ok.decile < 3].sample(n_low, random_state=args.seed)
    upper = ok[ok.decile >= 3]
    # sample by index: pandas 3 drops the grouping column inside .apply, which silently voided `decile`
    per, extra = divmod(n_rest, upper.decile.nunique())  # the first `extra` deciles take one more
    rest = upper.loc[[i for k, (_, g) in enumerate(upper.groupby("decile"))
                      for i in g.sample(per + (k < extra), random_state=args.seed).index]]
    items = pd.concat([low, rest]).drop_duplicates("uid").sample(frac=1, random_state=args.seed).reset_index(drop=True)
    items["weight"] = items.decile.map(ok.decile.value_counts() / items.decile.value_counts())
    items["weight"] /= items.weight.mean()

    out = DATA / "study"; out.mkdir(parents=True, exist_ok=True)
    with (out / "items.jsonl").open("w", encoding="utf-8") as f:
        for i, r in items.iterrows():
            f.write(json.dumps({
                "item_id": f"it{i:05d}", "uid": r.uid, "image_id": int(r.image_id), "split": r.split,
                "image_url": coco_image_url(r.image_id, r.split), "caption_en": r.caption_en,
                "qe_score": float(r.qe), "decile": int(r.decile), "weight": float(r.weight),
                "versions": {s: str(r[f"ur_{s}"]) for s in systems},
            }, ensure_ascii=False) + "\n")
    ids = [f"it{i:05d}" for i in range(len(items))]
    core, rest_ids = ids[: args.core], ids[args.core:]
    assignment = {r: list(core) for r in args.raters}
    for k, it in enumerate(rest_ids):  # each non-core item -> exactly 2 raters, round-robin
        for j in range(2):
            assignment[args.raters[(k + j) % len(args.raters)]].append(it)
    (out / "assignment.json").write_text(json.dumps(
        {"core": core, "raters": assignment, "systems": systems,
         "stratified_on": {"metric": args.qe_metric, "system": args.qe_system}}, indent=1))
    print(f"{len(items)} items, systems={systems}, core={len(core)}; per-rater items: { {r: len(v) for r, v in assignment.items()} }")
    print(f"ratings needed ≈ {sum(len(v) for v in assignment.values()) * len(systems):,}")


if __name__ == "__main__":
    main()
