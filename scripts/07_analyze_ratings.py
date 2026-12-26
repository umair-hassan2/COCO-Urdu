"""Human-study analysis -> results/human_study/*.md|csv

1. Quality: adequacy/fluency means with item-level bootstrap CIs and error-type rates, weighted back to the
   corpus because 05 over-samples low-QE captions. Pairwise win rates only when several systems were rated.
2. Agreement on the core: Krippendorff's alpha (interval), ICC(2,1).
3. QE meta-evaluation: correlation of each metric with mean adequacy.

The study validates the metrics; it does not fit a composite out of them (see NOTES.md, 2026-11-15),
so each metric is reported on its own and no weights are learned.
Input: ratings DB from the rating tool (sqlite) and data/study/qe_scores.parquet (optional).
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cocourdu import DATA, RESULTS
from cocourdu.stats import icc_2_1, item_level_bootstrap, krippendorff_alpha_interval, metric_correlations, pairwise_win_rates

ERRORS = ["mistranslation", "omission", "addition", "agreement", "spelling", "word_order", "untranslated"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(RESULTS / "ratings.sqlite"))
    ap.add_argument("--min-raters", type=int, default=2)
    args = ap.parse_args()
    out = RESULTS / "human_study"; out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(args.db)
    r = pd.read_sql("SELECT * FROM ratings", con)
    if con.execute("SELECT 1 FROM sqlite_master WHERE name='retags'").fetchone():  # rating_tool/retag.py
        new = pd.read_sql("SELECT item_id, rater, system, errors AS retag FROM retags", con)
        r = r.merge(new, on=["item_id", "rater", "system"], how="left")
        print(f"error tags replaced by the later tagging pass on {int(r.retag.notna().sum())} ratings")
        r["errors"] = r.retag.where(r.retag.notna(), r.errors)
        r = r.drop(columns="retag")
    # only this study's raters and items count: test sessions and older study builds share the DB
    study = pd.DataFrame([json.loads(l) for l in (DATA / "study" / "items.jsonl").open(encoding="utf-8")]).set_index("item_id")
    raters = json.loads((DATA / "study" / "assignment.json").read_text())["raters"]
    known = r.rater.isin(raters) & r.item_id.isin(study.index)
    if (~known).any():
        print(f"ignoring {int((~known).sum())} ratings from raters or items outside the current study")
    r = r[known].copy()
    if r.empty:
        sys.exit(f"no ratings for the current study in {args.db}")
    r["errors"] = r.errors.fillna("").apply(lambda s: [e for e in s.split(",") if e])
    for e in ERRORS:
        r[f"err_{e}"] = r.errors.apply(lambda l: e in l)
    md = [f"# Human study results", "", f"{len(r):,} ratings · {r.item_id.nunique()} items · {r.rater.nunique()} raters · systems: {sorted(r.system.unique())}", ""]

    # 1. systems
    for v in ["adequacy", "fluency"]:
        t = item_level_bootstrap(r, v, "system", weights=study.weight); t.to_csv(out / f"system_{v}.csv")
        md += [f"## {v.title()} by system (corpus-weighted, item-level bootstrap 95% CI)", "", t.round(2).to_markdown(), ""]
    if r.system.nunique() > 1:
        w = pairwise_win_rates(r, "adequacy", "system"); w.to_csv(out / "pairwise_adequacy.csv", index=False)
        md += ["## Pairwise adequacy win rate (row beats column)", "", w.round(3).to_markdown(index=False), ""]
    err = pd.DataFrame({e: item_level_bootstrap(r, f"err_{e}", "system", weights=study.weight, n_boot=1)["mean"] for e in ERRORS})
    err.index.name = "system"; err.to_csv(out / "error_rates.csv")
    md += ["## Error-type rate by system (corpus-weighted share of ratings with the tag)", "", (err * 100).round(1).to_markdown(), ""]

    # 2. agreement on items with >= 3 raters
    core = r.groupby(["item_id", "system"]).rater.nunique()
    core_keys = core[core >= 3].index
    rc = r.set_index(["item_id", "system"]).loc[core_keys].reset_index()
    md += ["## Rater agreement (items with ≥ 3 raters)", ""]
    if not len(core_keys):
        md.append("_No item has 3 raters yet._")
    for v in ["adequacy", "fluency"] if len(core_keys) else []:
        mat = rc.pivot_table(index="rater", columns=["item_id", "system"], values=v)
        md += [f"- {v}: Krippendorff α (interval) = **{krippendorff_alpha_interval(mat.to_numpy()):.3f}**, ICC(2,1) = {icc_2_1(mat.to_numpy()):.3f} on {mat.shape[1]} (item, system) pairs"]
    md.append("")

    # 3. QE meta-eval
    human = r.groupby(["item_id", "system"]).agg(adequacy=("adequacy", "mean"), fluency=("fluency", "mean"), n=("rater", "nunique")).reset_index()
    human = human[human.n >= args.min_raters]
    human.assign(qe_score=human.item_id.map(study.qe_score)).to_csv(out / "item_scores.csv", index=False)  # 12_figures F4
    qe_path = DATA / "study" / "qe_scores.parquet"
    if len(human) < 10:
        md += [f"_Only {len(human)} items have ≥{args.min_raters} raters — too few for the QE meta-evaluation._", ""]
    elif qe_path.exists():
        qe = pd.read_parquet(qe_path)
        m = human.merge(qe, on=["item_id", "system"])
        metric_cols = [c for c in qe.columns if c not in {"item_id", "uid", "image_id", "image_url", "system", "caption_en", "ur"}]
        corr = metric_correlations(m[metric_cols], m.adequacy); corr.to_csv(out / "metric_correlations.csv", index=False)
        md += [f"## QE metrics vs mean human adequacy (n={len(m)} item-system pairs, ≥{args.min_raters} raters)",
               "", corr.round(3).to_markdown(index=False), ""]
    else:
        md += ["_No qe_scores.parquet yet — run scripts/06_score_qe.py for the QE meta-evaluation._", ""]
    (out / "README.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
