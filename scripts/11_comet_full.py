"""COMET-Kiwi over every caption (Colab L4) -> data/qe_full/comet_kiwi.parquet (uid, system, score).

Scores feed the study stratification in scripts/05_build_study.py. Resumable per system.
  python scripts/11_comet_full.py --systems gemma27b --path data/translations/gemma27b_repaired.parquet
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cocourdu import DATA
from cocourdu.data import load_captions_v1
from cocourdu.qe.comet import CometQE
from cocourdu.log import get_logger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--path", default=None,
                    help="explicit parquet for a single --systems entry; default "
                         "data/translations/<system>.parquet. Use it to score the repaired corpus "
                         "while keeping the system name (and column) as <system>.")
    ap.add_argument("--rescore", default=None,
                    help="parquet with uid, caption_en, after (scripts/19_fix_wrong_words.py): score only these "
                         "captions again and replace their rows")
    args = ap.parse_args()
    log = get_logger()
    out_dir = DATA / "qe_full"; out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "comet_kiwi.parquet"
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["uid", "system", "score"])
    if args.rescore:
        t, s = pd.read_parquet(args.rescore), args.systems[0]
        old = (done.system == s) & done.uid.isin(t.uid)
        new = dict(zip(t.uid, CometQE(batch_size=args.batch_size).score(t.caption_en.tolist(), t.after.tolist())))
        log.info(f"{s}: rescored {len(t):,}: {done.score[old].mean():.3f} -> {sum(new.values()) / len(new):.3f}")
        done.loc[old, "score"] = done.uid[old].map(new)
        done.to_parquet(out, index=False)
        log.info(f"{s}: corpus mean {done.score[done.system == s].mean():.4f}")
        return
    caps = load_captions_v1()[["uid", "caption_en", "ur_seamless"]]
    scorer = CometQE(batch_size=args.batch_size)
    for s in args.systems:
        if s in set(done.system):
            log.info(f"skip {s} (done)"); continue
        if s == "seamless":
            df = caps.rename(columns={"ur_seamless": "ur"})
        else:
            src = Path(args.path) if args.path and len(args.systems) == 1 else DATA / "translations" / f"{s}.parquet"
            t = pd.read_parquet(src)
            df = caps.drop(columns="ur_seamless").merge(t[["uid", f"ur_{s}"]], on="uid").rename(columns={f"ur_{s}": "ur"})
        df = df.dropna(subset=["ur"])
        log.info(f"{s}: scoring {len(df):,} captions (COMET prints its own batch progress bar)")
        scores = scorer.score(df.caption_en.tolist(), df.ur.tolist())
        done = pd.concat([done, pd.DataFrame({"uid": df.uid.values, "system": s, "score": scores})], ignore_index=True)
        done.to_parquet(out, index=False); log.info(f"{s}: {len(df):,} scored, mean {sum(scores)/len(scores):.3f}")


if __name__ == "__main__":
    main()
