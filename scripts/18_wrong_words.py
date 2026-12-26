"""Recurring wrong-word translations (docs/FINDINGS.md Finding 4) -> results/wrong_words.md, results/wrong_words.parquet

Each rule: an English word in the source, a wrong Urdu word in the output. The rules came from reading the
top associated Urdu words of ~285 frequent COCO objects, so the total is a lower bound. Changes no data.
  python scripts/18_wrong_words.py
"""
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cocourdu import DATA, RESULTS
from cocourdu.data import load_translations

warnings.filterwarnings("ignore", message="This pattern is interpreted")
B=r'(?<![\u0600-\u06FF])'; Z=r'(?![\u0600-\u06FF])'
w=lambda *a: B+'(?:'+'|'.join(a)+')'+Z
# name: english, english-exclude, wrong urdu, right urdu (if also present, not counted)
RULES={
'giraffe -> cumin (زیرہ)':(r'\bgiraffes?\b',None,w('زیرہ','زیرے','زیروں','زیرا'),w('زراف\\w*','زیراف\\w*','جراف\\w*')),
'giraffe -> zebra (زیبرا)':(r'\bgiraffes?\b',r'\bzebras?\b',w('زیبر\\w*','زبر\\w*'),w('زراف\\w*','زیراف\\w*','جراف\\w*')),
'fire hydrant -> volcano (آتش فشاں)':(r'\bhydrants?\b',None,r'آتش\s?فشاں',None),
'teddy bear -> wolf (بھیڑیا)':(r'\bteddy|\bstuffed bears?|\bbears?\b',r'wol(f|ves)',w('بھیڑیا','بھیڑیے','بھیڑئے','بھیڑیوں','بھیڑئیے'),None),
'teddy -> locust (ٹڈی)':(r'\bteddy',None,w('ٹڈی','ٹڈیاں','ٹڈیوں','ٹڈے'),None),
'racket -> rocket (راکٹ)':(r'\brac(ket|quet)s?\b|tennis',r'rocket',w('راکٹ','راکٹس','راکٹوں'),None),
'scissors -> raw/other (کچّی)':(r'\bscissors?\b',r'\braw\b',w('کچّی','کچی','کچھی','کچّیاں','کچیاں','کچھیاں','کچّے','کچّیوں'),w('قینچی\\w*','قیچی\\w*','مقص')),
'living room -> meeting room (اجلاس)':(r'living ?room|\bcouch|\bsofa',r'meeting|conference',w('اجلاس'),None),
'computer mouse -> rat (چوہا)':(r'(?=.*\bmouse\b)(?=.*(computer|keyboard|laptop|desk|monitor|pad))',r'toy|\bcat\b|rat\b',w('چوہا','چوہے','چوہوں'),None),
'groom -> son-in-law (داماد)':(r'\bgrooms?\b',None,w('داماد'),None),
'apron -> forehead (پیشانی)':(r'\baprons?\b',None,w('پیشانی'),None),
}

def main():
    # measure the text and scores from before scripts/19_fix_wrong_words.py, when they have been kept
    before = DATA / "translations" / "gemma27b_repaired_before_word_fix.parquet"
    t = load_translations("gemma27b")
    if before.exists():
        t["ur_gemma27b"] = t.uid.map(pd.read_parquet(before).drop_duplicates("uid").set_index("uid").ur_gemma27b)
    old_qe = DATA / "qe_full" / "comet_kiwi_before_word_fix.parquet"
    qe = pd.read_parquet(old_qe if old_qe.exists() else DATA / "qe_full" / "comet_kiwi.parquet")
    t["qe"] = t.uid.map(qe[qe.system == "gemma27b"].drop_duplicates("uid").set_index("uid").score)
    t["rules"] = ""
    rows = []
    for name, (en, not_en, bad, good) in RULES.items():
        src = t.caption_en.str.contains(en, case=False)
        if not_en:
            src &= ~t.caption_en.str.contains(not_en, case=False)
        hit = src & t.ur_gemma27b.str.contains(bad)
        if good:
            hit &= ~t.ur_gemma27b.str.contains(good)
        t.loc[hit, "rules"] += name + "; "
        rows.append({"error": name, "captions": int(hit.sum()), "of": int(src.sum()), "rate_%": 100 * hit.sum() / src.sum(),
                     "kiwi_wrong": t.qe[hit].mean(), "kiwi_rest": t.qe[src & ~hit].mean(), "wrong_scoring_>=0.7_%": 100 * (t.qe[hit] >= 0.7).mean()})
    hit = t.rules != ""
    md = pd.DataFrame(rows).sort_values("captions", ascending=False).round(3).to_markdown(index=False)
    md += (f"\n\nAny: {hit.sum():,} of {len(t):,} captions ({100 * hit.mean():.2f}%). COMET-Kiwi {t.qe[hit].mean():.3f} vs "
           f"{t.qe[~hit].mean():.3f} elsewhere; {100 * (t.qe[hit] >= 0.7).mean():.0f}% of affected captions score >= 0.7.\n")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "wrong_words.md").write_text(md, encoding="utf-8")
    t[hit].to_parquet(RESULTS / "wrong_words.parquet", index=False)
    print(md)


if __name__ == "__main__":
    main()
