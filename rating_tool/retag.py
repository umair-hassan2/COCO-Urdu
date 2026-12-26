"""Tags-only page: one rater adds error tags to captions they already scored. Scores are shown, never written.

Tags go to their own table (`retags`) in the ratings DB; scripts/07_analyze_ratings.py uses them in place of the
tags given during rating. "No error" is an explicit choice, so an untagged caption means reviewed, not skipped.

  RETAG_RATER="rater1" RETAG_N=196 streamlit run rating_tool/retag.py --server.port 8502
"""
import json
import os
import sqlite3
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DB = Path(os.environ.get("RATINGS_DB", ROOT / "results" / "ratings.sqlite"))
RATER, N = os.environ["RETAG_RATER"], int(os.environ["RETAG_N"])  # the rater's first N captions, in rating order
# same keys as rating_tool/app.py, which cannot be imported without running it
ERRORS = {"mistranslation": "غلط ترجمہ (mistranslation)", "omission": "کچھ چھوٹ گیا (omission)", "addition": "کچھ اضافی/من گھڑت (addition)",
          "agreement": "جنس/عدد کی غلطی (gender/number)", "spelling": "املا / غیر لفظ (spelling, non-word)",
          "word_order": "غیر فطری ترتیب (word order)", "untranslated": "انگریزی باقی (untranslated)"}


@st.cache_data
def load_items():
    return {i["item_id"]: i for i in map(json.loads, (ROOT / "data" / "study" / "items.jsonl").open(encoding="utf-8"))}


st.set_page_config(page_title="COCO-Urdu error tags", layout="wide")
st.markdown("<style>.ur{font-size:1.8rem;direction:rtl;text-align:right;font-family:'Noto Nastaliq Urdu','Jameel Noori Nastaleeq',serif;line-height:2.2}</style>", unsafe_allow_html=True)
con = sqlite3.connect(DB, timeout=30)
con.execute("CREATE TABLE IF NOT EXISTS retags (item_id TEXT, rater TEXT, system TEXT, errors TEXT, ts REAL, PRIMARY KEY (item_id, rater, system))")
rows = con.execute("SELECT item_id, system, adequacy, fluency, errors FROM ratings WHERE rater=? ORDER BY ts LIMIT ?", (RATER, N)).fetchall()
done = {(r[0], r[1]) for r in con.execute("SELECT item_id, system FROM retags WHERE rater=?", (RATER,))}
todo = [r for r in rows if (r[0], r[1]) not in done]
n_done = len(rows) - len(todo)
st.progress(n_done / max(1, len(rows)), f"{RATER}: {n_done} / {len(rows)} captions")
if not todo:
    st.success("All done. شکریہ!"); st.stop()

item_id, system, adequacy, fluency, old = todo[0]
item, key = load_items()[item_id], f"{item_id}{system}"
left, right = st.columns([1, 1.3])
with left:
    st.image(item["image_url"], width="stretch")
    st.markdown(f"**English:** {item['caption_en']}")
with right:
    st.markdown(f"<div class='ur'>{item['versions'][system]}</div>", unsafe_allow_html=True)
    st.caption(f"Your scores (locked): Adequacy {adequacy} · Fluency {fluency}")
    with st.form(key=f"form{key}"):
        st.markdown("**Tick every error you see, or “No error”.**")
        picked = [e for e, label in ERRORS.items() if st.checkbox(label, value=e in old.split(","), key=f"{e}{key}")]
        none = st.checkbox("کوئی غلطی نہیں (No error)", key=f"none{key}")
        if st.form_submit_button("Save and next ➜", type="primary", width="stretch"):
            if bool(picked) == none:
                st.error("Tick at least one error, or only “No error”."); st.stop()
            con.execute("INSERT OR REPLACE INTO retags VALUES (?,?,?,?,?)", (item_id, RATER, system, ",".join(picked), time.time()))
            con.commit(); st.rerun()
