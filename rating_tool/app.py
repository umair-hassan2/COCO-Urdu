"""COCO-Urdu rating tool — Streamlit + SQLite, nothing else.

Each rater sees: image, English caption, then the Urdu of each system in the study (shuffled per item+rater, labels A/B/C, system hidden),
with Adequacy 0-100, Fluency 0-100 (typed, not dragged), error tags, optional comment. One submit = one row per version.

Run locally:   streamlit run rating_tool/app.py
Share with friends without hosting: run locally, then `cloudflared tunnel --url http://localhost:8501` and send the URL.
Optional backup to HF Hub: set HF_RATINGS_REPO=<user>/coco-urdu-ratings (private dataset) and HF_TOKEN; the sqlite file
is uploaded after every submission so a crash loses nothing.
Login: data/study/passwords.json maps rater -> password (gitignored); a rater can open only their own ratings.
Saved ratings can be edited after login. Every replaced row is kept in `ratings_history`.
"""
import hashlib
import hmac
import json
import os
import random
import sqlite3
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "data" / "study" / "items.jsonl"
ASSIGN = ROOT / "data" / "study" / "assignment.json"
PASSWORDS = ROOT / "data" / "study" / "passwords.json"
DB = Path(os.environ.get("RATINGS_DB", ROOT / "results" / "ratings.sqlite"))
ERRORS = {"mistranslation": "غلط ترجمہ (mistranslation)", "omission": "کچھ چھوٹ گیا (omission)", "addition": "کچھ اضافی/من گھڑت (addition)",
          "agreement": "جنس/عدد کی غلطی (gender/number)", "spelling": "املا / غیر لفظ (spelling, non-word)",
          "word_order": "غیر فطری ترتیب (word order)", "untranslated": "انگریزی باقی (untranslated)"}


@st.cache_data
def load_items():
    items = {json.loads(l)["item_id"]: json.loads(l) for l in ITEMS.open(encoding="utf-8")}
    assign = json.loads(ASSIGN.read_text())
    return items, assign


def db():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS ratings (
        item_id TEXT, rater TEXT, system TEXT, position INTEGER, adequacy INTEGER, fluency INTEGER,
        errors TEXT, comment TEXT, seconds REAL, ts REAL, PRIMARY KEY (item_id, rater, system))""")
    con.execute("""CREATE TABLE IF NOT EXISTS ratings_history (
        item_id TEXT, rater TEXT, system TEXT, adequacy INTEGER, fluency INTEGER, errors TEXT, comment TEXT, replaced_ts REAL)""")
    return con


def saved_ratings(con, item_id, rater):
    """{system: (adequacy, fluency, errors, comment)}, with tags from rating_tool/retag.py where they exist."""
    out = {s: (a, f, e, c) for s, a, f, e, c in con.execute(
        "SELECT system, adequacy, fluency, errors, comment FROM ratings WHERE item_id=? AND rater=?", (item_id, rater))}
    if con.execute("SELECT 1 FROM sqlite_master WHERE name='retags'").fetchone():
        for s, e in con.execute("SELECT system, errors FROM retags WHERE item_id=? AND rater=?", (item_id, rater)):
            out[s] = (*out[s][:2], e, out[s][3])
    return out


def save_edit(con, item_id, rater, sysname, old, new):
    """Replace one rating and keep the old one. ts and seconds stay, so the original rating order is preserved."""
    if new == old:
        return
    key = (item_id, rater, sysname)
    con.execute("INSERT INTO ratings_history VALUES (?,?,?,?,?,?,?,?)", (*key, *old, time.time()))
    con.execute("UPDATE ratings SET adequacy=?, fluency=?, errors=?, comment=? WHERE item_id=? AND rater=? AND system=?", (*new, *key))
    if con.execute("SELECT 1 FROM sqlite_master WHERE name='retags'").fetchone():
        con.execute("UPDATE retags SET errors=? WHERE item_id=? AND rater=? AND system=?", (new[2], *key))


def done_items(con, rater):
    return {r[0] for r in con.execute("SELECT DISTINCT item_id FROM ratings WHERE rater=?", (rater,))}


def backup():
    repo = os.environ.get("HF_RATINGS_REPO")
    if not repo:
        return
    try:
        from huggingface_hub import HfApi
        HfApi().upload_file(path_or_fileobj=str(DB), path_in_repo="ratings.sqlite", repo_id=repo, repo_type="dataset")
    except Exception as e:  # never block a rater on a backup failure
        st.sidebar.warning(f"backup failed: {e}")


def order_for(item_id, rater, systems):
    seed = int(hashlib.sha1(f"{item_id}|{rater}".encode()).hexdigest(), 16) % (2 ** 32)
    s = list(systems); random.Random(seed).shuffle(s); return s


st.set_page_config(page_title="COCO-Urdu rating", layout="wide")
st.markdown("<style>.ur{font-size:1.6rem;direction:rtl;text-align:right;font-family:'Noto Nastaliq Urdu','Jameel Noori Nastaleeq',serif;line-height:2.2}</style>", unsafe_allow_html=True)
items, assign = load_items()
con = db()

if "rater" not in st.session_state:
    with st.form("login"):
        pw = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary"):
            match = [n for n, p in json.loads(PASSWORDS.read_text(encoding="utf-8")).items()
                     if n in assign["raters"] and hmac.compare_digest(p.encode(), pw.strip().encode())]
            if match:
                st.session_state.rater = match[0]; st.rerun()
            time.sleep(1)  # slows down guessing
            st.error("Wrong password.")
    st.stop()
rater = st.session_state.rater
st.sidebar.markdown(f"**{rater}**")
if st.sidebar.button("Log out"):
    st.session_state.clear(); st.rerun()
my_items = assign["raters"][rater]
done = done_items(con, rater)
todo = [i for i in my_items if i not in done]
st.sidebar.progress(len(done) / max(1, len(my_items)), f"{len(done)} / {len(my_items)} items")
with st.sidebar.expander("Guidelines (read once)"):
    st.markdown((ROOT / "rating_tool" / "guidelines.md").read_text(encoding="utf-8"))
editor = st.sidebar.radio("Mode", ["Rate new captions", "Edit my saved ratings"]) != "Rate new captions"
if editor:
    rated = [i for i in my_items if i in done]
    if not rated:
        st.info("No ratings to edit yet."); st.stop()
    st.session_state.setdefault("pos", 1)
    st.session_state.pos = min(st.session_state.pos, len(rated))

    def move(step):
        st.session_state.pos = min(max(st.session_state.pos + step, 1), len(rated))

    st.markdown(f"**Editing saved ratings: {rater}**")
    b1, b2, b3 = st.columns(3, vertical_alignment="bottom")
    b1.button("⬅ Previous", on_click=move, args=(-1,), width="stretch")
    b2.number_input(f"Go to caption (1–{len(rated)})", 1, len(rated), step=1, key="pos")
    b3.button("Next (no change) ➜", on_click=move, args=(1,), width="stretch")
    if st.session_state.pop("saved", None):
        st.success("Saved.")
    item = items[rated[st.session_state.pos - 1]]
elif not todo:
    st.success("All your items are rated. شکریہ! To change one, choose “Edit my saved ratings” on the left."); st.stop()
else:
    item = items[todo[0]]
old = saved_ratings(con, item["item_id"], rater) if editor else {}

if "t0" not in st.session_state or st.session_state.get("cur") != item["item_id"]:
    st.session_state.t0, st.session_state.cur = time.time(), item["item_id"]
left, right = st.columns([1, 1.3])
with left:
    st.image(item["image_url"], use_container_width=True)
    st.markdown(f"**English:** {item['caption_en']}")
with right:
    order = order_for(item["item_id"], rater, item["versions"])
    # not clear_on_submit: a submit with a missing score is rejected and must keep what was typed
    with st.form(key=item["item_id"]):
        answers = {}
        for k, sysname in enumerate(order):
            label = "ABCDE"[k]
            st.markdown(f"**Version {label}**"); st.markdown(f"<div class='ur'>{item['versions'][sysname]}</div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            # keys are namespaced per item: a fixed key like "aA" would carry the previous item's
            # score and error tags into this one
            kk = f"{item['item_id']}{label}"
            prev = old.get(sysname, (None, None, "", ""))
            # number boxes, not sliders: a 0-100 slider in a narrow column cannot be hit exactly.
            # They start empty: a prefilled 50 is indistinguishable from a real 50 once saved.
            adequacy = c1.number_input(f"Adequacy {label} — meaning preserved?", 0, 100, prev[0], step=1, placeholder="0–100", key=f"a{kk}")
            fluency = c2.number_input(f"Fluency {label} — natural, correct Urdu?", 0, 100, prev[1], step=1, placeholder="0–100", key=f"f{kk}")
            errs = st.multiselect(f"Errors {label}", list(ERRORS), [e for e in prev[2].split(",") if e], format_func=ERRORS.get, key=f"e{kk}")
            answers[sysname] = (k, adequacy, fluency, errs)
            st.divider()
        comment = st.text_input("Comment (optional)", next(iter(old.values()))[3] if old else "", key=f"c{item['item_id']}")
        if st.form_submit_button("Save changes" if editor else "Save and next ➜", type="primary", use_container_width=True):
            if any(a is None or fl is None for _, a, fl, _ in answers.values()):
                st.error("Please enter both Adequacy and Fluency (0–100) before saving."); st.stop()
            if editor:
                for sysname, (k, a, fl, errs) in answers.items():
                    save_edit(con, item["item_id"], rater, sysname, old[sysname], (a, fl, ",".join(errs), comment))
                con.commit(); backup(); st.session_state.saved = True; st.rerun()
            secs = time.time() - st.session_state.t0
            for sysname, (k, a, fl, errs) in answers.items():
                con.execute("INSERT OR REPLACE INTO ratings VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (item["item_id"], rater, sysname, k, a, fl, ",".join(errs), comment, secs, time.time()))
            con.commit(); backup(); st.rerun()
