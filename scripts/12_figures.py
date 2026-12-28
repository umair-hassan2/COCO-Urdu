"""Paper figures -> results/figures/*.pdf|png, all in the style of cocourdu/figstyle.py.

caption_quality   COMET-Kiwi over the whole dataset, beside the human scores of the 300 study captions
dataset_overview  Urdu caption lengths, and the most common COCO object categories (downloads COCO's 253 MB annotations once)
subset_balance    share of images with each COCO category: all of train2017 beside our stratified half (same download)
dataset_examples  six selected photos with their English and Urdu captions, and a photo credits file
pipeline          how the dataset is built and evaluated, with the count at each step
search_before_after  top images for three Urdu queries, SigLIP 2 base before and after training; needs the trained model:
                  python scripts/sync.py pull data/models/siglip2-base-patch16-224-coco-urdu
  python scripts/12_figures.py caption_quality
"""
import argparse
import json
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cocourdu import DATA, RESULTS, ROOT
from cocourdu.data import load_image_meta, load_translations_wide, translation_path
from cocourdu.figstyle import AXIS, BLUE, FONTS, FULL, INK, MUTED, ORANGE, plt, save

BANDS = [(0, 60, "below 60"), (60, 70, "60–69"), (70, 80, "70–79"), (80, 90, "80–89"), (90, 101, "90–100")]
# Chosen by hand among captions with COMET-Kiwi >= 0.845 and photos under CC BY or CC BY-SA. Photographers were looked
# up on Flickr on 2026-12-27; None = the photo is no longer there.
EXAMPLES = [
    ("265003:39ad49a7", "krossbow"), ("64309:bf6455f0", None), ("162384:14eb718b", "jeffreyw"),
    ("224508:21cd92c7", None), ("451090:eade4840", "Tim J Keegan"), ("390879:6e4d17ae", "CoCreatr"),
]
LICENSES = {1: "CC BY-NC-SA 2.0", 2: "CC BY-NC 2.0", 3: "CC BY-NC-ND 2.0", 4: "CC BY 2.0", 5: "CC BY-SA 2.0", 6: "CC BY-ND 2.0",
            7: "no known copyright restrictions"}
# Chosen by hand from 24 test captions: two where training puts the correct image first, one where it does not.
QUERIES, TOP = ["234660:abaab155", "122217:1da1470f", "362716:105f5ee2"], 4


def comet_kiwi_scores() -> pd.Series:
    released = load_translations_wide(["gemma27b"]).dropna(subset=["ur_gemma27b"]).uid
    qe = pd.read_parquet(DATA / "qe_full" / "comet_kiwi.parquet").drop_duplicates("uid")  # 92 source rows repeat a caption
    qe = qe[qe.uid.isin(released)]
    assert len(qe) == len(released), "some released captions have no score"
    return qe.score


def human_scores(db: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Mean over raters per caption, and the weight that maps the study sample back to the dataset."""
    items = pd.DataFrame([json.loads(l) for l in (DATA / "study" / "items.jsonl").open(encoding="utf-8")]).set_index("item_id")
    raters = json.loads((DATA / "study" / "assignment.json").read_text())["raters"]
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        r = pd.read_sql("SELECT item_id, rater, adequacy, fluency FROM ratings", con)
    m = r[r.rater.isin(raters) & r.item_id.isin(items.index)].groupby("item_id")[["adequacy", "fluency"]].mean()
    return m, items.weight.reindex(m.index)


def caption_quality(args):
    qe = comet_kiwi_scores()
    human, w = human_scores(args.db)
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.05), gridspec_kw={"wspace": 0.25, "width_ratios": [1, 1.12]})

    clear = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}  # keeps gridlines out of the text
    n, _, _ = a.hist(qe, bins=np.arange(0.36, 0.901, 0.02), weights=np.full(len(qe), 1e-3), color=BLUE, edgecolor="white", linewidth=0.8)
    a.axvline(qe.mean(), color=INK, lw=1, ls=(0, (3, 2)))
    a.text(qe.mean() - 0.012, n.max() * 1.02, f"mean {qe.mean():.3f}", ha="right", va="center", color=INK, bbox=clear)
    a.text(0.375, n.max() * 0.62, f"{(qe >= 0.7).mean():.1%} of captions\nscore 0.7 or higher", color=MUTED, va="center", linespacing=1.3, bbox=clear)
    a.set(xlim=(0.36, 0.9), ylim=(0, n.max() * 1.1), xlabel="COMET-Kiwi score", ylabel="Captions (thousands)")
    a.set_title(f"(a) Automatic: all {len(qe):,} captions", pad=8)

    x, width = np.arange(len(BANDS)), 0.38
    for k, (v, color) in enumerate((("adequacy", BLUE), ("fluency", ORANGE))):
        share = [100 * w[(human[v] >= lo) & (human[v] < hi)].sum() / w.sum() for lo, hi, _ in BANDS]
        assert abs(sum(share) - 100) < 1e-6
        pos = x + (k - 0.5) * (width + 0.03)
        b.bar(pos, share, width, color=color, label=f"{v.title()} (mean {np.average(human[v], weights=w):.1f})")
        for p, s in zip(pos, share):
            b.text(p, s + 1.2, f"{s:.0f}", ha="center", color=INK, fontsize=7)
        print(v, [round(s, 1) for s in share])
    b.set_xticks(x, [l for *_, l in BANDS]); b.set(ylim=(0, 70), xlabel="Human score (0–100)", ylabel="Share of captions (%)")
    b.set_title(f"(b) Human: {len(human)} sampled captions", pad=8)
    b.legend(loc="upper left", handlelength=0.9, handleheight=0.9, borderaxespad=0.2)
    fig.subplots_adjust(left=0.07, right=0.997)
    save(fig, "caption_quality")


def get_annotations(path: Path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with requests.get("https://s3.amazonaws.com/images.cocodataset.org/annotations/" + path.name, stream=True, timeout=60) as r:
            r.raise_for_status()
            part = path.with_suffix(".part")
            with part.open("wb") as f:
                shutil.copyfileobj(r.raw, f)
        part.rename(path)


def category_counts(released: set[int], path: Path) -> pd.Series:
    """Images that contain at least one object of each COCO category."""
    get_annotations(path)
    pairs, images = set(), set()
    with zipfile.ZipFile(path) as z:
        for split in ("train2017", "val2017"):
            d = json.loads(z.read(f"annotations/instances_{split}.json"))
            images |= {i["id"] for i in d["images"]}
            pairs |= {(a["image_id"], a["category_id"]) for a in d["annotations"] if a["image_id"] in released}
    assert released <= images, "some images are not in COCO 2017"
    names = {c["id"]: c["name"] for c in d["categories"]}
    print(f"{len({i for i, _ in pairs}):,} of {len(released):,} images have a labelled object; {len({c for _, c in pairs})} of {len(names)} categories occur")
    return pd.Series([names[c] for _, c in pairs]).value_counts()


def dataset_overview(args):
    caps = load_translations_wide(["gemma27b"]).dropna(subset=["ur_gemma27b"]).drop_duplicates("uid")
    words = caps.ur_gemma27b.str.split().str.len()
    n = category_counts(set(caps.image_id), args.coco_annotations)
    top = n.head(12)[::-1]
    print(f"words: mean {words.mean():.2f}, median {words.median():.0f}, 5-95% {words.quantile(.05):.0f}-{words.quantile(.95):.0f}, over 30: {(words > 30).sum()}")
    print(n.head(12).to_dict(), "| rarest", n.tail(3).to_dict())
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.3), gridspec_kw={"wspace": 0.42, "width_ratios": [1.1, 1]})

    h = words.value_counts().sort_index().loc[:30] / 1000
    a.bar(h.index, h, 0.84, color=BLUE)
    a.axvline(words.mean(), color=INK, lw=1, ls=(0, (3, 2)))
    a.text(words.mean() + 0.7, h.max() * 1.04, f"mean {words.mean():.1f} words", va="center", color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    a.set(xlim=(3, 30.6), ylim=(0, h.max() * 1.12), xlabel="Words per Urdu caption", ylabel="Captions (thousands)")
    a.set_title(f"(a) Caption length: {len(caps):,} captions", pad=8)

    b.barh(top.index, top / 1000, 0.68, color=BLUE)
    for y, v in enumerate(top):
        b.text(v / 1000 + 0.4, y, f"{v / 1000:.1f}", va="center", color=INK, fontsize=7)
    b.grid(False); b.set(xlabel="Images (thousands)", xlim=(0, top.max() / 1000 * 1.12)); b.tick_params(axis="y", labelcolor=INK, pad=2)
    b.margins(y=0.01)
    b.set_title("(b) Most common objects", pad=8)
    fig.subplots_adjust(left=0.07, right=0.997)
    save(fig, "dataset_overview")


def subset_balance(args):
    """Counts images, not objects, because the subset was stratified on which categories an image contains."""
    get_annotations(args.coco_annotations)
    with zipfile.ZipFile(args.coco_annotations) as z:
        d = json.loads(z.read("annotations/instances_train2017.json"))
    names = {c["id"]: c["name"] for c in d["categories"]}
    pairs = pd.DataFrame({(a["image_id"], names[a["category_id"]]) for a in d["annotations"]}, columns=["image_id", "category"])
    meta = load_image_meta()
    subset = set(meta.image_id[meta.split == "train"])
    assert subset <= set(pairs.image_id), "some subset images have no labelled object"
    half = pairs[pairs.image_id.isin(subset)]
    n_full, n_half = pairs.image_id.nunique(), len(subset)
    full = pairs.category.value_counts()
    kept = half.category.value_counts().reindex(full.index) / full
    share = pd.DataFrame({"full": 100 * full / n_full, "half": 100 * full * kept / n_half})
    gap = (share.half - share.full).abs().max()
    print(f"{n_half:,} of {n_full:,} images ({n_half / n_full:.2%}); {len(share)} categories, each keeps {kept.min():.1%}-{kept.max():.1%} "
          f"of its images; largest gap in share {gap:.3f} points")
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.6), gridspec_kw={"wspace": 0.25, "width_ratios": [1.15, 1]})

    top = share.head(12)[::-1]; y = np.arange(len(top))
    a.barh(y + 0.2, top.full, 0.36, color=AXIS, label=f"All training images ({n_full:,})")
    a.barh(y - 0.2, top.half, 0.36, color=BLUE, label=f"Our subset ({n_half:,})")
    a.set_yticks(y, top.index); a.tick_params(axis="y", labelcolor=INK, pad=2); a.margins(y=0.01)
    a.grid(False); a.grid(True, axis="x"); a.set(xlabel="Images containing the category (%)", xlim=(0, 60))
    a.legend(loc="lower right", handlelength=0.9, handleheight=0.9, borderaxespad=0.2)
    a.set_title("(a) Twelve most common categories", pad=8)

    lim = (0.1, 100)
    b.plot(lim, lim, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    b.scatter(share.full, share.half, s=16, color=BLUE, edgecolor="white", linewidth=0.5, zorder=2)
    ticks = [0.1, 1, 10, 100]
    b.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="All training images (%)", ylabel="Our subset (%)")
    b.set_xticks(ticks, [f"{t:g}" for t in ticks]); b.set_yticks(ticks, [f"{t:g}" for t in ticks]); b.minorticks_off(); b.grid(True, axis="both")
    b.text(0.14, 48, "dashed line: equal share", color=MUTED, va="center", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    b.set_title(f"(b) All {len(share)} categories", pad=8)
    fig.subplots_adjust(left=0.12, right=0.997)
    save(fig, "subset_balance")


def photo(coco_url: str, to: Path):
    r = requests.get(coco_url.replace("http://images.cocodataset.org", "https://s3.amazonaws.com/images.cocodataset.org"), timeout=30)
    r.raise_for_status(); to.write_bytes(r.content)


def save_typst(name: str, template: str, tmp: str):
    """Figures with Urdu text: Matplotlib misplaces some Nastaliq letters."""
    import typst
    out = RESULTS / "figures"; out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "cocourdu" / template, tmp)
    for ext, kw in (("pdf", {}), ("png", {"ppi": 300.0})):
        typst.compile(Path(tmp) / template, output=out / f"{name}.{ext}", root=tmp, font_paths=[FONTS], **kw)
    print("saved", out / name)


def photographers(flickr_urls: pd.Series) -> list[str]:
    """Names from Flickr, by image_id. Saved in assets/photographers.json (null = photo no longer on Flickr), so each photo
    is looked up once; Flickr blocks repeated requests, and then the rest stay "not looked up yet" until the next run."""
    path = ROOT / "assets" / "photographers.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for i, url in flickr_urls.items():
        if str(i) in known:
            continue
        page = requests.get(f"https://www.flickr.com/photo.gne?id={re.search(r'/([0-9]+)_', url)[1]}", timeout=20)
        if page.status_code == 429:
            print("Flickr is limiting requests: run again later for the missing photographers"); break
        r = requests.get("https://www.flickr.com/services/oembed/", params={"url": page.url, "format": "json"}, timeout=20)
        if r.status_code not in (200, 404):
            print(f"Flickr answered {r.status_code}: run again later for the missing photographers"); break
        known[str(i)] = r.json()["author_name"] if r.ok else None
        time.sleep(1)
    path.write_text(json.dumps(known, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return [known[str(i)] or "unknown, no longer on Flickr" if str(i) in known else "NOT LOOKED UP YET" for i in flickr_urls.index]


def dataset_examples(args):
    caps = load_translations_wide(["gemma27b"]).drop_duplicates("uid").set_index("uid")
    meta = load_image_meta().set_index("image_id")
    cards, credits = [], ["# Photo credits for dataset_examples", "", "| COCO image | Photographer | License | Source |", "|---|---|---|---|"]
    with tempfile.TemporaryDirectory() as tmp:
        for uid, author in EXAMPLES:
            c = caps.loc[uid]; m = meta.loc[c.image_id]
            photo(m.coco_url, Path(tmp) / f"{c.image_id}.jpg")
            cards.append({"img": f"{c.image_id}.jpg", "en": " ".join(c.caption_en.split()), "ur": c.ur_gemma27b.strip()})
            credits.append(f"| {c.image_id} | {author or 'unknown, no longer on Flickr'} | {LICENSES[m.license_id]} | {m.flickr_url} |")
        (Path(tmp) / "cards.json").write_text(json.dumps(cards, ensure_ascii=False), encoding="utf-8")
        save_typst("dataset_examples", "examples.typ", tmp)
    (RESULTS / "figures" / "dataset_examples_credits.md").write_text("\n".join(credits) + "\n", encoding="utf-8")


def pipeline(args):
    """Steps 1-2 count captions once each: 92 source rows repeat a caption."""
    caps = load_translations_wide(["gemma27b"]).drop_duplicates("uid").set_index("uid")
    done = caps.dropna(subset=["ur_gemma27b"])
    raw = pd.read_parquet(translation_path("gemma27b", raw=True)).set_index("uid").ur_gemma27b.reindex(done.index)
    before_words = pd.read_parquet(DATA / "translations" / "gemma27b_repaired_before_word_fix.parquet").set_index("uid").ur_gemma27b.reindex(done.index)
    with sqlite3.connect(f"file:{args.db}?mode=ro", uri=True) as con:
        r = pd.read_sql("SELECT item_id, rater FROM ratings", con)
    items = {json.loads(l)["item_id"] for l in (DATA / "study" / "items.jsonl").open(encoding="utf-8")}
    r = r[r.item_id.isin(items) & r.rater.isin(json.loads((DATA / "study" / "assignment.json").read_text())["raters"])]
    uid = EXAMPLES[0][0]; ex = done.loc[uid]
    train, test = done[done.split == "train"], done[done.split == "validation"]
    n = {"src_images": caps.image_id.nunique(), "src_captions": len(caps), "removed": len(caps) - len(done), "captions": len(done),
         "images": done.image_id.nunique(), "study": r.item_id.nunique(), "raters": r.rater.nunique(), "ratings": len(r),
         "train_images": train.image_id.nunique(), "train_captions": len(train), "test_images": test.image_id.nunique(), "test_captions": len(test)}
    d = {k: f"{v:,}" for k, v in n.items()}
    d |= {"script_pct": f"{(raw != before_words).mean():.1%}", "words_pct": f"{(before_words != done.ur_gemma27b).mean():.1%}",
          "photo": "photo.jpg", "en": " ".join(ex.caption_en.split()), "ur": ex.ur_gemma27b.strip()}
    print(d)
    with tempfile.TemporaryDirectory() as tmp:
        photo(load_image_meta().set_index("image_id").loc[ex.image_id].coco_url, Path(tmp) / "photo.jpg")
        (Path(tmp) / "data.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        save_typst("pipeline", "pipeline.typ", tmp)


def search_before_after(args):
    from cocourdu.qe.siglip import SIGLIP2_BASE, SigLIP2

    caps = load_translations_wide(["gemma27b"]).dropna(subset=["ur_gemma27b"]).drop_duplicates("uid").set_index("uid")
    test = caps[caps.split == "validation"]; q = test.loc[QUERIES]
    emb = DATA / "embeddings" / SIGLIP2_BASE.split("/")[-1]
    ids = np.load(emb / "image_ids.npy"); keep = np.isin(ids, test.image_id.unique())
    ids, images = ids[keep], np.load(emb / "image_emb.npy")[keep].astype(np.float32)
    assert len(ids) == 5000
    rows = [{"en": " ".join(e.split()), "ur": u.strip()} for e, u in zip(q.caption_en, q.ur_gemma27b)]
    for when, model in (("before", SIGLIP2_BASE), ("after", str(args.trained_model))):
        sim = SigLIP2(model).embed_texts(q.ur_gemma27b.tolist()) @ images.T
        for row, s, image in zip(rows, sim, q.image_id):
            row[when] = int((s > s[ids == image]).sum()) + 1
            row[f"{when}_top"] = [{"img": f"{i}.jpg", "hit": bool(i == image)} for i in ids[np.argsort(-s)[:TOP]]]
    for row in rows:
        print(row["en"], "| rank", row["before"], "->", row["after"])
    shown = sorted({int(t["img"][:-4]) for r in rows for w in ("before_top", "after_top") for t in r[w]})
    meta = load_image_meta().set_index("image_id").loc[shown]
    for t in (t for r in rows for w in ("before_top", "after_top") for t in r[w]):
        t["whole"] = "ND" in LICENSES[meta.license_id[int(t["img"][:-4])]]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(8) as pool:
        list(pool.map(photo, meta.coco_url, [Path(tmp) / f"{i}.jpg" for i in shown]))
        (Path(tmp) / "rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        save_typst("search_before_after", "search.typ", tmp)
    authors = photographers(meta.flickr_url)
    lines = ["# Photo credits for search_before_after", "", "| COCO image | Photographer | License | Source |", "|---|---|---|---|"]
    lines += [f"| {i} | {a} | {LICENSES[m.license_id]} | {m.flickr_url} |" for i, a, m in zip(shown, authors, meta.itertuples())]
    (RESULTS / "figures" / "search_before_after_credits.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


FIGURES = {"dataset_overview": dataset_overview, "subset_balance": subset_balance, "caption_quality": caption_quality, "dataset_examples": dataset_examples, "pipeline": pipeline,
           "search_before_after": search_before_after}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help=f"which figures; default all: {', '.join(FIGURES)}")
    ap.add_argument("--db", type=Path, default=RESULTS / "ratings.sqlite", help="ratings from the rating tool")
    ap.add_argument("--trained-model", type=Path, default=DATA / "models" / "siglip2-base-patch16-224-coco-urdu")
    ap.add_argument("--coco-annotations", type=Path, default=DATA / "coco" / "annotations_trainval2017.zip")
    args = ap.parse_args()
    for name in args.names or FIGURES:
        FIGURES[name](args)
