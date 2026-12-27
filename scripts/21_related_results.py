"""Are the other images a query returns more related to it after training? -> results/related_results.json

Recall only counts the one correct image. Here the correct image is left out, and each remaining image in the top 4 counts
as related if it shares a COCO object category (other than "person") with the correct image. Same measure for random
images. SigLIP 2 base, before and after training on COCO-Urdu (seed 0), all Urdu test captions.
  python scripts/sync.py pull data/models/siglip2-base-patch16-224-coco-urdu
  python scripts/21_related_results.py
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cocourdu import DATA, RESULTS
from cocourdu.data import load_translations_wide
from cocourdu.qe.siglip import SIGLIP2_BASE, SigLIP2

TOP = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trained-model", type=Path, default=DATA / "models" / "siglip2-base-patch16-224-coco-urdu")
    ap.add_argument("--coco-annotations", type=Path, default=DATA / "coco" / "annotations_trainval2017.zip", help="downloaded by 12_figures.py dataset_overview")
    args = ap.parse_args()
    caps = load_translations_wide(["gemma27b"]).dropna(subset=["ur_gemma27b"])
    caps = caps[caps.split == "validation"]
    emb = DATA / "embeddings" / SIGLIP2_BASE.split("/")[-1]
    ids = np.load(emb / "image_ids.npy"); keep = np.isin(ids, caps.image_id.unique())
    ids, images = ids[keep], np.load(emb / "image_emb.npy")[keep].astype(np.float32)
    row = {int(i): k for k, i in enumerate(ids)}; gt = np.array([row[int(i)] for i in caps.image_id])

    with zipfile.ZipFile(args.coco_annotations) as z:
        ann = json.loads(z.read("annotations/instances_val2017.json"))
    cats = {c["id"]: k for k, c in enumerate(c for c in ann["categories"] if c["name"] != "person")}
    has = np.zeros((len(ids), len(cats)), dtype=np.float32)
    for a in ann["annotations"]:
        if a["category_id"] in cats and a["image_id"] in row:
            has[row[a["image_id"]], cats[a["category_id"]]] = 1
    related = has @ has.T > 0
    use = has[gt].any(axis=1)  # the correct image has an object other than a person
    off = related.copy(); np.fill_diagonal(off, False)
    res = {"model": SIGLIP2_BASE, "top": TOP, "captions": int(use.sum()), "random": float(off[gt[use]].sum(1).mean() / (len(ids) - 1))}
    for when, model in (("before", SIGLIP2_BASE), ("after", str(args.trained_model))):
        sim = SigLIP2(model).embed_texts(caps.ur_gemma27b.tolist(), batch_size=256) @ images.T
        top = np.argsort(-sim, axis=1)[:, :TOP]; other = top != gt[:, None]
        rel = related[gt[:, None], top]
        miss = use & other.all(axis=1)  # the correct image is not in the top 4 at all
        res[when] = {"t2i_R@1": float((top[:, 0] == gt).mean()), "related": float(rel[use][other[use]].mean()),
                     "captions_missed": int(miss.sum()), "related_when_missed": float(rel[miss].mean())}
        print(when, res[when], flush=True)
    print("random", res["random"], "captions", res["captions"])
    (RESULTS / "related_results.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
