---
pretty_name: COCO-Urdu
language:
- ur
- en
license: cc-by-4.0
task_categories:
- image-to-text
- text-to-image
- translation
size_categories:
- 100K<n<1M
source_datasets:
- extended|coco
annotations_creators:
- machine-generated
language_creators:
- machine-generated
tags:
- urdu
- image-captioning
- image-text-retrieval
- coco
- low-resource
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: test
    path: data/test.parquet
---

# COCO-Urdu

COCO-Urdu contains **317,288 Urdu captions for 63,547 MS-COCO images**, each paired with its original English caption. The
captions were machine-translated with Gemma 3 27B, cleaned, and then assessed with automatic quality estimation, human
ratings and image–text retrieval.

Images are not included: each row links to the image on COCO's servers.

| Split | Images | Captions | Source |
|---|---:|---:|---|
| train | 58,547 | 292,318 | a subset of COCO train2017 |
| test | 5,000 | 24,970 | all of COCO val2017 |

No image is in both splits. 98.9% of the images have exactly five captions.

## Use

```python
from datasets import load_dataset

ds = load_dataset("umairhassan02/coco-urdu")
row = ds["test"][0]
print(row["caption_ur"], "|", row["caption_en"])
```

To load the image of a row:

```python
import requests
from PIL import Image

image = Image.open(requests.get(row["coco_url"], stream=True).raw).convert("RGB")
```

## Fields

| Field | Type | Meaning |
|---|---|---|
| `uid` | string | caption ID: the COCO image ID and a short hash |
| `image_id` | int | COCO image ID |
| `caption_en` | string | original English COCO caption |
| `caption_ur` | string | Urdu translation |
| `coco_url` | string | link to the image |

## How it was made

1. **Translation.** 317,829 distinct English captions were translated with Gemma 3 27B (a 4-bit version,
   `RedHatAI/gemma-3-27b-it-quantized.w4a16`), using one prompt with five example translations and no sampling.
2. **Removal.** 541 captions were removed: 396 where the model refused or answered instead of translating, 139 whose
   English is an annotator's note rather than a caption, and 6 repetition loops.
3. **Correction.** Two recurring errors were fixed: letters from another script inside an Urdu word (2.1% of captions), and
   wrong words, such as *giraffe* translated as "cumin" (2.7%).

Urdu captions have 12.5 words on average, English ones 10.5.

## Quality

**Automatic, all captions.** COMET-Kiwi (`Unbabel/wmt22-cometkiwi-da`) averages **0.792** (median 0.812). 89.5% of captions
score 0.7 or higher, and 0.1% score below 0.5.

**Human, 300 sampled captions.** Three raters gave 700 ratings from 0 to 100. Means are weighted to represent the whole
dataset.

| | Mean | 95% interval |
|---|---:|---|
| Adequacy (is the meaning kept?) | **88.3** | 86.7–89.7 |
| Fluency (is it good Urdu?) | **84.6** | 83.2–86.0 |

These ratings were collected before the wrong-word correction in step 3.

**Downstream use.** Training on COCO-Urdu improves Urdu image–text retrieval for all three models we tested. Text-to-image
Recall@1 on the test split, in %; trained results are means over three seeds:

| Model | Before training | Trained on COCO-Urdu |
|---|---:|---:|
| [SigLIP 2 base](https://huggingface.co/umairhassan02/siglip2-base-patch16-224-coco-urdu) | 2.4 | **45.8** |
| [SigLIP 2 SO400M](https://huggingface.co/umairhassan02/siglip2-so400m-patch14-384-coco-urdu) | 5.8 | **54.0** |
| [MetaCLIP 2 Huge](https://huggingface.co/umairhassan02/metaclip-2-worldwide-huge-quickgelu-coco-urdu) | 27.7 | **46.3** |

Training on the English captions of the same images, with the same settings, adds only 1.7 to 3.5 points.

## Limits

- **The captions are machine-translated, in both splits.** Some misspellings, wrong words and gender or number errors remain.
  A model trained on this data can learn the translator's habits, and the test split rewards them. Test on Urdu written by
  people before drawing wider conclusions.
- **The content is COCO's.** The images were not chosen to represent places where Urdu is spoken, and the captions keep the
  assumptions of the original English ones, for example about people's gender.
- **Train on train, test on test.** Many vision models have already seen COCO images during their own training.

## License

- **Captions:** CC BY 4.0. The English captions are from MS-COCO, whose annotations are
  [CC BY 4.0](https://cocodataset.org/#termsofuse) and belong to the COCO Consortium. The Urdu captions are translations of them.
- **Images:** not included and not covered by this license. Each photo has its own Flickr license, and COCO asks users to follow
  the Flickr Terms of Use.
- **Gemma:** the translations are outputs of Gemma 3. Google claims no rights in them, but the
  [Gemma Terms of Use](https://ai.google.dev/gemma/terms) treat a model trained on Gemma outputs *to perform similarly to Gemma*
  as a Gemma derivative. Check them if that is your plan.

## Citation

The paper describing COCO-Urdu is not published yet. Until then:

```bibtex
@misc{hassan2026cocourdu,
  title  = {{COCO-Urdu}: A Large-Scale Image--Text Dataset for {Urdu} Vision--Language Learning},
  author = {Hassan, Umair},
  year   = {2026},
  url    = {https://huggingface.co/datasets/umairhassan02/coco-urdu}
}
```

Please also cite MS-COCO:

```bibtex
@article{chen2015cococaptions,
  title   = {Microsoft {COCO} Captions: Data Collection and Evaluation Server},
  author  = {Chen, Xinlei and Fang, Hao and Lin, Tsung-Yi and Vedantam, Ramakrishna and Gupta, Saurabh and Dollar, Piotr and Zitnick, C. Lawrence},
  journal = {arXiv preprint arXiv:1504.00325},
  year    = {2015}
}
```

Code: [github.com/umair-hassan2/COCO-Urdu, branch `v2`](https://github.com/umair-hassan2/COCO-Urdu/tree/v2)
