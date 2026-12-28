# COCO-Urdu: A Large-Scale Image–Text Dataset for Urdu Vision–Language Learning

COCO-Urdu contains **317,288 Urdu captions for 63,547 MS-COCO images**, each paired with its original English caption. The
captions were translated with Gemma 3 27B, cleaned, and assessed with automatic quality estimation and human ratings. Training
on them improves Urdu text-to-image Recall@1 by **18.6 to 48.2 points** across three vision–language models.

This repository has the code, the paper source and the saved results.

| | |
|---|---|
| **Dataset** | [umairhassan02/coco-urdu](https://huggingface.co/datasets/umairhassan02/coco-urdu) |
| **SigLIP 2 Base** | [siglip2-base-patch16-224-coco-urdu](https://huggingface.co/umairhassan02/siglip2-base-patch16-224-coco-urdu) |
| **SigLIP 2 SO400M** | [siglip2-so400m-patch14-384-coco-urdu](https://huggingface.co/umairhassan02/siglip2-so400m-patch14-384-coco-urdu) |
| **MetaCLIP 2 Huge** | [metaclip-2-worldwide-huge-quickgelu-coco-urdu](https://huggingface.co/umairhassan02/metaclip-2-worldwide-huge-quickgelu-coco-urdu) |
| **Paper** | not published yet; source in [`paper.tex`](paper.tex) |

![Six COCO photos with their English and Urdu captions](results/figures/dataset_examples.png)

Photo credits: [`dataset_examples_credits.md`](results/figures/dataset_examples_credits.md).

## Use the dataset

```python
from datasets import load_dataset

ds = load_dataset("umairhassan02/coco-urdu")
row = ds["test"][0]
print(row["caption_ur"], "|", row["caption_en"], "|", row["coco_url"])
```

| Split | Images | Captions | Source |
|---|---:|---:|---|
| train | 58,547 | 292,318 | a subset of COCO train2017 |
| test | 5,000 | 24,970 | all of COCO val2017 |

Images are not included: each row links to the image on COCO's servers. To search images with Urdu text, see the example on each
model page.

## Results

**Caption quality.** COMET-Kiwi averages 0.792 over all captions. Three people rated 300 sampled captions from 0 to 100; weighted
to represent the whole dataset, adequacy is 88.3 and fluency is 84.6. The ratings were collected before the final wrong-word
corrections.

**Urdu image–text retrieval.** Text-to-image Recall@1 on the test split, in %. Trained results are means over three seeds.

| Model | Before training | Trained on the English captions | Trained on COCO-Urdu |
|---|---:|---:|---:|
| SigLIP 2 Base | 2.4 | 4.2 | **45.8** |
| SigLIP 2 SO400M | 5.8 | 9.3 | **54.0** |
| MetaCLIP 2 Huge | 27.7 | 29.7 | **46.3** |

The test captions are machine-translated by the same system as the training captions, so results on Urdu written by people may
be lower.

## Code

```bash
git clone -b v2 https://github.com/umair-hassan2/COCO-Urdu.git
cd COCO-Urdu
uv sync --extra ml --extra rating --extra analysis
```

COMET-Kiwi and xCOMET need the `qe` extra, which pins an older `transformers`, so install it in a separate environment.

| Step | Script |
|---|---|
| Translate the captions (GPU) | `scripts/03_translate_vllm.py` |
| Find and fix letters from other scripts | `scripts/13_script_contamination.py`, `14_build_repair_map.py`, `15_apply_repairs.py` |
| Find refusals | `scripts/16_flag_refusals.py` |
| Find and fix wrong words | `scripts/18_wrong_words.py`, `19_fix_wrong_words.py` |
| Score every caption with COMET-Kiwi (GPU) | `scripts/11_comet_full.py` |
| Sample, rate and analyze the human study | `scripts/05_build_study.py`, [`rating_tool/`](rating_tool/README.md), `scripts/07_analyze_ratings.py` |
| Score the study captions with all four metrics | `scripts/06_score_qe.py` |
| Embed the images, then train and test retrieval | `scripts/02_embed_images.py`, `08_retrieval.py` |
| Measure how related the retrieved images are | `scripts/21_related_results.py` |
| Draw the figures | `scripts/12_figures.py` |

Each script explains its inputs and options at the top. The GPU steps ran on Google Colab with the notebooks in
[`colab/`](colab/README.md). Some steps need intermediate files that are not in this repository.

- [`results/`](results): retrieval scores for every run, figures and correction reports
- [`repairs/`](repairs): the reviewed corrections and the excluded captions
- [`docs/FINDINGS.md`](docs/FINDINGS.md): detailed notes on translation errors and results

## License

- **Code:** Apache 2.0 ([`LICENSE`](LICENSE))
- **Captions:** CC BY 4.0. The English captions are from MS-COCO.
- **Images:** not included. Each photo has its own Flickr license.
- **Models:** the two SigLIP 2 models are Apache 2.0. The MetaCLIP 2 model is CC BY-NC 4.0, for non-commercial use only.

## Citation

Until the paper is published, please cite the dataset:

```bibtex
@misc{hassan2026cocourdu,
  title  = {{COCO-Urdu}: A Large-Scale Image--Text Dataset for {Urdu} Vision--Language Learning},
  author = {Hassan, Umair},
  year   = {2026},
  url    = {https://huggingface.co/datasets/umairhassan02/coco-urdu}
}
```
