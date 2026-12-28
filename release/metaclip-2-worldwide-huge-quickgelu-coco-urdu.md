---
language:
- ur
license: cc-by-nc-4.0
library_name: transformers
pipeline_tag: zero-shot-image-classification
base_model: facebook/metaclip-2-worldwide-huge-quickgelu
base_model_relation: finetune
datasets:
- umairhassan02/coco-urdu
tags:
- urdu
- image-text-retrieval
- vision-language
model-index:
- name: metaclip-2-worldwide-huge-quickgelu-coco-urdu
  results:
  - task:
      type: image-text-retrieval
      name: Urdu image-text retrieval
    dataset:
      name: COCO-Urdu
      type: umairhassan02/coco-urdu
      split: test
    metrics:
    - type: text_to_image_recall_at_1
      value: 46.43
      name: Text-to-image Recall@1
    - type: text_to_image_recall_at_5
      value: 73.82
      name: Text-to-image Recall@5
    - type: text_to_image_recall_at_10
      value: 83.06
      name: Text-to-image Recall@10
    - type: image_to_text_recall_at_1
      value: 67.36
      name: Image-to-text Recall@1
    - type: image_to_text_recall_at_5
      value: 88.38
      name: Image-to-text Recall@5
    - type: image_to_text_recall_at_10
      value: 93.42
      name: Image-to-text Recall@10
---

# MetaCLIP 2 Huge, trained on COCO-Urdu

This is [`facebook/metaclip-2-worldwide-huge-quickgelu`](https://huggingface.co/facebook/metaclip-2-worldwide-huge-quickgelu) with its text side trained on the Urdu captions of
[COCO-Urdu](https://huggingface.co/datasets/umairhassan02/coco-urdu). It scores how well an Urdu text and an image match, so you
can search images with Urdu text, or Urdu texts with an image.

**Text-to-image Recall@1 on Urdu rises from 27.7% to 46.4%.** The largest of the three COCO-Urdu models. SigLIP 2 SO400M scores higher, is smaller and allows commercial use, so prefer it unless you need MetaCLIP 2.

## Use

```python
import requests
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

name = "umairhassan02/metaclip-2-worldwide-huge-quickgelu-coco-urdu"
model = AutoModel.from_pretrained(name).eval()
processor = AutoProcessor.from_pretrained(name)

urls = [
    "http://images.cocodataset.org/val2017/000000039769.jpg",  # two cats on a sofa
    "http://images.cocodataset.org/val2017/000000000285.jpg",  # a bear
]
images = [Image.open(requests.get(u, stream=True).raw).convert("RGB") for u in urls]
query = "دو بلیاں صوفے پر لیٹی ہوئی ہیں۔"  # two cats are lying on a sofa

# max_length must be 77, as in training
text = processor(text=[query], padding="max_length", max_length=77, truncation=True, return_tensors="pt")
pixels = processor(images=images, return_tensors="pt")
with torch.no_grad():
    t = torch.nn.functional.normalize(model.get_text_features(**text), dim=-1)
    i = torch.nn.functional.normalize(model.get_image_features(**pixels), dim=-1)
print(t @ i.T)  # the higher number is the better match
```

The weights are 7.4 GB. Tested with `transformers` 4.57.6. Loading may print a warning about an "incorrect regex pattern". Ignore it, and do not
set `fix_mistral_regex=True`: the tokenizer is the original model's, and that option fails with it.

## Results

Urdu retrieval on the COCO-Urdu test split: 5,000 images and 24,970 captions, Recall@K in %. "Text → image" finds the one correct
image for a caption. "Image → text" finds any of the image's own captions.

| | Text → image R@1 | R@5 | R@10 | Image → text R@1 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|---:|
| Original model | 27.7 | 51.4 | 62.1 | 46.0 | 72.0 | 80.9 |
| Trained on the English captions, mean of 3 seeds | 29.7 | 55.3 | 66.6 | 48.8 | 75.5 | 84.5 |
| Trained on COCO-Urdu, mean of 3 seeds | 46.3 | 73.6 | 83.0 | 66.8 | 87.9 | 93.2 |
| **This model** (seed 0) | **46.4** | **73.8** | **83.1** | **67.4** | **88.4** | **93.4** |

The English row uses the same images and settings. It shows that the gain comes from the Urdu captions, not from more training
on COCO.

## Training

| | |
|---|---|
| Data | 292,318 Urdu captions of 58,547 images (COCO-Urdu train split) |
| Trained part | the text side only, 1,227M of 1,859M parameters; the image side is unchanged |
| Settings | 2 epochs, batch size 256, AdamW, learning rate 2e-5, weight decay 0.01, bf16 |
| Loss | softmax over the batch, as in CLIP |
| Input | images at 224 × 224, up to 77 text tokens |

The same settings were used for all models, and nothing was tuned on the test split. Token embeddings that never occur in the training captions were left untrained.

## Limits

- **It was trained and tested on machine-translated captions** from the same translation system. Results on Urdu written by people
  may be lower; we have not measured them.
- **It was trained on short descriptions of everyday photos.** Other kinds of text and images are untested.
- **Other languages were not re-tested.** Training only on Urdu may have made the model worse in English and other languages.
- It inherits the biases of the original model and of COCO. Do not use it to identify people or to make decisions about them.

## License

**CC BY-NC 4.0: non-commercial use only**, the same as the original model. The text side was modified as described above.

## Citation

The paper describing COCO-Urdu is not published yet. Until then, please cite the dataset and the original model:

```bibtex
@misc{hassan2026cocourdu,
  title  = {{COCO-Urdu}: A Large-Scale Image--Text Dataset for {Urdu} Vision--Language Learning},
  author = {Hassan, Umair},
  year   = {2026},
  url    = {https://huggingface.co/datasets/umairhassan02/coco-urdu}
}

@misc{metaclip2,
  title  = {MetaCLIP 2: A Worldwide Scaling Recipe},
  author = {Chuang, Yung-Sung and Li, Yang and Wang, Dong and Yeh, Ching-Feng and others},
  year   = {2025},
  eprint = {2507.22062},
  archivePrefix = {arXiv}
}
```

Code: [github.com/umair-hassan2/COCO-Urdu, branch `v2`](https://github.com/umair-hassan2/COCO-Urdu/tree/v2)
