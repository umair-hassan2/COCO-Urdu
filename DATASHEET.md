# Datasheet for COCO-Urdu

Follows the questions of Gebru et al., *Datasheets for Datasets*. It describes the released dataset,
[umairhassan02/coco-urdu](https://huggingface.co/datasets/umairhassan02/coco-urdu).

## Motivation
- **Purpose:** Urdu image–text data for training and testing vision–language models, with the original English captions alongside.
- **Creator and funding:** Umair Hassan, independent; no funding.

## Composition
- **Size:** 317,288 Urdu captions for 63,547 MS-COCO images. 98.9% of the images have five captions.
- **Splits:** train has 58,547 images and 292,318 captions, from a subset of COCO train2017. Test has 5,000 images and 24,970
  captions, from all of COCO val2017. No image is in both.
- **Fields:** `uid`, `image_id`, `caption_en`, `caption_ur`, `coco_url`.
- **Images:** not included, only linked. Some show people, as in COCO; no personal data was added.

## Collection
- **Image selection:** about half of the COCO training images, chosen by stratified sampling to keep the share of each of the
  80 object categories (within 0.08 percentage points).
- **Translation:** 317,829 distinct English captions were translated with Gemma 3 27B (4-bit), using one prompt with five
  examples and no sampling. The model did not see the images. Prompt: [`cocourdu/prompts.py`](cocourdu/prompts.py).

## Cleaning
- **Removed:** 541 captions: 396 refusals or other replies that were not translations, 139 whose English is an annotator's note,
  and 6 repetition loops. Two images lost all their captions.
- **Corrected:** letters from other scripts inside Urdu words (2.1% of captions) and recurring wrong words (2.7%). The reviewed
  corrections are in [`repairs/`](repairs).

## Quality
- **Automatic:** COMET-Kiwi averages 0.792 over all captions.
- **Human:** three external raters, not including the author, scored 300 sampled captions from 0 to 100 and tagged errors, giving
  700 ratings. Weighted to represent the whole dataset, adequacy is 88.3 and fluency is 84.6. The ratings were collected before
  the wrong-word corrections. Instructions: [`rating_tool/guidelines.md`](rating_tool/guidelines.md).

## Uses and limits
- **Intended for:** research on Urdu image–text retrieval and other Urdu vision–language tasks.
- **Machine-translated, in both splits:** some errors remain, and the test split rewards the translator's habits. Test on Urdu
  written by people before drawing wider conclusions.
- **COCO's content:** the images were not chosen to represent places where Urdu is spoken, and the captions keep the assumptions
  of the original English ones, for example about people's gender.

## Distribution and maintenance
- **License:** captions are CC BY 4.0; images keep their own Flickr licenses. See [`DATA_LICENSE.md`](DATA_LICENSE.md).
- **Corrections:** please open an issue in the [GitHub repository](https://github.com/umair-hassan2/COCO-Urdu/issues).
