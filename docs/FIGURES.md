# Paper figures: what they show and what to write about them

Five figures, all built by `scripts/12_figures.py` into `results/figures/` (PDF for the paper, PNG for viewing). Each entry has
a caption, a paragraph that can go into the paper, and what the figure does not show.

| # | Figure | Paper section |
|---|---|---|
| 1 | Dataset examples | introduction |
| 2 | Pipeline | dataset construction |
| 3 | Dataset overview | dataset construction |
| 4 | Caption quality | quality estimation and human evaluation |
| 5 | Search before and after training | retrieval experiments |

The main retrieval results are a table, not a figure: see `docs/FINDINGS.md` § Benchmarking results.

---

## 1. Dataset examples

![Dataset examples](../results/figures/dataset_examples.png)

**Caption.** Selected examples from COCO-Urdu: COCO images with an original English caption and its Urdu translation. Photo
credits are in the appendix.

**For the paper.** COCO-Urdu pairs everyday photographs with Urdu captions. The examples cover animals, food, people and
landscapes. The Urdu captions keep the content of the English ones, such as objects, counts, colours and actions, and are
written as ordinary Urdu sentences rather than word-for-word copies: "A dog is sitting in the grass, wearing a hat" becomes
"a dog is sitting in the grass and it has put on a hat".

**Do not claim.** The examples were chosen by hand among captions with a high COMET-Kiwi score (at least 0.845), so they show
what the data looks like, not its average quality. Figure 4 does that.

**Credits.** `results/figures/dataset_examples_credits.md`. Two photographers are unknown: their photos are no longer on Flickr.

---

## 2. Pipeline

![Pipeline](../results/figures/pipeline.png)

**Caption.** How COCO-Urdu is built and evaluated. English MS-COCO captions are machine-translated, cleaned and released, then
assessed by automatic quality estimation, human ratings and image–text retrieval.

**For the paper.** We translate the 317,829 distinct English captions of 63,549 MS-COCO images with Gemma 3 27B. Cleaning
then does two things. It removes 541 captions that are not translations of a real caption: refusals, annotator notes and
repetition loops. It also corrects two recurring errors: letters from another script inside an Urdu word (2.1% of captions),
and wrong words, such as *giraffe* rendered as زیرہ, "cumin" (2.7%). The released dataset has 317,288 captions for 63,547
images. We assess it in three ways: automatic quality estimation on every caption, human ratings on a sample, and
a downstream retrieval task.

**Details for the text.**
- Cleaning removes only 0.17% of the captions. Two images lose all their captions, hence 63,547 images instead of 63,549.
- 317,829 counts each caption once; COCO's own files have 317,921 rows, 92 of them repeats.

**Do not claim** that no errors remain. Misspellings and rare wrong words do (`docs/FINDINGS.md`, Finding 4).

---

## 3. Dataset overview

![Dataset overview](../results/figures/dataset_overview.png)

**Caption.** COCO-Urdu at a glance. (a) Words per Urdu caption; 531 captions longer than 30 words are not shown. (b) The 12 most
common COCO object categories, by number of images containing at least one.

**For the paper.** Urdu captions have 12.5 words on average (median 12), and at least 90% have between 8 and 18. The English
originals average 10.5 words, so the Urdu is about 20% longer. The images cover all 80 COCO object categories. As in COCO
itself, the distribution is uneven: people appear in 34,750 images (55%), about five times as many as the next category,
chairs (6,967), while the rarest, hair driers, appears in 104.

**Details for the text.**
- Words are counted by splitting at spaces.
- Object labels are COCO's own 2017 annotations. 63,499 of the 63,547 images have at least one labelled object.

**Do not claim** that the images represent life where Urdu is spoken. They are COCO's images, and only the captions are Urdu.

---

## 4. Caption quality

![Caption quality](../results/figures/caption_quality.png)

**Caption.** Quality of the Urdu captions. (a) COMET-Kiwi scores of all captions. (b) Human adequacy and fluency scores of 300
sampled captions, averaged over raters and weighted to represent the whole dataset.

**For the paper.** Both measures indicate that most captions are good translations. COMET-Kiwi averages 0.792 over all 317,288
captions, and 89.5% score 0.7 or higher; the scores bunch near the top, with a thin tail of weak captions. In the human study,
mean adequacy is 88.3 and mean fluency 84.6 out of 100. An estimated 83% of captions score 80 or higher for adequacy and 75%
for fluency, while about 5% score below 60 on each. Adequacy is higher than fluency: the captions keep the meaning of the
English slightly better than they read as natural Urdu.

**Do not claim.**
- The human scores are **provisional**: they were collected before the wrong-word fix.
- COMET-Kiwi's 0.7 is a round number for reading the chart, not an official threshold for good quality.

---

## 5. Search before and after training

![Search before and after training](../results/figures/search_before_after.png)

**Caption.** Top-4 images for three selected Urdu queries, using SigLIP 2 base before and after training on COCO-Urdu (seed 0),
over the 5,000 test images. The correct image is outlined in blue. English is shown for reference only.

**For the paper.** Before training, the model catches little of the Urdu query. For "two white trains are parked side by side"
it returns sheep, zebras, birds and giraffes: several of them show two animals, but none shows a train. After training, all
four results are trains and the correct image comes first. The third query shows that the improvement goes beyond finding one
exact image. The correct photo is ranked only 14th, yet all four results show tennis players, which is what the query
describes.

This holds across the test set. Recall counts only the one correct image, so we also measured whether the *other* images in the
top 4 are related to the query, meaning that they share an object category other than "person" with the correct image. The
share of related images rises from 35% before training to 87% after, against 9% for randomly chosen images. When the trained
model misses the correct image entirely, 86% of its top 4 are still related. Training on COCO-Urdu therefore teaches the model
to connect Urdu words with the right kinds of objects and scenes, not only to match a caption to its own image.

| Other images in the top 4 that are related to the query | |
|---|---:|
| random images | 8.7% |
| before training | 34.6% |
| after training | **86.5%** |
| after training, when the correct image is not in the top 4 (7,386 captions) | 86.3% |

**How it was measured.** `scripts/21_related_results.py` → `results/related_results.json`. It covers the 24,640 of 24,970 test
captions whose image has a labelled object other than a person. "Related" is a rough measure: two images can share a chair
and little else, which is why the random baseline is given.

**Do not claim.**
- That the model "understands Urdu" in general. The test captions come from the same translation system as the training
  captions, and Urdu written by people was not tested.
- That these three queries are typical. They were chosen by hand from 24, two successes and one miss. The table is the evidence.

**Before publishing.** Photographer names for the credits are still missing (`results/figures/search_before_after_credits.md`):
Flickr was limiting requests. Run the figure again to fill them in. Eight of the 22 photos are licensed for non-commercial use
only, so check the venue's rules. Photos whose license allows no changes are shown uncropped.

---

## Rebuild

```bash
uv sync --extra ml --extra analysis
python scripts/sync.py pull data/models/siglip2-base-patch16-224-coco-urdu   # figure 5 only
python scripts/12_figures.py                                                 # all figures
python scripts/21_related_results.py                                         # the table in figure 5's section
```

Figure 4 needs the rating database, which is not in the repository. Fonts are in `assets/fonts/` (SIL Open Font License).
Charts use Matplotlib; figures with Urdu text use Typst, because Matplotlib misplaces some letters of the Nastaliq script.
