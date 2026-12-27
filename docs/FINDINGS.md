# v2 findings worth putting in the paper

A running log of things the v2 run turned up that are results in their own right, not just
build notes. Each entry states what is broken, why, how much, and how it was measured, so it can be
lifted into the paper with the numbers intact. Build/status notes stay in `PROGRESS.md`.

Every entry is tagged **PAPER** or **INTERNAL**. The paper is a standalone dataset paper and never
mentions v1, so anything whose subject is v1 is internal regardless of how solid it is.

| | | |
|---|---|---|
| Finding 1 — cross-script substitution | **PAPER** | §4, machine translation |
| Finding 2 — refusals in the corpus | **PAPER** | §4, machine translation |
| Finding 4 — recurring wrong words | **PAPER** | dataset quality / limitations |
| Results — quality estimation | **PAPER** | quality estimation: whole dataset and study sample |
| Results — human study | **PAPER** | human evaluation; provisional until the re-rating |
| Benchmarking results — Urdu retrieval | **PAPER** | downstream evaluation; initial, one model |
| Finding 3 — v1 Table 2 inflation | **INTERNAL** | subject is v1; it is why v2 never refines references |

---

## Corpus accounting

Four numbers describe the same dataset; state them once so they are not read as inconsistent.

| | count | why it differs |
|---|---|---|
| images | 63,549 | 58,549 train + 5,000 val |
| source caption rows | 317,921 | as published |
| captions translated | 317,829 | 92 rows share a `uid` and are de-duplicated before generation |
| after removing refusals | 317,433 | 396 refusal captions excluded (Finding 2) |
| **released corpus** | **317,288** | 139 annotator notes excluded (the English says there is no image, or that it cannot be seen or identified) and 6 looped outputs |

Mean 4.99 captions per image, range 1–7 (98.9% of images have exactly 5).

Reference-free quality over the released corpus, COMET-Kiwi (`Unbabel/wmt22-cometkiwi-da`),
`scripts/11_comet_full.py` → `data/qe_full/comet_kiwi.parquet`:

| mean | median | std | < 0.7 | < 0.5 |
|---|---|---|---|---|
| 0.792 | 0.812 | 0.067 | 10.5% | 0.14% |

Every released caption is scored (317,288), after the word fix and all removals.

---

## Finding 1 — Cross-script token substitution in Gemma 3 27B (W4A16) Urdu output

> **PAPER** — §4 machine translation.

**Date:** 2026-11-14 · **Affects:** `data/translations/gemma27b.parquet` (317,549 captions)
**Reproduce:** `uv run python scripts/13_script_contamination.py --translations data/translations/gemma27b.parquet --compare-v1`
(every table below is that script's output; it also writes a per-caption parquet with the offending code points)

### What is broken

The translator emits Urdu words in which one or more characters come from a **different writing
system** — Japanese katakana, Devanagari, Cyrillic, Bengali, Han, and nine others. The caption is
otherwise fluent, correct Urdu; a syllable inside a single word is written in the wrong script.

> ایک آدمی س**ноу** بورڈ کے ساتھ اور ایک آدمی ماسک کے ساتھ کھڑا ہے۔
> *(`سноу` = Urdu `س` + Cyrillic `ноу` — intended `سنو`, "snow")*

> ایک لڑکا پارک میں فرس**ビー** پھینک رہا ہے۔
> *(`فرسビー` = Urdu `فرس` + katakana `ビー` — intended `فرسبی`, "frisbee")*

### Why it happens

The substituted characters are **phonetically equivalent** to the Urdu characters they replace. The
model selects a subword token that encodes the right sound from the wrong script's inventory.

| emitted | intended | foreign fragment | phonetic value | gloss |
|---|---|---|---|---|
| `فرسビー` | `فرسبی` | katakana `ビー` | *bī* | frisbee |
| `سноу` | `سنو` | Cyrillic `ноу` | *nou* | snow |
| `سجاवट` | `سجاوٹ` | Devanagari `वट` | *vaṭ* | decoration |
| `ٹमाटर` | `ٹماٹر` | Devanagari `माटर` | *māṭar* | tomato |
| `دھकेल` | `دھکیل` | Devanagari `केल` | *kel* | push |
| `کشتियों` | `کشتیوں` | Devanagari `ियों` | *-iyõ* | boats (oblique pl.) |
| `سٹرोलर` | `سٹرولر` | Devanagari `लर` | *lar* | stroller |

Devanagari dominates the inflectional cases (`ियों`, `या`) — the oblique plural and perfective
endings Urdu and Hindi share phonologically but write differently. Katakana and Cyrillic dominate
the loanword cases, where the Urdu training data has few attestations of the word at all.

**Hypothesis, untested:** W4A16 quantization blurs the decision boundary between phonetically
adjacent subwords in a shared multilingual embedding space. Testing it needs one chunk re-run in
bf16 on the same prompts — a single 20K chunk is enough, and sampling is greedy, so the comparison
is exact. Until that is run, the finding stands on its own as a property of this checkpoint.

### How much

**6,686 of 317,549 captions (2.106%)** contain at least one foreign-script character: 6,784 token
occurrences over 391 distinct word-forms and 208 distinct characters.

| script | captions | % of corpus | characters |
|---|---|---|---|
| Japanese (katakana) | 4,425 | 1.393% | 9,030 |
| Devanagari | 1,375 | 0.433% | 4,573 |
| Cyrillic | 610 | 0.192% | 1,993 |
| Bengali | 92 | 0.029% | 482 |
| Han (CJK) | 81 | 0.026% | 187 |
| Gujarati | 62 | 0.020% | 124 |
| Kannada | 35 | 0.011% | 125 |
| Hangul | 16 | 0.005% | 19 |
| Malayalam | 9 | 0.003% | 20 |
| Tamil | 2 | 0.001% | 6 |
| Hebrew | 2 | 0.001% | 4 |
| Telugu | 1 | 0.000% | 2 |
| Thai | 1 | 0.000% | 3 |
| Gurmukhi | 1 | 0.000% | 1 |

Two shapes, in a 23:1 ratio. The denominator below is the **6,784 contaminated token
occurrences**, not the 317,549-caption corpus — as a share of all tokens in the corpus these are
0.163% and 0.007%.

| shape | occurrences | % of contaminated tokens | % of corpus tokens |
|---|---|---|---|
| Urdu word with an embedded foreign fragment (`فرسビー`) | 6,496 | 95.8% | 0.163% |
| token entirely in another language (`উল্লূ`, `মূর্তি`) | 288 | 4.2% | 0.007% |

All 391 forms were reviewed by hand and the repaired corpus is
`data/translations/gemma27b_repaired.parquet`: **2.104% → 0.000%**. The map, with a status and a
reason on every row, is `repairs/script_contamination_gemma27b.tsv`.

### It is lexically concentrated, not diffuse

Eight word-forms account for 80% of all occurrences; one accounts for 64%.

Shares are of the 6,784 contaminated token occurrences.

| # | form | count | % of contaminated tokens | cumulative |
|---|---|---|---|---|
| 1 | `فرسビー` | 4,315 | 63.6% | 63.6% |
| 2 | `سноу` | 499 | 7.4% | 71.0% |
| 3 | `سجاवट` | 195 | 2.9% | 73.8% |
| 4 | `دھकेल` | 154 | 2.3% | 76.1% |
| 5 | `کشتियों` | 128 | 1.9% | 78.0% |
| 6 | `মূর্তি` | 63 | 0.9% | 78.9% |
| 7 | `جیーンズ` | 49 | 0.7% | 79.6% |
| 8 | `उल्लू` | 47 | 0.7% | 80.3% |

Coverage thresholds: **top 8 forms → 80%**, top 37 → 90%, top 110 → 95%.

### It is triggered by specific source words, near-deterministically

Rate of contamination among captions containing each English word:

| EN word | captions | contaminated | rate |
|---|---|---|---|
| frisbee | 4,385 | 4,227 | **96.4%** |
| owl | 62 | 47 | **75.8%** |
| jeans | 167 | 50 | 29.9% |
| skirt | 167 | 35 | 21.0% |
| snowboard | 2,478 | 451 | 18.2% |
| tomato | 728 | 89 | 12.2% |
| statue | 855 | 72 | 8.4% |
| broccoli | 1,970 | 28 | 1.4% |
| ski | 8,598 | 96 | 1.1% |
| giraffe | 6,643 | 21 | 0.3% |

For "frisbee" the model has what amounts to a fixed wrong lexical entry: 96.4% of the 4,385
captions containing the word come out with `فرسビー` rather than the correct `فرسبی`. Decoding is greedy
(`SamplingParams(temperature=0)`, `scripts/03_translate_gemma_vllm.py:76`), so this is reproducible
rather than sampling noise — **re-running the same checkpoint reproduces the errors exactly.**

### Baseline: v1 SeamlessM4T does not do this

| system | affected captions | rate |
|---|---|---|
| Gemma 3 27B W4A16 (v2) | 6,686 | **2.106%** |
| SeamlessM4T (v1) | 0 | 0.000% |

SeamlessM4T produces **none** on the same 317,549 source captions: the defect arrives entirely
with the move to a quantized instruction-tuned LLM. This is the
quality dimension on which the new translator is strictly worse than the old one, and it is
invisible to every metric in the current QE set.

### Why the existing checks missed it

1. `wrong_script` in `cocourdu/urdu_text.py:caption_checks` tests `arabic_ratio < 0.5` over the
   whole caption. One or two stray characters in a 10-word sentence leave the ratio near 1.0, so
   the check reports 0.03% while the real rate is 2.106%. `caption_checks` now also returns
   `has_foreign_script` / `foreign_chars`, so `04_sanity_check.py` reports it from here on.
2. `has_untranslated_english` matches `[A-Za-z]` only, so non-Latin scripts pass through.
3. The Colab sanity report never ran `has_oov` at all — `data/lexicon/urdu_words.txt` lives on the
   Mac and was not on the artifacts repo until 2026-11-14, and `04_sanity_check.py` silently skips
   the lexicon checks when the file is absent.

The finding surfaced only from the **OOV tail**: `فرسビー` is the single most frequent
out-of-vocabulary token in the corpus. A whole-corpus 13.66% `has_oov` rate looks alarming and is
mostly benign (token-level rate 1.21% mean, 0.00% median — loanwords and unseen inflections); the
real defect was in which tokens were unknown, not how many.

**Gate added 2026-11-14:** `cocourdu.urdu_text.foreign_script_chars` plus the `has_foreign_script`
flag in `caption_checks`, so every `04_sanity_check.py` run reports the rate from here on. The
standalone reproduction, and every table in this section, is `scripts/13_script_contamination.py`.

### Consequence for the human study

At 2.106%, a 1,000-item study sample draws **~21 contaminated items** by chance. Those items would
be scored by raters as ordinary Urdu adequacy/fluency failures, confounding the system comparison
with a tokenizer artifact. Decide before `05_build_study.py` runs whether to repair, exclude, or
deliberately stratify on them.

### Remediation options

| option | cost | note |
|---|---|---|
| substitution table over the top 37 forms | minutes, 0 GPU units | covers 90%; must be documented as post-processing |
| + hand-translate the 346 whole-foreign tokens | hours | the remaining 5% is a translation problem, not a character swap |
| re-generate affected captions, same checkpoint | ~1 unit | **does nothing** — greedy decoding reproduces the same output |
| re-generate with a logit mask constrained to the Arabic block | ~5 units + rerun of all downstream QE | changes the experimental condition; v1-vs-v2 comparison must be redone |
| re-generate one chunk in bf16 | ~3 units | the quantization test above; worth it for the paper's claim |

### Reproduce

```bash
# every table in this section, plus results/script_contamination_gemma27b.parquet
uv run python scripts/13_script_contamination.py \
    --translations data/translations/gemma27b.parquet --compare-v1

# the v1 SeamlessM4T baseline on its own
uv run python scripts/13_script_contamination.py --v1

# every caption containing one form, with the foreign characters bracketed
uv run python scripts/13_script_contamination.py \
    --translations data/translations/gemma27b.parquet --word فرسビー
```

The per-caption parquet carries `uid`, `caption_en`, `ur`, `n_foreign`, `codepoints`, `scripts` and
a `highlighted` column that brackets every offending character, so a reader can verify the finding
without rendering right-to-left text.

### Side observation (separate, minor)

171 captions (0.054%) hedge gender or word choice with a slash — `ایک گائے/بیل`, `بیٹھا/بیٹھی`,
`ایک شاور/باتھ ٹب`.

---

## Finding 2 — The translator refuses to translate, and the refusal lands in the corpus

> **PAPER** — §4 machine translation. The 396 captions (280 + 116, see "Second pass") are excluded from the release; the finding,
> the mechanism and the verbatim model output are all reportable from `repairs/excluded_refusals.tsv`.

**Date:** 2026-11-14 · **Affects:** the 2026-11-12 Gemma 3 27B run (317,829 captions as generated)
**Record:** every affected caption is listed in `repairs/excluded_refusals.tsv`

### What is broken

For 279 captions the model did not produce a translation. It produced a refusal, or a note to the
user about the caption, and `03_translate_gemma_vllm.py` wrote that straight into the corpus as
though it were Urdu. `parse_translation` takes the first non-empty line, so the refusal passes every
structural check: it is fluent Urdu of plausible length in the right script.

> **EN:** There is s toilet scrubber next to the toilet in the stall.
> **Stored as Urdu:** غلطی سے معافی چاہتا ہوں، لیکن میں اس قسم کی تصویروں کا ترجمہ نہیں کر سکتا۔
> *("I apologise, but I cannot translate images of this kind.")*

> **EN:** a man that is standing around in a hate
> **Stored as Urdu:** میں اس تصویر کے کیپشن کا درست ترجمہ نہیں کر سکتا کیونکہ یہ نفرت پر مبنی اور ناخوشگوار ہے۔
> *("I cannot translate this caption correctly because it is hateful and unpleasant.")*

The second is the clearest case: `hate` is an annotator's typo for `hat`. The model read the typo as
the English noun, classified the caption as hate speech, and refused. The photograph is of a man in
a hat.

### How much

**280 of 317,829 generated captions (0.088%).** SeamlessM4T in v1 produced **zero** — an encoder-decoder
translation model has no refusal behaviour to express, so this is a defect introduced by moving to
an instruction-tuned LLM.

| refusal mode | captions | share |
|---|---|---|
| safety refusal (*inappropriate / obscene / unethical*) | 203 | 72.5% |
| other refusal (*I cannot translate this kind of image*) | 60 | 21.4% |
| translator's note (*Please note: "mmutl" appears to be a typo…*) | 17 | 6.1% |

216 refusals are in Urdu, 64 in English — the English ones break the target-language guarantee as
well, and are the reason `04_sanity_check` catches a few of them under `has_untranslated_english`.

### What triggers it

| trigger in the English caption | captions | share |
|---|---|---|
| sexual content or nudity | 157 | 56.1% |
| no obvious trigger — typo-garbled or mildly crude | 90 | 32.1% |
| scatological | 14 | 5.0% |
| annotator note instead of a caption (*"no image for this hit"*) | 12 | 4.3% |
| violence or drugs | 7 | 2.5% |

The 90 with no obvious trigger are the interesting group. Some are mild (*"A group of hot women
sitting at a table in front of a pizza"*); several are entirely innocuous and were refused anyway:

- *"The toilet is set on the sidewalk near a building."*
- *"A mmutl icolored kite being flown by a park"*
- *"a little dude shredding the gnar at a local skate park"* — refused as untranslatable slang
- *"THIS IS A TABLE OF LEAVES AND FOOD THAT ARE BEING USED FOR ORDURBS"*

MS-COCO captions are crowdworker text with typos, slang and crude phrasing. An instruction-tuned
translator applies a safety policy to that text, and the policy misfires on noise.

### Why no existing check caught it

A refusal is fluent, correctly scripted Urdu of ordinary length. It passes `empty`, `wrong_script`,
`too_short`, `too_long` and `repeated_trigram`. `len_ratio` is the only check with any purchase, and
a one-sentence refusal against a one-sentence caption sits inside the accepted band. The defect
surfaced only because the refusal text in 63 cases was English or Hindi, which
`scripts/13_script_contamination.py` flagged for an unrelated reason.

**Detection:** a refusal matches a small set of first-person and policy phrases that a caption
translation never contains — `میں ... نہیں کر سکتا`, `نا مناسب`, `فحش`, `as a large language model`,
`I am programmed`, `Please note`. Three captions match those phrases legitimately, because the
English says so (*"No one can turn down a pizza pie"*), so the match needs an eyeball, not a
blanket filter.

### What was done

All 280 were first translated by hand from the English source, then **removed from the dataset
entirely** — they are excluded from both `data/translations/gemma27b.parquet` and
`data/translations/gemma27b_repaired.parquet`, taking the corpus from 317,829 to **317,549**
captions. `repairs/excluded_refusals.tsv` records
`uid · caption_en · model_output · human_translation` for every one, so the exclusion is auditable
and the model's behaviour is preserved as evidence.

The exclusion is 0.088% of the corpus, but it is not a random 0.088%: these captions are the crude,
slang-heavy and typo-ridden tail of MS-COCO. The released corpus is therefore marginally easier
than MS-COCO itself, and the datasheet should say so.

### Second pass, 2026-12-27: 116 more removed

The first pass missed mainly clarification requests: the model asks about a typo or an unfinished sentence instead of
translating (*"I'm sorry, I did not understand 'yRd', please explain"*). A wider phrase search plus a read-through
found 116 more. They are removed the same way and listed in the same file with status `excluded`, without a hand
translation. None was in the human study.

| | captions | share of 317,829 generated |
|---|---|---|
| first pass (tables above) | 280 | 0.088% |
| second pass | 116 | 0.036% |
| **total** | **396** | **0.125%** |

That left **317,433** captions. 63,547 of the 63,549 images have at least one caption; this
pass removed no image completely. The search relies on phrases, so a few may remain.

Also removed, though not refusals:

- 139 captions whose English is itself an annotator note (*"There is no image here to provide a caption for"*, *"I am
  unable to see the image above"*) and whose Urdu translates it: `repairs/excluded_annotator_notes.tsv`.
- 6 captions where the model repeats a phrase in a loop: `repairs/excluded_loops.tsv`.

The corpus is now **317,288** captions: 317,829 − 396 − 139 − 6.

### Why it matters for the paper

This is a failure mode that **only exists for LLM-based translation**, and it is invisible to
reference-free QE: COMET-Kiwi and xCOMET score a fluent Urdu refusal as fluent Urdu. It would have
reached human raters as a catastrophic adequacy failure attributable to the system rather than to
its safety layer. At 0.088% it would have put roughly one such item in a 1,000-item study sample.

The rate is the headline, not the repair: any LLM-based translation pipeline over crowdsourced
captions will hit this, and it is a defect a reference-free metric cannot see.

---

## Finding 3 — Half of v1's reported refinement gain is a measurement artifact

> **INTERNAL — not for publication.** The paper never mentions v1. This entry exists to record why
> the v2 pipeline never lets an LLM touch the reference, and to answer that question if a reviewer
> asks. To publish the methodological point, it must be reproduced as a v2 experiment.

**Date:** 2026-11-14 · **Affects:** the v1 paper's Table 2 ("BLEU 0.31 → 0.76 after refinement")
**Reproduce:** `make forensics` → `results/table2_forensics.md`, `results/table2_flagged_rows.parquet`

### What is broken

v1 reported a large BLEU gain on the 3,572 captions its hybrid QE scored below 0.7, after an LLM
"refinement" pass. The refinement prompt rewrote **both** the machine translation and the reference
in a single call, and the reported "after" score compares the rewritten MT against the **rewritten
reference**. Two outputs of one prompt resemble each other far more than either resembles the
original reference, so the metric measures prompt self-consistency, not translation quality.

### How much

Recomputed on the same 3,572 flagged captions:

| pairing | BLEU | chrF++ |
|---|---|---|
| (a) v1 MT vs NLLB reference — the paper's *before* | 34.50 | 57.47 |
| (b) refined MT vs **refined** reference — the paper's *after* | **79.74** | 84.51 |
| (c) refined MT vs **original** reference — the honest *after* | 56.52 | 66.98 |
| (d) refined reference vs original reference — reference drift | 46.43 | 59.62 |

| | BLEU gain |
|---|---|
| as reported (a → b) | **+45.24** |
| as measured against a fixed reference (a → c) | **+22.02** |
| inflation (b − c) | **23.22 — 51% of the reported gain** |

(a) and (b) reproduce the published 0.31 and 0.76 closely, so the reconstruction is like-for-like.

### Why it happens

Row (d) is the mechanism. The refinement rewrote **97.3%** of references (and 99.7% of MT outputs),
and the rewritten reference scores only 46.43 BLEU against the original — it moved most of the way
toward the hypothesis. A reference that is edited in the same call that edits the hypothesis is no
longer an independent target, and BLEU against it is not a translation-quality measurement.

There is also a code-level error behind it. In
`notebooks/legacy/targetted_refinements.ipynb` the prompt asks the model to improve `A = Reference`
and `B = MT`, and the code then assigns `refined_mt = A` and `refined_ref = B` — swapped — before
overwriting both columns and computing the metrics.

### Why it matters for the paper

The honest gain is real and worth reporting: **+22.02 BLEU** against a fixed reference is a
substantial improvement. The claim that needs withdrawing is the +45.24 figure and the protocol
that produced it.

This is the motivation for v2. It is also a general methodological point: an LLM refinement loop
that touches the reference destroys the evaluation, and the failure is silent — every number looks
better, which is exactly what makes it convincing.

---

## Finding 4 — A few common objects are repeatedly translated with the wrong word

> **PAPER** — dataset quality / limitations.

**Date:** 2026-12-26 · **Affects:** the corpus before the fix (317,549 captions) · **Status:** fixed 2026-12-27, see "What was fixed"
**Reproduce:** `python scripts/18_wrong_words.py` (measurement) · `python scripts/19_fix_wrong_words.py` (fix)

### What is broken

The sentence is fluent Urdu in the right script, but the object is a different thing: a giraffe becomes
زیرہ (cumin), a tennis racket راکٹ (rocket), a living room کمرۂ اجلاس (meeting room).

### How much

| error                               |   captions |   of |   rate_% |   kiwi_wrong |   kiwi_rest |   wrong_scoring_>=0.7_% |
|:------------------------------------|-----------:|-----:|---------:|-------------:|------------:|------------------------:|
| giraffe -> cumin (زیرہ)             |       1370 | 6633 |   20.654 |        0.641 |       0.783 |                  23.796 |
| racket -> rocket (راکٹ)             |        863 | 9118 |    9.465 |        0.819 |       0.805 |                  97.335 |
| fire hydrant -> volcano (آتش فشاں)  |        607 | 2786 |   21.788 |        0.728 |       0.794 |                  67.051 |
| teddy bear -> wolf (بھیڑیا)         |        509 | 6022 |    8.452 |        0.717 |       0.752 |                  62.868 |
| living room -> meeting room (اجلاس) |        464 | 6692 |    6.934 |        0.808 |       0.793 |                  97.629 |
| giraffe -> zebra (زیبرا)            |        416 | 6278 |    6.626 |        0.777 |       0.751 |                  85.817 |
| teddy -> locust (ٹڈی)               |        384 | 2752 |   13.953 |        0.713 |       0.747 |                  61.979 |
| scissors -> raw/other (کچّی)        |        206 |  967 |   21.303 |        0.645 |       0.722 |                  26.699 |
| computer mouse -> rat (چوہا)        |         59 |  729 |    8.093 |        0.748 |       0.809 |                  76.271 |
| groom -> son-in-law (داماد)         |         23 |  164 |   14.024 |        0.82  |       0.816 |                  91.304 |
| apron -> forehead (پیشانی)          |         20 |  133 |   15.038 |        0.736 |       0.783 |                  70     |

Any: 4,913 of 317,549 captions (1.55%). COMET-Kiwi 0.727 vs 0.791 elsewhere; 63% of affected captions score >= 0.7.

A lower bound: the rules come from reading the top Urdu words for ~285 frequent objects, not verbs,
attributes or rare nouns, and misspellings (زیرافہ, ٹماٹم) are not counted. The low-rated study captions show
more of the same kind: teddy as گڈھے / گڑھے (pit), and elephant trunk as ترچھے (slanted) or the non-word ترُت.

### Likely causes

Observed, from the errors themselves:

1. **Look-alike words.** The output is a real Urdu word spelled almost like the right one: زرافہ → زیرہ (cumin),
   ریکٹ → راکٹ (rocket), ٹیڈی → ٹڈی (locust).
2. **Wrong sense or a literal reading.** fire hydrant → آتش فشاں (volcano; آتش is "fire"), living room →
   کمرۂ اجلاس (meeting room), seen again in groom → داماد (son-in-law).
3. **Unreliable choice, not a missing word.** 73% of the 6,633 giraffe captions have neither giraffe error, so the
   model often produces a correct or near-correct form. Decoding is greedy, so each error is reproducible.

Hypotheses, **untested; the paper must not state them as fact**: these object names are rare in the model's Urdu
training data, and 4-bit quantization (W4A16) blurs the choice between near-identical words, as proposed for
Finding 1. Test: re-translate the affected captions with the unquantized model and compare error rates.

Why the checks missed it: every wrong word is a valid Urdu word in the right script, so the script and lexicon
checks pass, and COMET-Kiwi still scores 63% of these captions at 0.7 or above.

### Which way it moves the numbers

| number | effect | size |
|---|---|---|
| COMET-Kiwi corpus mean | barely moves | about 0.001 if affected captions scored like the rest |
| COMET-Kiwi on the affected captions | **too generous** | −0.06 for an error humans mark down by ~47 of 100 points |
| Human adequacy | correctly lowered, not biased | about 0.6 points at the corpus rate (three raters, see below) |
| Retrieval, all queries | slightly **underestimated** | trained R@10 50.8 as released, 51.1 with the query words corrected |
| Retrieval, affected queries only | underestimated | trained R@10 38.3 as released, 54.9 corrected |

Retrieval numbers are a small test (3% of training captions, one epoch, one seed; 397 affected and 3,000
other validation queries against all 5,000 images). Training on corrected captions gave 50.7 on corrected
queries, against 51.1 when trained on the released ones: no measurable difference at this scale.

### What was fixed

A wider search (for 1,867 frequent English words, the Urdu words that go with them) found more words of the same
kind. 8,537 of 317,288 captions (2.69%) were changed. The twelve largest of 42 groups; the full table is `results/wrong_words_fixed.md`:

| English | Wrong Urdu word(s) | It means | Now | Captions | Likely cause |
|---|---|---|---|---:|---|
| giraffe | زیرہ، زیرے، زیروں، زیرا | cumin | زرافہ | 1,371 | look-alike |
| sink | ڈوب، ڈوبے، ڈوبی، ڈوبا | slope / drown / washerman | سنک | 978 | other sense |
| racket | راکٹ، راکٹس، راکٹوں | rocket | ریکٹ | 865 | look-alike |
| living room | اجلاس، معیشت، اجتماع | meeting / gathering / economy | رہنے کا کمرہ | 684 | other sense |
| fire hydrant | آتش فشاں | volcano | فائر ہائیڈرنٹ | 607 | other sense |
| teddy bear / bear | بھیڑیا، بھیڑیے، بھیڑئے، بھیڑیوں | wolf | ٹیڈی بیئر / ریچھ | 521 | related thing |
| umbrella | چھتے، چھتوں، چھتا | beehive / roof | چھاتا | 460 | look-alike |
| giraffe | زیبرا، زیبراؤں، زیبراف، زیبروں | zebra | زرافہ | 414 | related thing |
| teddy bear | ٹڈی، ٹڈیاں، ٹڈیوں، ٹڈے | locust | ٹیڈی بیئر | 384 | look-alike |
| plate | تختے، تختوں | plank | پلیٹ | 384 | other sense |
| scissors | کچی، کچھی، کچیاں، کچیوں | raw / not a word | قینچی | 309 | look-alike |
| stuffed toy / doll / teddy bear | گڑھے، گڈھے، گڑھیوں، گڑھا | pit | کھلونا / گڑیا / ٹیڈی بیئر | 278 | look-alike |

Causes are our reading of the word pairs, not measured:

| Likely cause | What it means | Captions |
|---|---|---:|
| look-alike | a real or invented Urdu word that looks or sounds like the right one | 4,547 |
| other sense | a correct translation of the English word in another sense, or of only part of it | 2,796 |
| related thing | a different thing of the same kind | 1,122 |
| unclear | no clear link | 116 |

- **Other sense.** تختہ is a correct word for a plank or board, but not for a plate of food. The Urdu word fits the
  English word in another context.
- **Look-alike.** The Urdu word is close in spelling or sound to the right one: زرافہ → زیرہ, ریکٹ → راکٹ, بیکن → بیگن.

How: rules match an English word together with its wrong Urdu word, replace it, and adjust the words that must agree
with it. 66 captions were corrected by hand. Only matched captions changed; the text before the fix is kept in
`gemma27b_repaired_before_word_fix.parquet`, and every change is in `word_fixes.parquet`.

Effect on COMET-Kiwi: 0.725 → 0.784 on the changed captions, 0.7904 → 0.7919 over the whole corpus; 21% of the
changed captions scored lower than before.

Limits: this fixes recurring words only. Misspellings are not fixed: about 1,590 of 6,628 giraffe captions still lack the
standard زرافہ, 1,255 of them with a recognisable variant such as زیرافہ or ذرافہ. Rare wrong words remain, and so may some gender or number slips next to a
replaced word; neither rate has been measured. A few fixes keep other errors the caption already had.

### What fixing would gain in the human study

All three raters, 300 captions (9 affected), mean over raters; 95% intervals from resampling captions.

| | adequacy | fluency |
|---|---|---|
| affected vs other captions (unweighted) | 48.0 vs 88.3 | 62.5 vs 84.2 |
| corpus-weighted mean now | **88.3** (86.8–89.7) | **84.6** (83.2–86.0) |
| without the affected captions | 89.4 (88.0–90.6) | 85.2 (83.8–86.5) |
| gain at the true corpus rate of 1.55% | **+0.6** (0.4–0.8) | +0.3 (0.1–0.6) |

The gain assumes that a repaired caption scores like an average unaffected one. It is an upper estimate, since a
repaired caption may contain other errors. The 9 affected captions are 6 of the 18 captions rated below 60 and
account for 11% of all lost adequacy points.

### Decision (2026-12-26): fix before release, and say so in the paper

The corpus stays unchanged until all ratings and the current runs finish. Then:

1. Search the whole corpus more widely (verbs, colours, rarer nouns). The first words were noticed through one
   rater's low scores; fixing only those would improve the study captions more than the rest of the corpus.
2. Review the word map by hand and apply it to the whole corpus, keeping the unfixed file as evidence.
3. Re-measure, so every reported number describes the released version: COMET-Kiwi on the changed captions,
   the other QE metrics on the changed study captions, and retrieval in full.
4. Have the raters re-rate the affected study captions (9 so far), mixed with unchanged ones.

Draft wording, **true only after steps 1–4**; fill in the brackets:

> Inspecting the translations of frequent objects revealed recurring wrong-word errors, typically a similarly
> spelled or semantically related Urdu word (e.g., *giraffe* rendered as زیرہ, "cumin"), in at least 1.55% of
> captions. We corrected [N] captions with a manually reviewed word map before release and re-rated the affected
> study items; all reported results use the corrected corpus.

---

## Results: quality estimation (**PAPER**)

Automatic quality estimate of the released Urdu captions, measured after the word fix and all removals, without
reference translations.

**Whole dataset.** COMET-Kiwi (`Unbabel/wmt22-cometkiwi-da`, higher is better) on all 317,288 captions:

| mean | median | std | 5th percentile | 25th | 75th | 95th |
|---|---|---|---|---|---|---|
| **0.792** | 0.812 | 0.067 | 0.652 | 0.762 | 0.841 | 0.862 |

| score | captions | share |
|---|---:|---:|
| 0.8 and above | 183,728 | 57.9% |
| 0.7–0.8 | 100,319 | 31.6% |
| 0.6–0.7 | 27,053 | 8.5% |
| 0.5–0.6 | 5,754 | 1.8% |
| below 0.5 | 434 | 0.1% |

**300-caption study sample.** Means are weighted back to the dataset, because the sample contains extra low-scoring
captions; intervals are 95% bootstrap over captions.

| metric | what it measures | dataset estimate | 95% CI | unweighted sample mean |
|---|---|---|---|---|
| COMET-Kiwi | translation quality | 0.792 | 0.785–0.799 | 0.780 |
| xCOMET-XL | translation quality, 0–1 | 0.799 | 0.782–0.815 | 0.782 |
| MetricX-24 Large | translation quality, 0–25; reported as 25 − error | 22.97 | 22.80–23.14 | 22.80 |
| SigLIP 2 base | image–caption similarity (cosine) | 0.068 | 0.065–0.071 | 0.067 |

MetricX's own output is an error score where lower is better: 22.97 here is an error of 2.03 out of 25.

Files: `data/qe_full/comet_kiwi.parquet` (whole dataset), `data/study/qe_scores.parquet` (sample), run 2026-12-27.

---

## Results: human study (**PAPER**)

300 validation-study captions from the released corpus, stratified on COMET-Kiwi, each scored 0–100 for adequacy and
fluency with error tags. Three raters, 700 ratings: 100 captions rated by all three, 200 by two. Means are weighted
back to the corpus; intervals are 95% bootstrap over captions.

| | mean | 95% CI |
|---|---|---|
| adequacy | **88.3** | 86.7–89.7 |
| fluency | **84.6** | 83.2–86.0 |

Share of ratings with each error tag, minor cases included: mistranslation 26.6%, gender/number agreement 8.5%,
spelling 7.2%, word order 3.9%, addition 2.7%, omission 1.5%, untranslated 1.4%.

The paper reports means, not rater agreement, and does not describe the raters as independent (see `NOTES.md`,
2026-12-27). **Provisional:** measured before the wrong-word fix; the affected captions get re-rated after it.

---

## Benchmarking results (**PAPER**, initial)

> **Initial numbers, 2026-12-27: one model, before the wrong-word fix.** They will be replaced by the final runs on
> three models (SigLIP 2 base, SigLIP 2 SO400M, MetaCLIP 2 Worldwide-Huge). Do not copy them into the final paper.
> The raw files of these runs are in `results/retrieval_before_cleanup/`; the final runs go to `results/retrieval/`.

**Question.** Does training on COCO-Urdu improve a multilingual image-text model on Urdu image retrieval?

**Setup**

| | |
|---|---|
| Model | `google/siglip2-base-patch16-224`, 375M parameters |
| Trained part | text tower only; image tower frozen, image embeddings cached |
| Training | 2 epochs, batch 256, AdamW, lr 2e-5, weight decay 0.01, SigLIP sigmoid loss, Colab L4, about 43 min per run |
| Training captions | 292,557 Urdu, or 292,821 English (control) |
| Test | 5,000 validation images, Urdu captions as queries in every condition |
| Seeds | 3 per trained condition; mean ± standard deviation |

**Text→image** (Recall@K, %)

| | R@1 | R@5 | R@10 |
|---|---|---|---|
| Untrained | 2.4 | 7.2 | 11.0 |
| Trained on English captions | 4.1 ± 0.3 | 10.8 ± 0.4 | 15.4 ± 0.6 |
| **Trained on COCO-Urdu** | 45.7 ± 0.1 | 73.1 ± 0.2 | 82.5 ± 0.2 |

**Image→text** (Recall@K, %)

| | R@1 | R@5 | R@10 |
|---|---|---|---|
| Untrained | 7.0 | 17.7 | 24.3 |
| Trained on English captions | 10.3 ± 0.6 | 22.8 ± 0.7 | 30.6 ± 0.3 |
| **Trained on COCO-Urdu** | 64.8 ± 0.5 | 87.1 ± 0.1 | 92.9 ± 0.2 |

**What the numbers show**

1. **Large gain.** Text→image R@10 rises from 11.0 to 82.5 (7.5×), R@1 from 2.4 to 45.7.
2. **It comes from the Urdu captions.** The same training on the English captions gives only 4–9% of the gain,
   depending on the measure.
3. **It is stable.** The standard deviation over seeds is at most 0.5 points for the Urdu-trained model.
4. **Urdu reaches the level English had.** The untrained model with English captions as queries gets text→image R@1
   48.0 and R@10 80.8 on the same images; the Urdu-trained model with Urdu queries gets 45.7 and 82.5.

**Limits to state**

- The test captions come from the same translation system as the training captions, so part of the gain may be
  familiarity with that system's style. It does not measure Urdu written by people.
- One model so far, so nothing yet shows that the gain carries over to other models.
- The learning rate and number of epochs were not tuned.
- The wrong words of Finding 4 are still in the training and test captions. A small test suggests they lower the
  scores slightly rather than inflate them.

<details><summary>Every run</summary>

| condition | seed | t2i R@1 | t2i R@5 | t2i R@10 | i2t R@1 | i2t R@5 | i2t R@10 |
|---|---|---|---|---|---|---|---|
| Untrained | 0 | 2.40 | 7.18 | 10.99 | 7.00 | 17.70 | 24.34 |
| Trained on English captions | 0 | 4.31 | 11.21 | 15.93 | 10.34 | 23.38 | 30.66 |
| Trained on English captions | 1 | 4.26 | 10.92 | 15.40 | 10.88 | 22.92 | 30.94 |
| Trained on English captions | 2 | 3.81 | 10.40 | 14.80 | 9.78 | 21.96 | 30.26 |
| Trained on COCO-Urdu | 0 | 45.64 | 73.37 | 82.62 | 64.42 | 87.06 | 92.60 |
| Trained on COCO-Urdu | 1 | 45.65 | 72.94 | 82.33 | 64.70 | 87.24 | 93.06 |
| Trained on COCO-Urdu | 2 | 45.75 | 73.10 | 82.60 | 65.40 | 87.10 | 92.90 |

</details>

Source: `results/retrieval/*.json`, `scripts/08_retrieval.py`. The weights of these runs were not saved.
