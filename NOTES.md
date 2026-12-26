# Working notes (v2)

## Findings from the v1 code (2026-10-08)
- **Table 2 is circular and swapped.** `targetted_refinements.ipynb` prompts Qwen2.5-14B to improve *both* A=NLLB reference and B=MT in one call, then stores `refined_mt = A` and `refined_ref = B` (swapped) and overwrites both `translated_captions` and `references`. `benchmarking.ipynb` then scores `translated_captions` vs `references` on the refined dataset, i.e. one LLM output against another from the same prompt. `scripts/01_table2_forensics.py` recomputes the honest numbers.
- **Counts.** Public release `urdu-translated-coco-captions-subset`: 58,549 train + 5,000 validation = **63,549 images**; per-caption table: 292,907 + 25,014 = **317,921 captions**. Paper says 59K/319K → fix to 63.5K images (58.5K train) / 318K captions.
- v1 systems: translation `facebook/seamless-m4t-v2-large` (greedy, max 500 tokens); references `NLLB-200-3.3B`; QE = `Unbabel/wmt22-cometkiwi-da` (thr 0.7) + BERTScore F1 on Seamless ur→en back-translation (thr **0.8** in code, 0.9 in paper) + open_clip ViT-B-32 laion2b relative score (thr 0.7); hybrid = 0.4/0.4/0.2 weighted mean.
- Refined outputs contain non-words (`low_scoring_validation.json`: "ایلیف", "ابزار"). Refinement is retired in v2 in favour of QE-selection across systems.
- Image bytes are embedded in the HF per-image dataset, so embeddings can be computed without downloading COCO.

## Decisions
- Keep the 63.5K-image stratified subset (budget); state GPU-hour cost of the full set as a limitation.
- One shared prompt for all LLM translators (`cocourdu/prompts.py`), temperature 0.
- **(2026-11-15) Human study is validation, not scoring.** The paper reports individual QE metrics
  as absolute corpus statistics; the study exists to license them, so the fitted composite is
  dropped — remove `fit_weights` from `07_analyze_ratings.py` and the `0.4/0.4/0.2` comparison with
  it. Nothing downstream consumes a composite now that `09_qe_select` is gone.
  Keep: metric↔human correlation, adequacy/fluency means with item-level bootstrap CIs,
  Krippendorff α / ICC on the core, and error-type rates.
  Size: `--n 300 --core 100`, 2–3 raters, gemma27b only ≈ **700 ratings**, ~1 h per rater
  (was 995 items / ~2,290 ratings). 300 items gives a Spearman CI of about ±0.10 — enough to show a
  metric tracks human judgement, not enough to rank metrics against each other.
  ≥2 raters per item. (Superseded 2026-12-26: three external raters rate; the author does not.)
- **(2026-12-26) Study means are weighted back to the corpus.** The sample over-draws low COMET-Kiwi
  captions, so a plain mean understates quality. `05` stores a per-item `weight`, `07` reports the
  weighted mean and CI (and the plain `sample_mean` beside it). QE correlations and agreement are unweighted.
- **(2026-12-26) Retrieval and VLM baselines use the released Urdu validation captions**, never v1's.
  They are MT from the same system retrieval trains on, so the paper must state that limitation.
- **(2026-11-14) Refinement stays retired.** Quality is argued from the human study and the
  downstream retrieval experiment, not from a rewrite loop.
- **(2026-11-14) The paper is a dataset paper, not an LLM-vs-NMT comparison.** The human study rates
  **gemma27b only**. Consequences, accepted: `09_qe_select.py` becomes a no-op and is dropped
  (selection needs >=2 systems), with it the `qe_top50` retrieval condition, and the pairwise
  win-rate table in `07_analyze_ratings.py`. Seamless survives **only** as the single contrast row in
  Findings 1-2 showing the defect is LLM-specific — a number already in `captions_v1`, no run needed.
  It is dropped from the human study, from QE-selection and from the retrieval conditions.
- **(2026-11-14) Study items are stratified on gemma27b's own COMET-Kiwi**, not v1's `final_score`.
  v1 scored a different system's output and is not a valid difficulty proxy for this corpus.
  This makes `11_comet_full.py` a prerequisite of `05_build_study.py`, not a later step.

## TODO / pending
- [x] Translation route: Gemma 3 27B on Colab only (no paid APIs)
- [ ] Mac RAM → xCOMET-XL locally or on Colab
- [x] 4-bit gemma-3-27b-it for vLLM: `RedHatAI/gemma-3-27b-it-quantized.w4a16` (compressed-tensors W4A16, 19.7 GB, vllm>=0.8.0, A100-compatible). Rejected `pytorch/gemma-3-27b-it-AWQ-INT4` — H100/SM90-only per its card, needs vLLM nightly.
- [x] Build `data/qe_full/comet_kiwi.parquet` loop — `scripts/11_comet_full.py` (+ `colab/02_comet_full.ipynb`)
