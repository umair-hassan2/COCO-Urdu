"""The translation systems the v2 paper compares, in one place.

Every script that names a system -- the translator, the study builder, QE scoring, retrieval,
the comparison tables -- resolves it here, so a system is added by adding one entry and never by
editing a glob. `seamless` is the v1 NMT output already in `captions_v1.parquet`; the others are
produced by `scripts/03_translate_vllm.py` into `data/translations/<system>.parquet`.

Scope tells the pipeline what a system is for:
  corpus    full 317K-caption run; enters the human study, QE, and retrieval
  ablation  one shared 20K chunk, greedy; only `scripts/17_compare_systems.py` reads it
  baseline  not generated here (v1 Seamless)
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class System:
    name: str                       # id used in file names and the `ur_<name>` column
    label: str                      # how the paper names it
    scope: str                      # corpus | ablation | baseline
    model: str | None = None        # HF checkpoint for vLLM
    quantization: str | None = None  # vLLM quantization name; None = infer from the checkpoint
    dtype: str = "auto"
    min_vram_gb: int = 0            # the translator refuses a smaller GPU unless --force
    chunks: tuple[int, ...] | None = None  # ablation systems run only these chunk indices
    note: str = ""
    extra_llm_kwargs: dict = field(default_factory=dict)

    @property
    def column(self) -> str:
        return f"ur_{self.name}"


SYSTEMS: dict[str, System] = {s.name: s for s in [
    System("seamless", "SeamlessM4T v2 (NMT)", "baseline",
           note="v1 output; column ur_seamless in captions_v1.parquet. No refusals, no cross-script output."),

    # --- corpus-scale LLM translators (A100 40 GB) ---------------------------------------------
    System("gemma27b", "Gemma 3 27B (W4A16)", "corpus",
           model="RedHatAI/gemma-3-27b-it-quantized.w4a16", min_vram_gb=36,
           note="19.7 GB. Done 2026-11-12; repaired corpus is gemma27b_repaired.parquet."),
    System("qwen3_32b", "Qwen3 32B (AWQ)", "corpus",
           model="Qwen/Qwen3-32B-AWQ", min_vram_gb=36,
           note="19.3 GB. Thinking is disabled through the chat template (enable_thinking=False)."),
    System("llama33_70b", "Llama 3.3 70B (W4A16)", "corpus",
           model="RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16", min_vram_gb=70,
           extra_llm_kwargs={"max_model_len": 512, "enforce_eager": True},
           note="39.5 GB of weights: needs an 80 GB GPU (Colab H100). On a 40 GB A100 the KV cache "
                "has ~3 GB left and throughput collapses; use llama31_8b there instead."),
    System("llama31_8b", "Llama 3.1 8B (bf16)", "corpus",
           model="meta-llama/Llama-3.1-8B-Instruct", min_vram_gb=20,
           note="16.1 GB, gated (accept the licence on HF). Same-family fallback when no H100 is offered. "
                "Urdu is not one of Llama 3's eight official languages -- say so in the paper."),

    # --- quantization ablation: same weights, two precisions, one shared chunk -----------------
    System("gemma12b_bf16", "Gemma 3 12B (bf16)", "ablation",
           model="google/gemma-3-12b-it", min_vram_gb=30, chunks=(0,),
           note="24.4 GB, gated. Pair with gemma12b_w4a16 on chunk 0 to test whether cross-script "
                "substitution is quantization-induced (FINDINGS Finding 1, hypothesis)."),
    System("gemma12b_w4a16", "Gemma 3 12B (W4A16)", "ablation",
           model="RedHatAI/gemma-3-12b-it-quantized.w4a16", min_vram_gb=16, chunks=(0,),
           note="10.4 GB. Runs on an L4."),
]}

ABLATION_PAIRS = [("gemma12b_bf16", "gemma12b_w4a16")]


def get(name: str) -> System:
    try:
        return SYSTEMS[name]
    except KeyError:
        raise SystemExit(f"unknown system {name!r}; known: {', '.join(SYSTEMS)}") from None


def by_scope(*scopes: str) -> list[System]:
    return [s for s in SYSTEMS.values() if s.scope in scopes]


def corpus_systems() -> list[str]:
    """Systems that may enter the human study, QE, and retrieval: Seamless plus the corpus-scale LLMs."""
    return [s.name for s in by_scope("baseline", "corpus")]
