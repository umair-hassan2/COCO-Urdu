"""The v2 translator: offline vLLM on Colab, one run per system in `cocourdu/systems.py` -- chunked
and resumable via HF Hub.

Each chunk of captions -> parquet -> uploaded to a private HF dataset repo under
chunks/<system>/<start>-<end>.parquet. Re-running skips chunks that already exist, so a Colab
disconnect costs nothing. Merge with --merge at the end. Decoding is greedy, so a re-run of the
same checkpoint reproduces its output exactly; one shared prompt for every system (cocourdu/prompts.py).

Colab (model, quantization and GPU floor come from the registry; --model overrides):
  !python -u scripts/03_translate_vllm.py --system qwen3_32b --hf-repo <user>/coco-urdu-v2-chunks --limit 1000 --chunk-size 1000
  !python -u scripts/03_translate_vllm.py --system qwen3_32b --hf-repo <user>/coco-urdu-v2-chunks
  !python -u scripts/03_translate_vllm.py --system qwen3_32b --hf-repo <user>/coco-urdu-v2-chunks --merge
Ablation systems run only the chunks the registry lists (one shared 20K chunk):
  !python -u scripts/03_translate_vllm.py --system gemma12b_bf16 --hf-repo ...

--hf-repo is a private WRITE target for checkpoints; it is never one of the published datasets.
Verify a new checkpoint with the 1K sanity pass + scripts/04_sanity_check.py before the full run.
"""
import argparse
import io
import sys
import time
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cocourdu import DATA
from cocourdu.data import load_captions_v1
from cocourdu.log import Progress, get_logger
from cocourdu.prompts import FEW_SHOT, SYSTEM_PROMPT, parse_translation
from cocourdu.systems import get as get_system


def chunk_name(system, start, end):
    return f"chunks/{system}/{start:07d}-{end:07d}.parquet"


def check_gpu(min_vram_gb, log, force):
    """Refuse to start a run the GPU cannot hold: loading 39 GB of weights into 40 GB fails after
    ten minutes of download, which is paid for in compute units."""
    try:
        import torch
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        name = torch.cuda.get_device_name(0)
    except Exception as e:  # no GPU visible: let vLLM produce its own error
        log.warning(f"could not query the GPU ({type(e).__name__}); skipping the VRAM check")
        return
    log.info(f"GPU: {name}, {total:.0f} GB")
    if total < min_vram_gb:
        msg = f"{name} has {total:.0f} GB; this system needs >= {min_vram_gb} GB (cocourdu/systems.py)"
        if force:
            log.warning(msg + " -- continuing because --force")
        else:
            raise SystemExit(msg + ". Pick a bigger runtime or another system, or pass --force.")


def merge(api, repo, system, log):
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith(f"chunks/{system}/"))
    if not files:
        raise SystemExit(f"no chunks for {system} in {repo}")
    dfs = [pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset")) for f in files]
    df = pd.concat(dfs, ignore_index=True).drop_duplicates("uid")
    out = DATA / "translations"; out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"{system}.parquet", index=False)
    log.info(f"merged {len(files)} chunks -> {len(df):,} rows -> {out / (system + '.parquet')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, help="a key of cocourdu.systems.SYSTEMS")
    ap.add_argument("--model", default=None, help="override the registry checkpoint")
    ap.add_argument("--quantization", default=None, help="override the registry vLLM quantization name")
    ap.add_argument("--hf-repo", required=True, help="private dataset repo for chunk checkpoints")
    ap.add_argument("--chunk-size", type=int, default=20000)
    ap.add_argument("--chunks", type=int, nargs="+", default=None,
                    help="run only these chunk indices (0-based); default: the registry's list, else all")
    ap.add_argument("--limit", type=int, default=None, help="sanity run on the first N captions")
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--force", action="store_true", help="skip the VRAM floor check")
    ap.add_argument("--merge", action="store_true", help="download all chunks and write data/translations/<system>.parquet")
    args = ap.parse_args()

    log = get_logger()
    system = get_system(args.system)
    if system.scope == "baseline":
        raise SystemExit(f"{system.name} is not generated here ({system.note})")
    api = HfApi()
    api.create_repo(args.hf_repo, repo_type="dataset", private=True, exist_ok=True)
    if args.merge:
        merge(api, args.hf_repo, system.name, log); return
    existing = set(api.list_repo_files(args.hf_repo, repo_type="dataset"))

    model = args.model or system.model
    quant = args.quantization or system.quantization
    llm_kwargs = dict(system.extra_llm_kwargs)
    llm_kwargs.setdefault("max_model_len", 1024)
    if args.max_model_len:
        llm_kwargs["max_model_len"] = args.max_model_len
    check_gpu(system.min_vram_gb, log, args.force)

    log.info("importing vllm (~1 min on a cold runtime)")
    from vllm import LLM, SamplingParams
    log.info("loading captions (cached to data/captions_v1.parquet after the first run)")
    caps = load_captions_v1()[["uid", "caption_en"]].drop_duplicates("uid").reset_index(drop=True)
    if args.limit:
        caps = caps.head(args.limit)
    n_chunks = -(-len(caps) // args.chunk_size)
    wanted = args.chunks if args.chunks is not None else (list(system.chunks) if system.chunks else list(range(n_chunks)))
    todo = [i for i in wanted if chunk_name(system.name, i * args.chunk_size, min((i + 1) * args.chunk_size, len(caps))) not in existing]
    log.info(f"{system.name} = {model} ({system.label}); {len(caps):,} captions in {n_chunks} chunks of {args.chunk_size}; "
             f"running {len(todo)} of {len(wanted)} wanted chunks ({len(wanted) - len(todo)} already on the Hub)")
    if not todo:
        log.info("nothing to do; run with --merge"); return

    log.info(f"loading {model} — downloads the weights on a cold runtime, watch the Resources panel")
    t_load = time.time()
    llm = LLM(model=model, quantization=quant, dtype=system.dtype,
              gpu_memory_utilization=args.gpu_memory_utilization, **llm_kwargs)
    tok = llm.get_tokenizer()
    log.info(f"model loaded in {time.time() - t_load:.0f}s")
    sp = SamplingParams(temperature=0, max_tokens=160)

    def build(en):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, *FEW_SHOT, {"role": "user", "content": en}]
        # enable_thinking is read by Qwen3's template and ignored by every other template
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    prog = Progress(sum(min((i + 1) * args.chunk_size, len(caps)) - i * args.chunk_size for i in todo), log, "captions")
    for i in todo:
        start, end = i * args.chunk_size, min((i + 1) * args.chunk_size, len(caps))
        name = chunk_name(system.name, start, end)
        sub = caps.iloc[start:end]
        log.info(f"chunk {i + 1}/{n_chunks}: generating {len(sub):,} captions")
        outs = llm.generate([build(en) for en in sub.caption_en], sp)
        ur = [parse_translation(o.outputs[0].text) for o in outs]
        df = pd.DataFrame({"uid": sub.uid.values, "caption_en": sub.caption_en.values, system.column: ur})
        buf = io.BytesIO(); df.to_parquet(buf, index=False); buf.seek(0)
        api.upload_file(path_or_fileobj=buf, path_in_repo=name, repo_id=args.hf_repo, repo_type="dataset")
        empty = sum(1 for u in ur if not u)
        prog.step(len(df), f"chunk {i + 1}/{n_chunks} uploaded ({empty} empty outputs)")


if __name__ == "__main__":
    main()
