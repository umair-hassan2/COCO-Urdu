"""Urdu text->image / image->text retrieval on cached image embeddings, for SigLIP 2 and MetaCLIP 2.

Vision tower is frozen (embeddings cached by 02_embed_images.py); only the text tower is trained, with the
loss its family was pretrained with (SigLIP: sigmoid; CLIP: softmax over the batch). Conditions = which column to train on. Eval on the 5K validation images (25K captions), with the
released Urdu captions as queries for every condition. Those are machine-translated by the same system the gemma27b
condition trains on, so part of its gain is familiarity with that translator's style: say so when reporting it.
  python scripts/08_retrieval.py --condition zero_shot
  python scripts/08_retrieval.py --condition gemma27b   --train-col ur_gemma27b
  python scripts/08_retrieval.py --condition english    --train-col caption_en
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cocourdu import DATA, RESULTS
from cocourdu.data import load_translations_wide
from cocourdu.qe.siglip import SIGLIP2_BASE, SigLIP2, compile_on_tpu


def recall_at_k(sim: np.ndarray, gt_img_idx: np.ndarray, ks=(1, 5, 10)) -> dict:
    """sim: [n_text, n_img]; gt_img_idx[i] = index of the image for text i."""
    out = {}
    rank_t2i = (-sim).argsort(axis=1)
    for k in ks:
        out[f"t2i_R@{k}"] = float(np.mean([gt_img_idx[i] in rank_t2i[i, :k] for i in range(len(gt_img_idx))]))
    rank_i2t = (-sim.T).argsort(axis=1)
    img2texts = {}
    for t, im in enumerate(gt_img_idx):
        img2texts.setdefault(im, set()).add(t)
    for k in ks:
        out[f"i2t_R@{k}"] = float(np.mean([bool(set(rank_i2t[im, :k]) & txts) for im, txts in img2texts.items()]))
    return out


class UsedTokens(torch.nn.Module):
    """The token embedding table cut down to the tokens in our captions (under 3% of MetaCLIP 2's 900K).

    The other rows never get a gradient, only AdamW's weight decay, so training is the same and needs far less memory.
    """

    def __init__(self, full: torch.nn.Embedding, used: torch.Tensor):
        super().__init__()
        dev = full.weight.device
        self.full, self.used = [full.to("cpu")], used  # in a list, so it isn't trained or moved to the GPU
        self.weight = torch.nn.Parameter(full.weight.detach()[used].to(dev))
        row = torch.full((full.num_embeddings,), -1); row[used] = torch.arange(len(used))
        self.register_buffer("row", row.to(dev), persistent=False)

    def forward(self, ids):
        return torch.nn.functional.embedding(self.row[ids], self.weight)  # fails on a token that was left out

    @torch.no_grad()
    def restore(self, decay: float) -> torch.nn.Embedding:
        full = self.full[0]
        full.weight.mul_(decay); full.weight[self.used] = self.weight.cpu()
        return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--train-col", default=None, help="column with training captions; None = zero-shot eval only")
    ap.add_argument("--eval-col", default="ur_gemma27b", help="validation captions to retrieve with")
    ap.add_argument("--model", default=SIGLIP2_BASE)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=256); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-subset-frac", type=float, default=None)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast for the text tower (large models on Colab)")
    ap.add_argument("--used-tokens", action="store_true", help="train only the token embeddings our captions use (MetaCLIP 2 on an L4)")
    ap.add_argument("--save-model", default=None, help="folder for the trained model and processor (for release on HF)")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    emb_dir = DATA / "embeddings" / args.model.split("/")[-1]
    ids = np.load(emb_dir / "image_ids.npy"); img_emb = torch.tensor(np.load(emb_dir / "image_emb.npy").astype(np.float32))
    splits = np.load(emb_dir / "splits.npy"); pos = {int(i): k for k, i in enumerate(ids)}
    cols = {args.train_col, args.eval_col}
    caps = load_translations_wide(sorted(c.removeprefix("ur_") for c in cols if c and c.startswith("ur_")))
    caps = caps[caps.image_id.isin(pos)]
    enc = SigLIP2(args.model); model, proc, dev = enc.model, enc.proc, enc.device
    max_len = model.config.text_config.max_position_embeddings  # SigLIP 2: 64, MetaCLIP 2: 77
    sigmoid = hasattr(model, "logit_bias")
    model.vision_model.to("cpu")  # images are cached; leaves GPU memory for the text tower

    text_features = compile_on_tpu(model.get_text_features, dev)

    def encode(texts):
        tok = proc(text=texts, padding="max_length", max_length=max_len, truncation=True, return_tensors="pt").to(dev)
        with torch.autocast(torch.device(dev).type, dtype=torch.bfloat16, enabled=args.amp):
            t = text_features(**tok)
        return torch.nn.functional.normalize(t.float(), dim=-1)

    train = caps[caps.split == "train"]
    if args.train_col:
        train = train.dropna(subset=[args.train_col])
        if args.random_subset_frac:
            train = train.sample(frac=args.random_subset_frac, random_state=args.seed)
        for p in model.vision_model.parameters():
            p.requires_grad = False
        if args.used_tokens:
            seen = train[args.train_col].tolist() + caps[caps.split == "validation"][args.eval_col].dropna().tolist()
            used = {proc.tokenizer.pad_token_id}
            for b in range(0, len(seen), 20000):
                used.update(*proc.tokenizer(seen[b:b + 20000], truncation=True, max_length=max_len)["input_ids"])
            emb = model.text_model.embeddings
            emb.token_embedding = UsedTokens(emb.token_embedding, torch.tensor(sorted(used)))
            print(f"training {len(used)} of {model.config.text_config.vocab_size} token embeddings")
        # the large text towers need 40-60 GB at batch 256 without these two; neither changes the result:
        # recompute each layer in the backward pass, and update one weight tensor at a time
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01, foreach=False)
        texts = train[args.train_col].tolist(); tidx = torch.tensor([pos[int(i)] for i in train.image_id])
        model.train(); step_s = []
        for ep in range(args.epochs):
            perm = torch.randperm(len(texts)); tot = 0.0
            for b in range(0, len(texts), args.batch_size):
                t0 = time.perf_counter()
                sel = perm[b:b + args.batch_size]
                t = encode([texts[i] for i in sel])
                im = img_emb[tidx[sel]].to(dev)
                logits = t @ im.T * model.logit_scale.exp()
                if sigmoid:
                    labels = 2 * torch.eye(len(sel), device=dev) - 1
                    loss = -torch.nn.functional.logsigmoid(labels * (logits + model.logit_bias)).sum() / len(sel)
                else:
                    target = torch.arange(len(sel), device=dev)
                    loss = (torch.nn.functional.cross_entropy(logits, target) + torch.nn.functional.cross_entropy(logits.T, target)) / 2
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()  # .item() waits for the device
                step_s.append(time.perf_counter() - t0)
            print(f"epoch {ep + 1} loss {tot / max(1, len(texts) // args.batch_size):.4f}")
        print(f"median step {np.median(step_s):.2f} s, first step {step_s[0]:.1f} s, {len(step_s)} steps")
        if dev == "cuda":
            print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    model.eval()

    val = caps[(caps.split == "validation")].dropna(subset=[args.eval_col])
    val_img_pos = sorted({pos[int(i)] for i in val.image_id}); remap = {p: k for k, p in enumerate(val_img_pos)}
    gt = np.array([remap[pos[int(i)]] for i in val.image_id])
    with torch.no_grad():
        txt = []
        for b in range(0, len(val), 512):
            txt.append(encode(val[args.eval_col].iloc[b:b + 512].tolist()).cpu())
        sim = (torch.cat(txt) @ img_emb[val_img_pos].T).numpy()
    if args.save_model:  # from the CPU: a TPU tensor has no memory address, which saving needs to find shared weights
        if args.train_col and args.used_tokens:
            emb.token_embedding = emb.token_embedding.restore((1 - args.lr * 0.01) ** len(step_s))
        model.to("cpu").save_pretrained(args.save_model); proc.save_pretrained(args.save_model)
    res = {"model": args.model, "condition": args.condition, "train_col": args.train_col, "n_train": int(len(train)) if args.train_col else 0, "eval_col": args.eval_col, "seed": args.seed, **recall_at_k(sim, gt)}
    out = RESULTS / "retrieval"  # the main model's results sit at the top level; every other model gets a folder
    if args.model != SIGLIP2_BASE:
        out /= args.model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.condition}_s{args.seed}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
