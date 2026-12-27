"""Check that a model gives the same answers on the TPU as on the CPU, before any long TPU run.

Compares image embeddings, Urdu text embeddings and training gradients on a few examples, using the same code paths
as 02_embed_images.py and 08_retrieval.py. Exits with an error if they differ by more than rounding.
  python scripts/20_check_tpu.py --model facebook/metaclip-2-worldwide-huge-quickgelu
"""
import argparse
import sys
from pathlib import Path

import torch
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cocourdu.data import DS_IMAGES_V1
from cocourdu.qe.siglip import SIGLIP2_BASE, SigLIP2, compile_on_tpu, pick_device

TEXTS = ["ایک کتا گھاس پر بیٹھا ہے۔", "دو آدمی سڑک پر موٹر سائیکل چلا رہے ہیں۔", "میز پر پھلوں سے بھری ایک ٹوکری رکھی ہے۔",
         "ایک عورت چھتری لے کر بارش میں کھڑی ہے۔"]


def run(model_id, device, images):
    enc = SigLIP2(model_id, device=device); model = enc.model
    if device == "tpu":
        torch.set_float32_matmul_precision("high")
    img = torch.tensor(enc.embed_images(images))
    if device == "tpu":
        torch.set_float32_matmul_precision("medium")  # training uses the default
    model.vision_model.to("cpu")
    for p in model.vision_model.parameters():
        p.requires_grad = False
    text_features = compile_on_tpu(model.get_text_features, device)
    model.train()
    tok = enc.proc(text=TEXTS, padding="max_length", max_length=model.config.text_config.max_position_embeddings,
                   truncation=True, return_tensors="pt").to(device)
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        t = text_features(**tok)
    t = torch.nn.functional.normalize(t.float(), dim=-1)
    logits = t @ img.to(device).T * 20
    torch.nn.functional.cross_entropy(logits, torch.arange(len(TEXTS), device=device)).backward()
    grads = {n: p.grad.float().cpu().flatten() for n, p in model.named_parameters() if p.grad is not None}
    return img, t.detach().cpu(), grads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=SIGLIP2_BASE)
    ap.add_argument("--device", default=None, help="device to compare with the CPU; default: the one found")
    args = ap.parse_args()
    images = [ex["image"].convert("RGB") for ex in load_dataset(DS_IMAGES_V1, split="validation", streaming=True).take(len(TEXTS))]
    cos = torch.nn.functional.cosine_similarity
    img_c, txt_c, g_c = run(args.model, "cpu", images)
    device = args.device or pick_device()
    img_d, txt_d, g_d = run(args.model, device, images)
    assert g_c.keys() == g_d.keys(), "different parameters were trained"
    big = sorted(g_c, key=lambda n: -g_c[n].norm())[:20]  # tiny gradients are mostly rounding
    got = {"images": cos(img_c, img_d).min().item(), "text": cos(txt_c, txt_d).min().item(),
           "gradients": min(cos(g_c[n], g_d[n], dim=0).item() for n in big)}
    need = {"images": 0.999, "text": 0.995, "gradients": 0.95}
    for k, v in got.items():
        print(f"{k:10s} lowest similarity {v:.5f} (needs {need[k]})  {'OK' if v >= need[k] else 'FAILED'}")
    if not all(got[k] >= need[k] for k in need):  # also catches NaN
        sys.exit(f"{device} does not match the CPU: do not start the long run")
    print(f"{device} matches the CPU")


if __name__ == "__main__":
    main()
