"""Fine-tune Chotu-V1 into V2, then run both tests. From the repo root: python -u model/train_v2.py"""
import argparse, json, math, os

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from chotu_v0 import Chotu, Config, get_batch
from evaluate_v1 import complete, found

OUT = "checkpoints/chotu_v2_weights.pt"


def answer_mask(x, assistant, eot):
    """True where the next token belongs to an answer (including its end token)."""
    pos = torch.arange(1, x.shape[1] + 1, device=x.device).expand_as(x)
    last_start = torch.where(x == assistant, pos, 0).cummax(1).values
    last_end = torch.where(x == eot, pos, 0).cummax(1).values
    return last_start > last_end


def weighted_loss(model, x, y, w, amp):
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        logits = model(x)[0]
    each = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="none").view_as(y)
    return (each * w).sum() / w.sum()


def test(model, tok, device):
    model.eval()
    for path in ["eval/blind_eval_v0.json", "eval/easy_eval_v2.json"]:
        with open(path, encoding="utf-8") as f:
            items = json.load(f)
        hits, results = 0, []
        print(f"\n===== {path}")
        for it in items:
            out = complete(model, tok, f"<|user|>{it['prompt']}<|assistant|>", device)
            hit = any(found(k, out.split("<|/calc|>")[-1]) for k in it["expected_keywords"])
            hits += hit
            results.append({**it, "output": out, "keyword_hit": hit})
            print(f"[{'HIT ' if hit else 'MISS'}] {it['prompt'][:60]} -> {out[:90]}".replace("\n", " "))
        print(f"TOTAL: {hits}/{len(items)}")
        name = "blind" if "blind" in path else "easy"
        with open(f"logs/{name}_eval_results_v2.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    os.makedirs("logs", exist_ok=True)
    tok = Tokenizer.from_file("tokenizer/v0_bilingual_tokenizer.json")
    model = Chotu(Config()).to(device)

    if a.eval_only:
        model.load_state_dict(torch.load(OUT, map_location=device, weights_only=True))
        return test(model, tok, device)
    if not amp and a.steps > 100:
        raise SystemExit("No GPU found. Set Accelerator to GPU T4 x2.")
    model.load_state_dict(torch.load("checkpoints/chotu_v1_weights.pt", map_location=device, weights_only=True))

    assistant, eot = tok.token_to_id("<|assistant|>"), tok.token_to_id("<|endoftext|>")
    load = lambda f: np.memmap(f"data/processed/{f}.bin", dtype=np.uint16, mode="r")
    sft, val = load("sft_train_v2"), load("sft_val_v2")
    plain = load("train_v1") if os.path.exists("data/processed/train_v1.bin") else None
    n_plain = a.batch // 4 if plain is not None else 0      # ordinary text, so V2 forgets less
    if plain is None:
        print("WARNING: train_v1.bin is missing, fine-tuning on Q&A only")

    def val_answer_loss():
        vr = np.random.default_rng(123)
        total = 0.0
        with torch.no_grad():
            for _ in range(10):
                x, y = get_batch(val, 16, a.seq, device, vr)
                total += weighted_loss(model, x, y, answer_mask(x, assistant, eot).float(), amp).item()
        return total / 10

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    print(f"Before fine-tuning | answer loss {val_answer_loss():.3f}")
    model.train()
    for s in range(a.steps):
        warm = min(1.0, (s + 1) / 50)
        lr = 3e-5 + 0.5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * s / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr * warm
        x, y = get_batch(sft, a.batch - n_plain, a.seq, device, rng)
        w = torch.where(answer_mask(x, assistant, eot), 1.0, 0.1)
        if n_plain:
            px, py = get_batch(plain, n_plain, a.seq, device, rng)
            x, y = torch.cat([x, px]), torch.cat([y, py])
            w = torch.cat([w, torch.full(py.shape, 0.2, device=device)])
        opt.zero_grad(set_to_none=True)
        loss = weighted_loss(model, x, y, w, amp)
        if not torch.isfinite(loss):
            raise SystemExit(f"Loss became {loss.item()} at step {s}. Stop and report this.")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if (s + 1) % 100 == 0 or s + 1 == a.steps:
            model.eval()
            print(f"step {s + 1}/{a.steps} | train {loss.item():.3f} | answer loss {val_answer_loss():.3f}", flush=True)
            model.train()

    torch.save(model.state_dict(), OUT)
    print("Saved", OUT)
    test(model, tok, device)


if __name__ == "__main__":
    main()
