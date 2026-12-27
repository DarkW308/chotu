"""Train Chotu-V1. From the repo root: python -u model/train_v1.py  (re-run to resume)"""
import argparse, csv, math, os, time

import numpy as np
import torch
from tokenizers import Tokenizer

from chotu_v0 import Chotu, Config, get_batch

VALS = ["en", "hi", "hinglish", "math"]
PROMPTS = ["The sun is", "भारत एक", "Mujhe kal", "Calculate: 25 + 17 ="]


def lr_at(s, total, peak=1e-3, floor=1e-4, warmup=500):
    if s < warmup:
        return peak * (s + 1) / warmup
    t = min(1.0, (s - warmup) / max(1, total - warmup))
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * t))


@torch.no_grad()
def val_loss(model, data, batch, T, device, amp, n=20):
    rng = np.random.default_rng(123)      # same batches every time
    total = 0.0
    for _ in range(n):
        x, y = get_batch(data, batch, T, device, rng)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            total += model(x, y)[1].item()
    return total / n


@torch.no_grad()
def sample(model, tok, prompt, device, new=40):
    ids = tok.encode(prompt).ids
    eot = tok.token_to_id("<|endoftext|>")
    g = torch.Generator(device=device).manual_seed(7)
    for _ in range(new):
        logits = model(torch.tensor([ids[-512:]], device=device))[0][0, -1].float() / 0.8
        top, idx = logits.topk(40)
        nxt = idx[torch.multinomial(top.softmax(-1), 1, generator=g)].item()
        if nxt == eot:
            break
        ids.append(nxt)
    return tok.decode(ids).replace("\n", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0, help="0 = one pass over the data")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--every", type=int, default=500)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    if not amp and (a.steps == 0 or a.steps > 100):
        raise SystemExit("No GPU found. Set Accelerator to GPU T4 x2.")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    tok = Tokenizer.from_file("tokenizer/v0_bilingual_tokenizer.json")
    load = lambda f: np.memmap(f"data/processed/{f}.bin", dtype=np.uint16, mode="r")
    train = load("train_v1")
    if a.steps == 0:
        a.steps = len(train) // (a.batch * a.seq)
    print(f"Training tokens: {len(train):,} | steps: {a.steps:,}")
    vals = {k: load(f"val_{k}") for k in VALS}

    model = Chotu(Config()).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": other, "weight_decay": 0.0}], lr=1e-3, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    os.makedirs("checkpoints/v1", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    ck_path = "checkpoints/v1/ckpt.pt"       # separate from V0
    start = 0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        if amp:
            scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["rng"]
        start = ck["step"]
        print("Resuming from step", start)

    log_path = "logs/train_log_v1.csv"
    if not os.path.exists(log_path):
        with open(log_path, "w") as f:
            csv.writer(f).writerow(["step", "train_loss"] + [f"val_{k}" for k in VALS])

    model.train()
    running, count, t0 = 0.0, 0, time.time()
    for s in range(start, a.steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(s, a.steps)
        x, y = get_batch(train, a.batch, a.seq, device, rng)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = model(x, y)[1]
        if not torch.isfinite(loss):
            raise SystemExit(f"Loss became {loss.item()} at step {s}. Stop and report this.")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        running += loss.item(); count += 1
        done = s + 1

        if done % 50 == 0:
            left = (time.time() - t0) / (done - start) * (a.steps - done) / 60
            print(f"step {done}/{a.steps} | loss {running / count:.3f} | about {left:.0f} min left")

        if done % a.every == 0 or done == a.steps:
            model.eval()
            v = {k: val_loss(model, d, min(a.batch, 32), a.seq, device, amp) for k, d in vals.items()}
            print("  VAL " + " | ".join(f"{k} {x:.3f}" for k, x in v.items()))
            for p in PROMPTS:
                print("  >", sample(model, tok, p, device))
            model.train()
            with open(log_path, "a") as f:
                csv.writer(f).writerow([done, f"{running / max(count, 1):.4f}"] + [f"{v[k]:.4f}" for k in VALS])
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "rng": rng.bit_generator.state, "step": done}, ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)      # never leaves a half-written file
            print("  checkpoint saved")
            running, count = 0.0, 0

    torch.save(model.state_dict(), "checkpoints/chotu_v1_weights.pt")
    print("Training finished")


if __name__ == "__main__":
    main()
