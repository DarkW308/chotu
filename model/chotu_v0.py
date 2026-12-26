"""Chotu-V0: model and preflight checks. Run from the repo root: python model/chotu_v0.py"""
import argparse, math, os, tempfile, time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:                      # matches the locked V0 config
    vocab_size: int = 16384
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6               # query heads
    n_kv_heads: int = 2
    head_dim: int = 64
    d_ff: int = 1024
    max_seq_len: int = 512
    rope_theta: float = 10000.0


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.type_as(x) * self.weight


def rope_tables(cfg, T, device):
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, device=device).float() / cfg.head_dim))
    ang = torch.outer(torch.arange(T, device=device).float(), inv)
    ang = torch.cat((ang, ang), dim=-1)
    return ang.cos(), ang.sin()


def rope(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos.to(x.dtype) + torch.cat((-b, a), dim=-1) * sin.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.q = nn.Linear(c.d_model, c.n_heads * c.head_dim, bias=False)
        self.k = nn.Linear(c.d_model, c.n_kv_heads * c.head_dim, bias=False)
        self.v = nn.Linear(c.d_model, c.n_kv_heads * c.head_dim, bias=False)
        self.o = nn.Linear(c.n_heads * c.head_dim, c.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        c = self.c
        q = self.q(x).view(B, T, c.n_heads, c.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        rep = c.n_heads // c.n_kv_heads
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.up = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.down = nn.Linear(c.d_ff, c.d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.attn = RMSNorm(c.d_model), Attention(c)
        self.n2, self.mlp = RMSNorm(c.d_model), SwiGLU(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.mlp(self.n2(x))


class Chotu(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layers)])
        self.norm = RMSNorm(c.d_model)
        self.apply(self._init)
        for n, p in self.named_parameters():   # smaller residual outputs
            if n.endswith(("o.weight", "down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        assert T <= self.c.max_seq_len, "sequence too long"
        cos, sin = rope_tables(self.c, T, idx.device)
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, cos, sin)
        logits = F.linear(self.norm(x), self.emb.weight)   # tied weights
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


# ---------------- preflight ----------------
def get_batch(data, B, T, device, rng):
    starts = rng.integers(0, len(data) - T - 1, size=B)
    x = np.stack([data[s:s + T].astype(np.int64) for s in starts])
    y = np.stack([data[s + 1:s + T + 1].astype(np.int64) for s in starts])
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def step(model, opt, scaler, x, y, amp):
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        _, loss = model(x, y)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    return loss.item()


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/train.bin")
    ap.add_argument("--random", action="store_true", help="use fake data (code testing only)")
    a = ap.parse_args()

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    print("Device:", torch.cuda.get_device_name(0) if amp else "CPU (switch on a GPU for real checks)")
    if a.random:
        print("USING FAKE DATA")
        data = rng.integers(0, 16384, 200_000).astype(np.uint16)
    else:
        data = np.memmap(a.data, dtype=np.uint16, mode="r")

    c = Config()
    model = Chotu(c).to(device)
    results = []

    n = sum(p.numel() for p in model.parameters())
    results.append(check("Parameter count", n == 15_733_632, f"{n:,}"))

    model.eval()
    with torch.no_grad():
        x, y = get_batch(data, 2, 64, device, rng)
        x2 = x.clone()
        x2[:, 40:] = (x2[:, 40:] + 1) % c.vocab_size
        diff = (model(x)[0][:, :40] - model(x2)[0][:, :40]).abs().max().item()
        results.append(check("Causal mask", diff < 1e-4, f"max change {diff:.1e}"))
        x, y = get_batch(data, 8, 128, device, rng)
        loss = model(x, y)[1].item()
        results.append(check("Starting loss", abs(loss - math.log(c.vocab_size)) < 0.5,
                             f"{loss:.2f} (expect about {math.log(c.vocab_size):.2f})"))

    # memorise one small batch
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    x, y = get_batch(data, 4, 64, device, rng)
    for i in range(300):
        loss = step(model, opt, scaler, x, y, amp)
        if i % 50 == 0:
            print(f"  overfit step {i}: loss {loss:.3f}")
    results.append(check("Memorise one batch", loss < 0.1, f"final loss {loss:.4f}"))

    # save, continue, reload, continue again: both runs must match
    batches = [get_batch(data, 4, 64, device, rng) for _ in range(3)]
    path = os.path.join(tempfile.gettempdir(), "chotu_preflight.pt")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict()}, path)
    first = [step(model, opt, scaler, bx, by, amp) for bx, by in batches]
    ck = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    if amp:
        scaler.load_state_dict(ck["scaler"])
    second = [step(model, opt, scaler, bx, by, amp) for bx, by in batches]
    gap = max(abs(p - q) for p, q in zip(first, second))
    results.append(check("Save and resume", gap < 1e-2, f"largest loss gap {gap:.1e}"))

    if amp:   # speed and memory at full sequence length
        torch.cuda.reset_peak_memory_stats()
        x, y = get_batch(data, 64, 512, device, rng)
        for _ in range(3):
            step(model, opt, scaler, x, y, amp)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(10):
            step(model, opt, scaler, x, y, amp)
        torch.cuda.synchronize(); sec = (time.time() - t) / 10
        print(f"Speed: {64 * 512 / sec:,.0f} tokens/s | peak memory "
              f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB | 2,500 steps ≈ {sec * 2500 / 3600:.1f} hours")

    print(f"\n{sum(results)}/{len(results)} checks passed")


if __name__ == "__main__":
    main()
