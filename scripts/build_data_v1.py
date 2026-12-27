"""Build Chotu-V1 training data. From the repo root: python -u scripts/build_data_v1.py [--scale 0.01]"""
import argparse, hashlib, json, random, unicodedata

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

OUT = "data/processed/train_v1.bin"
# target tokens per source (Hinglish is small, so all of it is used 3 times)
TARGETS = {"fineweb": 180e6, "stories": 60e6, "simplewiki": 40e6, "hindi": 60e6, "hinglish": 30e6, "maths": 12e6}


def clean(s):
    return " ".join(unicodedata.normalize("NFC", s or "").split())


def key(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def stream(name, config=None):
    return load_dataset(name, config, split="train", streaming=True)


def sources():
    yield "fineweb", (r["text"] for r in stream("HuggingFaceFW/fineweb-edu", "sample-10BT"))
    yield "stories", (r["text"] for r in stream("roneneldan/TinyStories"))
    yield "simplewiki", (r["text"] for r in stream("wikimedia/wikipedia", "20231101.simple"))
    yield "hindi", (r["text"] for r in stream("wikimedia/wikipedia", "20231101.hi"))
    yield "hinglish", ((r["translation"] if isinstance(r.get("translation"), dict) else r).get("hi_ng", "")
                       for r in stream("findnitai/english-to-hinglish"))


def maths(banned_sums):
    """Calculator examples: the model learns to write the sum, Python will solve it."""
    rng = random.Random(1)
    while True:
        op = rng.choice(["+", "-", "*", "/", "%"])
        a, b = rng.randint(2, 9999), rng.randint(2, 999)
        if op == "-" and b > a:
            a, b = b, a
        if op == "/":
            a = b * rng.randint(2, 200)
        if op == "%":
            a, b = rng.randint(1, 99), rng.randint(2, 500) * 10
        expr = f"{a}*{b}/100" if op == "%" else f"{a}{op}{b}"
        if expr in banned_sums:
            continue
        val = eval(expr)                       # safe: we built the string ourselves
        ans = str(int(val)) if val == int(val) else str(round(val, 2))
        shown = f"{a}% of {b}" if op == "%" else f"{a} {op} {b}"
        lead = rng.choice(["Calculate: {} =", "What is {}?", "{} kitna hota hai?", "{} का मान क्या है?"])
        yield f"{lead.format(shown)} <|calc|>{expr}<|/calc|> {ans}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0, help="0.01 for a quick test")
    a = ap.parse_args()

    tok = Tokenizer.from_file("tokenizer/v0_bilingual_tokenizer.json")
    eot = tok.token_to_id("<|endoftext|>")

    # never train on validation documents or the blind test
    banned = set()
    for name in ["en", "hi", "hinglish"]:
        ids = np.fromfile(f"data/processed/val_{name}.bin", dtype=np.uint16)
        start = 0
        for end in np.flatnonzero(ids == eot):
            banned.add(key(clean(tok.decode(ids[start:end].tolist()))))
            start = end + 1
    with open("eval/blind_eval_v0.json", encoding="utf-8") as f:
        prompts = [clean(x["prompt"]).lower()[:60] for x in json.load(f)]
    banned_sums = {"47+38", "125-48", "14*12", "20*250/100"}

    chunks, seen, stats = [], set(), {}

    def add(source, texts, target, repeat=1):
        total, kept, skipped, batch = 0, 0, 0, []

        def flush():
            nonlocal total, kept
            for enc in tok.encode_batch(batch):
                arr = np.array(enc.ids + [eot], dtype=np.uint16)
                chunks.extend([arr] * repeat)
                total += len(arr) * repeat
                kept += 1
            batch.clear()

        for text in texts:
            t = clean(text)
            if len(t) < 15:
                continue
            k = key(t)
            low = t.lower()
            if k in banned or k in seen or (source != "maths" and any(p in low for p in prompts)):
                skipped += 1
                continue
            seen.add(k)
            batch.append(t)
            if len(batch) == 500:
                flush()
                if total >= target:
                    break
        flush()
        stats[source] = {"tokens": total, "docs": kept, "skipped": skipped}
        print(f"{source:10s} {total:>12,} tokens | {kept:>9,} docs | {skipped:,} skipped", flush=True)

    for name, texts in sources():
        add(name, texts, TARGETS[name] * a.scale, repeat=3 if name == "hinglish" else 1)
    add("maths", maths(banned_sums), TARGETS["maths"] * a.scale)

    print("Shuffling and saving...", flush=True)
    random.Random(42).shuffle(chunks)
    total = 0
    with open(OUT, "wb") as f:
        for c in chunks:
            c.tofile(f)
            total += len(c)
    with open("data/dataset_manifest_v1.json", "w") as f:
        json.dump({"total_tokens": total, "sources": stats}, f, indent=2)
    print(f"Saved {OUT}: {total:,} tokens")
    print(f"One pass at 32,768 tokens per step = {total // 32768:,} steps")


if __name__ == "__main__":
    main()
