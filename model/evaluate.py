"""Blind test for Chotu-V0. From the repo root: python model/evaluate.py"""
import json, re
from collections import defaultdict

import torch
from tokenizers import Tokenizer

from chotu_v0 import Chotu, Config


def found(word, text):
    word, text = str(word).lower(), text.lower()
    if word.isascii():                       # whole words only, so "42" does not match "420"
        return re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", text) is not None
    return word in text


@torch.no_grad()
def complete(model, tok, prompt, device, new=30):
    ids = tok.encode(prompt).ids
    start = len(ids)
    eot = tok.token_to_id("<|endoftext|>")
    for _ in range(new):
        nxt = model(torch.tensor([ids], device=device))[0][0, -1].argmax().item()   # no randomness
        if nxt == eot:
            break
        ids.append(nxt)
    return tok.decode(ids[start:])


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file("tokenizer/v0_bilingual_tokenizer.json")
    model = Chotu(Config()).to(device)
    model.load_state_dict(torch.load("checkpoints/chotu_v0_weights.pt", map_location=device, weights_only=True))
    model.eval()

    with open("eval/blind_eval_v0.json", encoding="utf-8") as f:
        items = json.load(f)

    score = defaultdict(lambda: [0, 0])
    results = []
    for it in items:
        out = complete(model, tok, it["prompt"], device)
        hit = any(found(k, out) for k in it["expected_keywords"])
        score[it["lang"]][0] += hit
        score[it["lang"]][1] += 1
        results.append({**it, "output": out, "keyword_hit": hit})
        print(f"[{'HIT ' if hit else 'MISS'}] {it['id']}: {it['prompt']}")
        print("   ->", out.replace("\n", " "))

    print()
    for lang, (h, n) in score.items():
        print(f"{lang}: {h}/{n}")
    print(f"TOTAL: {sum(h for h, _ in score.values())}/{len(items)}")
    with open("logs/blind_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
