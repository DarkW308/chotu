"""Chotu-V2 question-and-answer data. From the repo root: python -u scripts/build_data_v2.py [--test]"""
import argparse, glob, json, random, unicodedata

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer


def pairs(s):
    return [x.split(":") for x in s.split(", ")]


# Facts that your test questions ask about are deliberately left out.
FACTS = [
    (pairs("Japan:Tokyo, France:Paris, Germany:Berlin, Italy:Rome, Spain:Madrid, China:Beijing, Russia:Moscow, Egypt:Cairo, Nepal:Kathmandu, Bangladesh:Dhaka, Bhutan:Thimphu, Canada:Ottawa, Australia:Canberra, Thailand:Bangkok, Iran:Tehran, Kenya:Nairobi"),
     ["What is the capital of {}?", "Name the capital city of {}."], "The capital of {} is {}."),
    (pairs("जापान:टोक्यो, फ्रांस:पेरिस, जर्मनी:बर्लिन, इटली:रोम, स्पेन:मैड्रिड, चीन:बीजिंग, रूस:मॉस्को, मिस्र:काहिरा, नेपाल:काठमांडू, बांग्लादेश:ढाका, भूटान:थिम्फू, कनाडा:ओटावा"),
     ["{} की राजधानी क्या है?", "{} की राजधानी का नाम बताइए।"], "{} की राजधानी {} है।"),
    (pairs("Japan:Tokyo, France:Paris, Nepal:Kathmandu, China:Beijing, Russia:Moscow, Egypt:Cairo, Bhutan:Thimphu, Canada:Ottawa"),
     ["{} ki capital kya hai?", "{} ki rajdhani batao."], "{} ki capital {} hai."),
    (pairs("Maharashtra:Mumbai, Rajasthan:Jaipur, Gujarat:Gandhinagar, Bihar:Patna, Karnataka:Bengaluru, Tamil Nadu:Chennai, West Bengal:Kolkata, Uttar Pradesh:Lucknow, Madhya Pradesh:Bhopal, Telangana:Hyderabad, Kerala:Thiruvananthapuram, Odisha:Bhubaneswar, Assam:Dispur, Goa:Panaji, Jharkhand:Ranchi"),
     ["What is the capital of {}?", "Name the capital city of {}."], "The capital of {} is {}."),
    (pairs("big:small, tall:short, fast:slow, hard:soft, old:new, heavy:light, up:down, happy:sad, clean:dirty, full:empty, near:far, strong:weak, rich:poor, early:late, wet:dry"),
     ["What is the opposite of {}?", "Give the opposite word of {}."], "The opposite of {} is {}."),
    (pairs("बड़ा:छोटा, तेज़:धीमा, कठोर:मुलायम, पुराना:नया, भारी:हल्का, ऊपर:नीचे, सुख:दुख, साफ़:गंदा, भरा:खाली, पास:दूर, अमीर:गरीब"),
     ["{} का विलोम शब्द क्या है?", "{} का उल्टा बताइए।"], "{} का उल्टा {} होता है।"),
    (pairs("bada:chhota, tez:dheema, purana:naya, bhaari:halka, upar:neeche, saaf:ganda, bhara:khaali, paas:door, ameer:gareeb"),
     ["{} ka ulta kya hota hai?", "{} ka opposite batao."], "{} ka ulta {} hota hai."),
    (pairs("gold:Au, silver:Ag, iron:Fe, copper:Cu, sodium:Na, potassium:K, calcium:Ca, oxygen:O, hydrogen:H, nitrogen:N, carbon:C, zinc:Zn"),
     ["What is the chemical symbol of {}?"], "The chemical symbol of {} is {}."),
    (pairs("gold:Au, silver:Ag, iron:Fe, copper:Cu, sodium:Na, potassium:K, calcium:Ca, oxygen:O, hydrogen:H, nitrogen:N, carbon:C, zinc:Zn"),
     ["{} ka chemical symbol kya hai?"], "{} ka chemical symbol {} hai."),
    (pairs("grass:green, a ripe banana:yellow, coal:black, blood:red, snow:white"),
     ["What colour is {}?", "What is the colour of {}?"], "The colour of {} is {}."),
    (pairs("घास:हरा, पके केले:पीला, कोयले:काला, खून:लाल, बर्फ:सफ़ेद"),
     ["{} का रंग कैसा होता है?"], "{} का रंग {} होता है।"),
    (pairs("ghaas:hara, pake kele:peela, koyle:kaala, khoon:laal, barf:safed"),
     ["{} ka rang kaisa hota hai?"], "{} ka rang {} hota hai."),
    (pairs("a day:24 hours, a minute:60 seconds, a triangle:3 sides, a square:4 sides, a hexagon:6 sides, a century:100 years, a decade:10 years, a dozen:12 items"),
     ["How many are there in {}?", "{} has how many?"], "In {} there are {}."),
]
TEST_SUMS = {"47+38", "125-48", "14*12", "20*250/100", "36+57", "63-27", "8*9", "144/12", "10*450/100", "215+189", "500-275"}


def clean(s):
    return " ".join(unicodedata.normalize("NFC", s or "").split())


def fact_examples(copies):
    for items, questions, answer in FACTS:
        for a, b in items:
            for q in questions:
                text = answer.format(a, b)
                for _ in range(copies):
                    yield q.format(a), text[0].upper() + text[1:]


def sum_examples(n):
    rng = random.Random(2)
    made = 0
    while made < n:
        op = rng.choice(["+", "-", "-", "*", "*", "/", "/", "%"])
        a, b = rng.randint(2, rng.choice([99, 999])), rng.randint(2, rng.choice([12, 99, 999]))
        if op == "-" and b > a:
            a, b = b, a
        if op == "/":
            a = b * rng.randint(2, 50)
        if op == "%":
            a, b = rng.randint(1, 99), rng.randint(2, 500) * 10
        expr = f"{a}*{b}/100" if op == "%" else f"{a}{op}{b}"
        if expr in TEST_SUMS:
            continue
        val = {"+": a + b, "-": a - b, "*": a * b, "/": a / b, "%": a * b / 100}[op]
        ans = str(int(val)) if val == int(val) else str(round(val, 2))
        shown = f"{a}% of {b}" if op == "%" else f"{a} {op} {b}"
        lead = rng.choice(["Calculate: {} =", "What is {}?", "{} kitna hota hai?", "{} का मान क्या है?"])
        made += 1
        yield lead.format(shown), f"<|calc|>{expr}<|/calc|> {ans}"


def open_examples(limit):
    def dolly():
        for r in load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True):
            if not r["context"]:
                yield r["instruction"], r["response"]

    def alpaca():                                   # licence: non-commercial (CC BY-NC 4.0)
        for r in load_dataset("tatsu-lab/alpaca", split="train", streaming=True):
            if not r["input"]:
                yield r["instruction"], r["output"]

    def aya_hindi():
        for r in load_dataset("CohereForAI/aya_dataset", split="train", streaming=True):
            if r["language_code"] == "hin":
                yield r["inputs"], r["targets"]

    for name, source in [("dolly", dolly), ("alpaca", alpaca), ("aya_hindi", aya_hindi)]:
        count = 0
        try:
            for q, a in source():
                count += 1
                yield q, a
                if limit and count >= limit:
                    break
            print(f"{name}: {count:,} rows", flush=True)
        except Exception as e:
            print(f"WARNING: {name} failed after {count:,} rows: {type(e).__name__}: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="small quick run")
    a = ap.parse_args()

    tok = Tokenizer.from_file("tokenizer/v0_bilingual_tokenizer.json")
    for special in ["<|user|>", "<|assistant|>", "<|calc|>", "<|/calc|>", "<|endoftext|>"]:
        if tok.token_to_id(special) is None:
            raise SystemExit(f"Tokenizer is missing {special}")
    eot = tok.token_to_id("<|endoftext|>")

    banned = []
    for path in glob.glob("eval/*.json"):
        with open(path, encoding="utf-8") as f:
            banned += [clean(x["prompt"]).lower() for x in json.load(f)]
    print(f"Keeping {len(banned)} test questions out")

    def encode(examples):
        out, skipped, batch = [], 0, []

        def flush():
            nonlocal skipped
            for enc in tok.encode_batch(batch):
                if len(enc.ids) < 400:
                    out.append(np.array(enc.ids + [eot], dtype=np.uint16))
                else:
                    skipped += 1
            batch.clear()

        for q, ans in examples:
            q, ans = clean(q), clean(ans)
            if not q or not ans or any(p in q.lower() for p in banned):
                skipped += 1
                continue
            batch.append(f"<|user|>{q}<|assistant|>{ans}")
            if len(batch) == 1000:
                flush()
        flush()
        return out, skipped

    stats = {}
    chunks = []
    for name, examples in [("facts", fact_examples(2 if a.test else 40)),
                           ("sums", sum_examples(2000 if a.test else 80_000)),
                           ("open", open_examples(300 if a.test else 0))]:
        out, skipped = encode(examples)
        stats[name] = {"examples": len(out), "tokens": int(sum(map(len, out))), "skipped": skipped}
        print(f"{name:6s} {len(out):>9,} examples | {stats[name]['tokens']:>12,} tokens | {skipped:,} skipped", flush=True)
        chunks += out

    random.Random(42).shuffle(chunks)
    n_val = max(1, len(chunks) // 50)
    for fname, part in [("sft_val_v2.bin", chunks[:n_val]), ("sft_train_v2.bin", chunks[n_val:])]:
        arr = np.concatenate(part)
        arr.tofile(f"data/processed/{fname}")
        print(f"Saved {fname}: {len(arr):,} tokens")
    with open("data/dataset_manifest_v2.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("Example:", tok.decode(chunks[0].tolist(), skip_special_tokens=False))


if __name__ == "__main__":
    main()
