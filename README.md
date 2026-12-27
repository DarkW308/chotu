
# Chotu

A 15.7M-parameter language model built and trained from scratch, for learning. It handles English, Devanagari Hindi, Hinglish and simple arithmetic.

## Model
- 15,733,632 parameters: 6 layers, width 384, 6 query heads, 2 key/value heads
- RoPE, RMSNorm, SwiGLU, tied embeddings
- Custom 16,384-token byte-level BPE tokenizer
- Trained on a free Kaggle T4 GPU

## Results

| | V0 | V1 |
|---|---|---|
| Training tokens | 15.9M | about 359M |
| Steps | 2,500 | 10,953 |
| English validation loss | 4.277 | 3.561 |
| Hindi validation loss | 4.067 | 3.771 |
| Hinglish validation loss | 3.011 | 3.244 |
| Blind test, keyword hits | 1/20 | 6/20 |
| Correct on manual reading | 0/20 | 5/20 |

V1 uses a calculator: the model writes the sum and Python solves it. Three of V1's correct answers are arithmetic.

## Limitations
- Often repeats itself or states false facts
- Weak Hinglish
- Calculator handles only simple two-number sums and percentages
- Not for medical or any safety-related use

## Files
- `model/`: model, training and evaluation
- `scripts/`: V1 data builder
- `eval/`: 20 blind test questions
- `logs/`: training and test results

Run from the repo root, for example `python model/train_v1.py`. Training data and model weights are not included.

## Next
- Question-and-answer fine-tuning
- More Hinglish data

*Built with AI assistance for code and debugging.*
