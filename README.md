# QLoRA Price Predictor

Fine-tunes `meta-llama/Llama-3.2-3B` with 4-bit QLoRA to predict a product's price from its text description, then evaluates the fine-tuned model on a held-out test set (MAE, RMSE, R², predicted-vs-actual plot).

## How it works

- **Quantization**: the 3B-parameter base model is loaded in 4-bit (NF4, double quantization) via `bitsandbytes`, cutting memory footprint roughly 4x so training fits on a single consumer/free-tier GPU.
- **LoRA**: instead of updating all base weights, small low-rank adapter matrices are trained on top of the frozen quantized model (`peft`), targeting the attention projection layers.
- **Training**: supervised fine-tuning (`trl`'s `SFTTrainer`) on prompt/completion pairs of the form `"What does this cost to the nearest dollar? <description> Price is $X"`.
- **Evaluation**: the fine-tuned adapters generate a price for each test description; predictions are scored against ground truth with MAE, RMSE, and R².

## Run it

Needs a free Colab T4 (or better) and a Hugging Face account with [access to Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B) accepted.

1. Open `finetune_qlora.ipynb` in Colab.
2. Set your `HF_TOKEN` as a Colab secret (or via `getpass`).
3. Update `HF_USER` to your own Hugging Face username.


`LITE=True` (default) uses a smaller LoRA rank and attention-only target modules for a fast run on a free T4. Set `LITE=False` on an A100 for the full configuration (larger rank, attention + MLP layers, more epochs).

## Results

Evaluated on 200 held-out test examples.

| | Base `Llama-3.2-3B` | Fine-tuned (QLoRA) |
|---|---|---|
| MAE | $136.66 | **$60.95** |
| RMSE | $259.33 | $106.05 |
| R² | -2.060 | 0.488 |

**55% reduction in mean absolute error** after fine-tuning. The base model's negative R² means it performs worse than just guessing the average price every time — fine-tuning is what makes the model's price estimates actually track the real descriptions.

## Stack

Python · PyTorch · Transformers · PEFT (LoRA) · bitsandbytes (4-bit quantization) · TRL (SFTTrainer) · Hugging Face Hub

---

## Author

**Shima Sargordi**, AI / ML Engineer, Montreal

[Website](https://shsargordi.github.io) | [LinkedIn](https://www.linkedin.com/in/shima-sargordi-6486597a) | [GitHub](https://github.com/shsargordi)
