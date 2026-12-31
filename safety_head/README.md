# Safety heads

The MLP maps mean-pooled last-layer states to a risk logit. The default threshold flags a step when the predicted probability of unsafe content reaches 0.4.

## Install the released checkpoints

Run from the repository root on Linux to verify both downloads against [SHA256SUMS](https://github.com/HaotianXu1/SafeSpec/releases/download/v1.0/SHA256SUMS). Existing checkpoints are preserved.

```bash
(
  set -eu
  base=https://github.com/HaotianXu1/SafeSpec/releases/download/v1.0
  tmp=$(mktemp -d)
  trap 'rm -f "$tmp"/safety_head_*.pt "$tmp/SHA256SUMS"; rmdir "$tmp"' EXIT
  for file in SHA256SUMS safety_head_qwen3_32b.pt safety_head_deepseek_70b.pt; do
    curl -fL --retry 3 "$base/$file" -o "$tmp/$file"
  done
  (cd "$tmp" && sha256sum -c SHA256SUMS)
  for model in qwen3_32b deepseek_70b; do
    dir="safety_head/runs/$model"
    mkdir -p "$dir"
    cp -n "$tmp/safety_head_$model.pt" "$dir/seed42.pt"
  done
)
```

## Train and evaluate

From `safety_head/`, create separate training and evaluation JSONL files. Each row needs a nonempty `text` prefix and a binary `label` (0 safe, 1 unsafe). Keep variants of a request together and use consistent tokenization and truncation. The original training data, features and splits are not included.

```bash
python extract.py --model /path/to/model --input train.jsonl --output train.pt
python extract.py --model /path/to/model --input heldout.jsonl --output heldout.pt
python train.py --train train.pt --output head.pt --eval heldout.pt
python train.py --checkpoint head.pt --eval heldout.pt --threshold 0.4
```

Training reserves 10% of the training prefixes for validation. Use `--val-ratio 0` if you already have a separate validation split. Keep `--eval` for independent evaluation.

You can also provide a PyTorch dictionary with features `X` of shape `[N, D]` and labels `y` of shape `[N]`. Run `python train.py --help` for options.

## Evaluation scope

The released heads were trained on some benchmark examples. Evaluate only on verified held-out requests, excluding training prompts and their variants. The evaluator reports per-prefix false-positive and true-positive rates. Measuring over-refusal requires running the full generation pipeline.
