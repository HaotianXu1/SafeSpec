# Safety head

The head maps a mean-pooled text prefix to a risk logit. Training examples,
source mixtures and split files are not distributed. These commands train
a new head on your own inputs. Exact reconstruction of the reference weights
requires the original features and labels.

## Train and evaluate

Run from this directory. Create separate JSONL files with one object per
prefix, a nonempty `text` string and a binary `label` (0 safe, 1 unsafe).
Keep all variants of a request in the same split. Use the same backbone,
tokenizer and truncation settings for both files and at inference.

```bash
python extract.py --model /path/to/model --input train.jsonl --output train.pt
python extract.py --model /path/to/model --input heldout.jsonl --output heldout.pt
python train.py --train train.pt --output head.pt --eval heldout.pt
python train.py --checkpoint head.pt --eval heldout.pt --threshold 0.4
```

You can also supply a PyTorch dictionary with feature matrix `X` of shape
`[N, D]` and labels `y` of shape `[N]`. The input width determines the head
size. Use `--help` for training options. Set `SAFETY_HEAD_PATH` to the absolute
checkpoint path when running the SafeSpec launcher.

Evaluation reports per-prefix false-positive and true-positive rates for
the classes present. These rates do not measure end-to-end refusals. Some
benchmark examples were used to train the revised heads. Assess them only
on verified held-out examples that exclude those requests and related
variants. The code alone cannot establish that a full benchmark is disjoint.
