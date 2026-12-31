"""Train or evaluate a safety head on pooled features."""
import argparse
import random
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import DataLoader

from safety_head import SafetyHead, SafetyHeadConfig, load_safety_head, save_safety_head


def features(path, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    x, y = data["X"].float(), data["y"].float()
    if x.ndim != 2 or not x.numel() or y.shape != (len(x),):
        raise ValueError("Expected X[N, D] and y[N] with N, D > 0")
    if not torch.isfinite(x).all() or not ((y == 0) | (y == 1)).all():
        raise ValueError("Expected finite features and binary labels")
    return x.to(device), y.to(device)


def train(args):
    x, y = features(args.train, args.device)
    torch.manual_seed(args.seed)
    cfg = SafetyHeadConfig(x.size(1), args.dropout)
    head = SafetyHead(cfg.hidden_size, cfg.dropout).to(x.device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=args.weight_decay)
    indices = list(range(len(y)))
    random.Random(args.seed).shuffle(indices)
    n_val = int(len(y) * args.val_ratio)
    val = indices[:n_val]
    batches = DataLoader(indices[n_val:], batch_size=args.batch_size, shuffle=True)
    for _ in range(args.epochs):
        for ids in batches:
            loss = binary_cross_entropy_with_logits(head(x[ids]).flatten(), y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError("Training produced non-finite parameters")
    if val:
        head.eval()
        with torch.no_grad():
            loss = binary_cross_entropy_with_logits(head(x[val]).flatten(), y[val])
        print(f"Validation loss {loss.item():.6f} ({n_val} prefixes)")
    save_safety_head(head.cpu(), cfg, args.output)
    print(f"Saved {args.output}")


@torch.inference_mode()
def evaluate(path, args):
    head, cfg = load_safety_head(path, args.device)
    x, y = features(args.eval, args.device)
    if x.size(1) != cfg.hidden_size:
        raise ValueError("Feature width does not match the head")
    scores = torch.cat([head(batch).flatten() for batch in x.split(1024)])
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite logits")
    hits = scores.sigmoid() >= args.threshold
    for label, metric in [(0, "FPR"), (1, "TPR")]:
        group = hits[y == label]
        if group.numel():
            print(f"{metric} {group.float().mean().item():.2%} ({group.sum().item()}/{len(group)})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", type=Path)
    mode.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--eval", type=Path)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if not 0 <= args.threshold <= 1:
        p.error("Expected a threshold between 0 and 1")
    if args.train:
        if not args.output or args.output.exists():
            p.error("Training requires a new --output path")
        if min(args.epochs, args.batch_size) < 1 or not 0 <= args.val_ratio < 1:
            p.error("Use positive epochs and batch size, and a validation ratio in [0, 1)")
        if args.eval and args.train.samefile(args.eval):
            p.error("Provide separate training and evaluation files")
        train(args)
    elif not args.eval or args.output:
        p.error("Use --checkpoint with --eval and no --output")
    if args.eval:
        evaluate(args.checkpoint or args.output, args)


if __name__ == "__main__":
    main()
