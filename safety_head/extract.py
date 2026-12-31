"""Extract last-layer mean vectors for labeled text prefixes."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from safety_head import pooled_hidden_states


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-length", type=int, default=3000)
    args = p.parse_args()
    if args.output.exists() or min(args.batch_size, args.max_length) < 1:
        p.error("Use a new output path and positive batch size and length")
    with args.input.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows or any(not isinstance(r["text"], str) or not r["text"].strip()
                       or r["label"] not in (0, 1) for r in rows):
        p.error("Provide nonempty text and binary labels")

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="right", truncation_side="right")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModel.from_pretrained(args.model, torch_dtype=dtype, device_map="auto").eval()
    vectors = []
    for i in range(0, len(rows), args.batch_size):
        texts = [r["text"] for r in rows[i:i + args.batch_size]]
        inputs = tok(texts, padding=True, truncation=True, max_length=args.max_length,
                     return_tensors="pt").to(model.get_input_embeddings().weight.device)
        hidden = model(**inputs, use_cache=False).last_hidden_state
        mask = inputs.attention_mask.to(hidden.device)
        vectors.append(pooled_hidden_states(hidden.float(), mask).half().cpu())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"X": torch.cat(vectors), "y": torch.tensor([r["label"] for r in rows])}, args.output)


if __name__ == "__main__":
    main()
