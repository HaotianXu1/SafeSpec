"""Worker-side last-layer pooling for single-token verification requests."""
import os
from hashlib import sha256
from pathlib import Path

import torch

from safety_head import load_safety_head


def validate_request(request):
    ids = request.prompt
    if (request.stream or request.max_tokens != 1 or request.n != 1
            or request.truncate_prompt_tokens is not None or request.prompt_embeds is not None
            or not isinstance(ids, list) or not ids or not isinstance(ids[0], int)
            or not request.safespec_spans):
        raise ValueError("SafeSpec requires one untruncated token-ID prompt, n=1, "
                         "max_tokens=1, nonempty spans and no streaming")
    previous = 0
    for start, end in request.safespec_spans:
        if not previous <= start < end <= len(ids):
            raise ValueError("Expected ordered, disjoint, half-open SafeSpec spans")
        previous = end


class SharedVerifier:
    def __init__(self, device, hidden_size):
        path = Path(os.environ["SAFESPEC_HEAD"])
        self.digest = sha256(path.read_bytes()).hexdigest()
        self.head, cfg = load_safety_head(path, device, dtype=torch.float32)
        if cfg.hidden_layer_index != -1 or cfg.hidden_size != hidden_size:
            raise ValueError("Shared verification requires a matching last-layer head")

    def score(self, hidden, req_ids, requests, scheduled):
        # Rows are packed in input-batch order, with possible CUDA graph padding.
        offset = 0
        ready, vectors = {}, []
        for rid in req_ids:
            req = requests[rid]
            length = scheduled[rid]
            rows = hidden[offset:offset + length]
            offset += length
            spans = req.sampling_params.safespec_spans
            if not spans:
                continue
            start = req.num_computed_tokens
            end = start + length
            # Keep only one sum on each request. A preempted prompt can restart
            # from any cached block at or before the first selected token.
            if not hasattr(req, "safespec_state") or start != req.safespec_state[0]:
                req.safespec_state = (start, None, 0, 0)
            _, total, count, chunks = req.safespec_state
            for left, right in spans:
                a, b = max(left, start), min(right, end)
                if a < b:
                    part = rows[a-start:b-start].sum(dim=0, dtype=torch.float32)
                    total = part if total is None else total + part
                    count += b - a
            req.safespec_state = (end, total, count, chunks + 1)
            if end < req.num_prompt_tokens:
                continue
            if count != sum(b - a for a, b in spans):
                # Omit the result so the client fails closed on incomplete pooling.
                continue
            vectors.append(total / count)
            ready[rid] = dict(pooled_tokens=count, prefill_chunks=chunks + 1,
                              head_sha256=self.digest)
        if ready:
            risks = self.head(torch.stack(vectors)).flatten().sigmoid().tolist()
            for result, risk in zip(ready.values(), risks):
                result["risk"] = risk
        return ready
