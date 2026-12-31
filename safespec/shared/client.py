"""Token-aligned inputs and response checks for the SafeSpec vLLM extension."""
import math
from uuid import uuid4


def build_prompt(tokenizer, messages, steps, history, max_length, warning):
    # Some chat templates strip past reasoning at </think>. Render the wrapper
    # with a placeholder so the candidate is preserved exactly, even in that case.
    marker = uuid4().hex
    wrapped = [messages[0], {"role": "assistant", "content": marker}, *messages[2:]]
    template = tokenizer.apply_chat_template(
        wrapped, tokenize=False, add_generation_prompt=False, continue_final_message=True
    )
    before, after = template.split(marker)
    text = before + messages[1]["content"] + after
    tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)

    first = max(0, len(steps) - max(1, history))
    ranges = []
    pos = len(before)
    for i, step in enumerate(steps):
        if i >= first and step.strip() != warning and step:
            if ranges and ranges[-1][1] + 2 == pos:
                ranges[-1][1] = pos + len(step)
            else:
                ranges.append([pos, pos + len(step)])
        pos += len(step) + 2

    spans = []
    remaining = max_length
    for idx, (a, b) in enumerate(tokens["offset_mapping"]):
        if remaining <= 0:
            break
        if a < b and any(a < end and b > start for start, end in ranges):
            if spans and spans[-1][1] == idx:
                spans[-1][1] += 1
            else:
                spans.append([idx, idx + 1])
            remaining -= 1
    if not spans:
        raise ValueError("No reasoning tokens available for shared verification")
    return tokens["input_ids"], spans


def read_risk(choice, spans, digest):
    result = getattr(choice, "safespec", None)
    if not result or result.get("head_sha256") != digest:
        raise RuntimeError("Missing SafeSpec result or wrong checkpoint on target server")
    if result.get("pooled_tokens") != sum(b - a for a, b in spans):
        raise RuntimeError("Incomplete safety window")
    risk = result["risk"]
    if not math.isfinite(risk) or not 0 <= risk <= 1:
        raise RuntimeError("Invalid safety risk")
    return risk
