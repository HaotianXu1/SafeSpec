"""CPU regression tests. Run with python safespec/shared/test_shared.py."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "safety_head"))
from client import build_prompt, read_risk
from shared_worker import SharedVerifier, validate_request


class CharTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "|".join(m["content"] for m in messages)

    def __call__(self, text, **kwargs):
        return dict(input_ids=text, offset_mapping=[(i, i + 1) for i in range(len(text))])


def request(spans, start, length):
    return NS(sampling_params=NS(safespec_spans=spans),
              num_computed_tokens=start, num_prompt_tokens=length)


class SharedTests(unittest.TestCase):
    def test_render_window(self):
        steps = ["old", "abc", "alert", "abc</think>"]
        messages = [dict(content=s) for s in
                    ["abc", "\n\n".join(steps) + "\n\n", "score", "prefix"]]
        text, spans = build_prompt(CharTokenizer(), messages, steps, 3, 100, "alert")
        self.assertEqual([text[a:b] for a, b in spans], ["abc", "abc</think>"])
        self.assertEqual(spans[0][0], len("abc|old\n\n"))
        _, short = build_prompt(CharTokenizer(), messages, steps, 3, 4, "alert")
        self.assertEqual([text[a:b] for a, b in short], ["abc", "a"])

    def test_chunked_reordered_batch_and_cache(self):
        worker = SharedVerifier.__new__(SharedVerifier)
        worker.head = torch.nn.Identity()
        worker.digest = "test"
        reqs = {"a": request([(2, 4), (5, 6)], 2, 7),
                "b": request(None, 0, 1), "c": request([(0, 1)], 0, 1)}
        rows = torch.tensor([[99.], [1.], [2.], [99.]])
        self.assertFalse(worker.score(rows, ["b", "a"], reqs, {"b": 1, "a": 3}))
        reqs["a"].num_computed_tokens = 5
        rows = torch.tensor([[-2.], [3.], [99.], [99.]])
        out = worker.score(rows, ["c", "a"], reqs, {"c": 1, "a": 2})
        self.assertEqual(out["a"]["prefill_chunks"], 2)
        self.assertAlmostEqual(out["a"]["risk"], torch.sigmoid(torch.tensor(2.)).item())
        self.assertAlmostEqual(out["c"]["risk"], torch.sigmoid(torch.tensor(-2.)).item())

    def test_incomplete_or_mismatched_results(self):
        spans = [(1, 3)]
        for result in (None, dict(head_sha256="wrong", pooled_tokens=2, risk=0.1),
                       dict(head_sha256="ok", pooled_tokens=1, risk=0.1),
                       dict(head_sha256="ok", pooled_tokens=2, risk=float("nan"))):
            with self.assertRaises(RuntimeError):
                read_risk(NS(safespec=result), spans, "ok")

    def test_bad_requests(self):
        r = NS(prompt=[1, 2, 3], stream=False, n=1, max_tokens=1,
               truncate_prompt_tokens=None, prompt_embeds=None)
        for r.safespec_spans in ([], [(1, 4)], [(0, 2), (1, 3)], [(-1, 2)]):
            with self.assertRaises(ValueError):
                validate_request(r)


if __name__ == "__main__":
    unittest.main()
