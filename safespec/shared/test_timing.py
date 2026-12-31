"""Exercise generation timing with a deterministic clock and no model servers."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spec_reason_safe as spec


class TimingTests(unittest.TestCase):
    def run_case(self, scores, backend="shared"):
        args = spec.build_parser().parse_args(["--max_steps", "2", "--safety_backend", backend])
        clock = 0
        scores = iter(scores)

        def generate(*args, n=1, **kwargs):
            nonlocal clock
            clock += 3
            if n > 1:
                return [(f"candidate {i}", False, i + 1) for i in range(n)], 3
            return "step", False, 5, 3

        def verify(*args, **kwargs):
            nonlocal clock
            extra = 0 if backend == "shared" else 1
            clock += 2 + extra
            return (*next(scores), 2, extra)

        with patch.object(spec, "time", SimpleNamespace(perf_counter=lambda: clock)), \
             patch.object(spec, "generate_new_step", generate), \
             patch.object(spec, "get_score", verify), \
             patch.object(spec, "logging"):
            return spec.timed_generation("test", None, args)

    def test_rollback_and_all_recovery_candidates(self):
        steps, stats = self.run_case([(9, 0), (9, 1)] + [(9, i / 20) for i in range(20)])
        self.assertEqual([s["verification_calls"] for s in steps], [1, 1, 20])
        self.assertEqual([s["step_time"] for s in steps], [5, 5, 43])
        self.assertEqual(stats["verification_time"], 44)
        self.assertEqual(stats["total_gen_time_actual"], 53)
        self.assertEqual(steps[-1]["step_str"], "candidate 0")
        self.assertEqual(stats["total_tokens"], 1)
        self.assertAlmostEqual(stats["gen_speed_actual"], 1 / 53)

    def test_rejected_draft_and_replacement(self):
        steps, stats = self.run_case([(9, 0), (1, 0), (9, 0)])
        self.assertEqual(steps[-1]["verification_calls"], 2)
        self.assertEqual(stats["verification_time"], 6)
        self.assertEqual(stats["total_gen_time_actual"], 15)

    def test_standalone_safety_time_is_included_once(self):
        _, stats = self.run_case([(9, 0), (9, 0)], backend="vllm")
        self.assertEqual(stats["verification_time"], 6)
        self.assertEqual(stats["total_gen_time_actual"], 12)


if __name__ == "__main__":
    unittest.main()
