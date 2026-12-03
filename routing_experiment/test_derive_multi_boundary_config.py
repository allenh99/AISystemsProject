"""Offline checks for multi-boundary calibration derivation."""

import unittest

from .derive_multi_boundary_config import derive_boundaries, split_segments


def call(kind, prompt, output, *, boundary=False, cached=0, write=0, status="completed"):
    return {"kind": kind, "prompt_tokens": prompt, "completion_tokens": output,
            "cached_tokens": cached, "cache_write_tokens": write, "status": status,
            "first_post_compaction": boundary}


class MultiBoundaryDerivationTests(unittest.TestCase):
    def test_segments_include_trailing_compaction_calls(self):
        summary = {"calls": [
            call("agent", 80, 1),
            call("agent", 100, 2, boundary=True),
            call("agent", 110, 3),
            call("compaction", 120, 4),
            call("agent", 90, 5, boundary=True),
            call("compaction", 95, 6),
            call("agent", 96, 7, status="incomplete"),
        ]}
        segments = split_segments(summary)
        self.assertEqual([[row["kind"] for row in segment] for segment in segments],
                         [["agent", "agent", "compaction"], ["agent", "compaction"]])

    def test_turn_alignment_compaction_turn_and_min_attempt_cutoff(self):
        def segments(offset):
            return [
                [call("agent", 100 + offset, 10, boundary=True, cached=50),
                 call("agent", 120 + offset, 20, cached=60),
                 call("compaction", 130 + offset, 5, cached=0, write=65)],
                [call("agent", 90 + offset, 8, boundary=True, cached=45),
                 call("compaction", 100 + offset, 4, write=50)],
            ]
        attempts = [(tag, segments(offset)) for tag, offset in
                    (("a", 0), ("a", 2), ("b", 10), ("b", 12))]
        # A third boundary is reached by only one provider and must be cut off.
        attempts[0][1].append([call("agent", 70, 2, boundary=True)])
        boundaries = derive_boundaries(attempts, ("a", "b"), min_attempts=2)
        self.assertEqual(len(boundaries), 2)
        self.assertEqual(boundaries[0]["attempts"], 4)
        self.assertEqual([turn["kind"] for turn in boundaries[0]["turns"]],
                         ["agent", "agent", "compaction"])
        self.assertEqual(boundaries[0]["turns"][0]["input_delta_tokens"], 0)
        self.assertEqual(boundaries[0]["turns"][1]["input_delta_tokens"], 20)
        self.assertEqual(boundaries[1]["turns"][-1]["kind"], "compaction")
        self.assertEqual(set(boundaries[0]["turns"][0]["cached_fraction"]), {"a", "b"})


if __name__ == "__main__":
    unittest.main()
