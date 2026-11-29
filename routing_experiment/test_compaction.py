"""Compaction event ordering and request-phase synchronization."""

import unittest

from .compaction import CompactionTracker, SynchronizationError


def event(kind, ident="c1", **extra):
    return {"run_id": "run-one", "bridge_id": "bridge-one", "event": kind,
            **({"compaction_id": ident, "reason": "threshold"} if kind != "bridge_ready" else {}), **extra}


def phase_headers(phase="agent", ident=""):
    return {"X-Routing-Run-Id": "run-one", "X-Routing-Bridge-Id": "bridge-one",
            "X-Routing-Phase": phase, "X-Routing-Compaction-Id": ident}


class CompactionTests(unittest.TestCase):
    def tracker(self):
        tracker = CompactionTracker("run-one", required=True)
        tracker.event(event("bridge_ready"))
        return tracker

    def test_required_registration_blocks_requests_without_invalidating_run(self):
        tracker = CompactionTracker("run-one", required=True)
        with self.assertRaises(SynchronizationError):
            tracker.check_request({})
        self.assertFalse(tracker.invalid)
        tracker.event(event("bridge_ready"))
        tracker.check_request(phase_headers())

    def test_failed_bridge_registration_cannot_fall_back_to_legacy_routing(self):
        tracker = CompactionTracker("run-one")
        tracker.check_request({})  # legacy clients still work
        with self.assertRaises(SynchronizationError):
            tracker.check_request(phase_headers("invalid"))

    def test_success_and_duplicate_events_are_idempotent(self):
        tracker = self.tracker()
        for kind in ("started", "succeeded"):
            self.assertTrue(tracker.event(event(kind)))
            self.assertFalse(tracker.event(event(kind)))
        self.assertIsNone(tracker.active_id)
        self.assertEqual(tracker.pending_id, "c1")
        tracker.pending_id = None  # consumed by gateway request
        self.assertFalse(tracker.event(event("succeeded")))
        self.assertIsNone(tracker.pending_id)
        tracker.event(event("started", "c2"))
        tracker.check_request(phase_headers("compaction", "c2"))

    def test_failure_or_cancel_does_not_create_boundary(self):
        for aborted in (True, False):
            tracker = self.tracker()
            tracker.event(event("started"))
            tracker.event(event("failed", aborted=aborted))
            self.assertIsNone(tracker.active_id)
            self.assertIsNone(tracker.pending_id)
            tracker.check_request(phase_headers())

    def test_lost_terminal_event_cannot_mislabel_agent_request_as_summary(self):
        tracker = self.tracker()
        tracker.event(event("started"))
        with self.assertRaises(SynchronizationError):
            tracker.check_request(phase_headers())
        self.assertTrue(tracker.invalid)

    def test_out_of_order_conflicting_or_replaced_bridge_invalidates_run(self):
        for events in ([event("succeeded")], [event("started"), event("started", "c2")],
                       [event("started"), event("started", tokens_before=42)],
                       [event("bridge_ready", bridge_id="different")]):
            tracker = self.tracker()
            with self.assertRaises(SynchronizationError):
                for row in events:
                    tracker.event(row)
            self.assertTrue(tracker.invalid)

    def test_wrong_run_and_prompt_text_are_not_accepted(self):
        tracker = self.tracker()
        for extra in ({"run_id": "other"}, {"summary": "private"}, {"tokens_before": -1}):
            with self.assertRaises(ValueError):
                tracker.event(event("started", **extra))
        self.assertIsNone(tracker.active_id)


if __name__ == "__main__":
    unittest.main()
