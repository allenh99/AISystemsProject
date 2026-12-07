import unittest
from datetime import datetime

from events.store import Event, EventStore


def build() -> EventStore:
    store = EventStore()
    store.add(Event(datetime(2026, 3, 2, 9, 0), "deploy", ("Ops", "prod")))
    store.add(Event(datetime(2026, 3, 1, 8, 30), "build", ("ci",)))
    store.add(Event(datetime(2026, 3, 2, 9, 0), "notify", ("ops",)))
    store.add(Event(datetime(2026, 3, 4, 17, 45), "rollback", ("OPS", "prod")))
    store.add(Event(datetime(2026, 3, 3, 12, 0), "review"))
    return store


class QueryTests(unittest.TestCase):
    def test_sorted_oldest_first_with_stable_ties(self) -> None:
        names = [e.name for e in build().query()]
        self.assertEqual(names, ["build", "deploy", "notify", "review", "rollback"])

    def test_tag_is_case_insensitive(self) -> None:
        self.assertEqual([e.name for e in build().query(tag="ops")], ["deploy", "notify", "rollback"])
        self.assertEqual([e.name for e in build().query(tag="PROD")], ["deploy", "rollback"])

    def test_since_inclusive_until_exclusive(self) -> None:
        events = build().query(since=datetime(2026, 3, 2, 9, 0), until=datetime(2026, 3, 4, 17, 45))
        self.assertEqual([e.name for e in events], ["deploy", "notify", "review"])

    def test_limit_keeps_newest_but_returns_oldest_first(self) -> None:
        self.assertEqual([e.name for e in build().query(limit=2)], ["review", "rollback"])
        self.assertEqual([e.name for e in build().query(tag="ops", limit=2)], ["notify", "rollback"])
        self.assertEqual(build().query(limit=0), [])
        with self.assertRaises(ValueError):
            build().query(limit=-1)

    def test_query_does_not_mutate_store(self) -> None:
        store = build()
        before = store.all()
        store.query(limit=1)
        self.assertEqual(store.all(), before)


if __name__ == "__main__":
    unittest.main()
