import json
import unittest
from datetime import datetime

from events.format import to_json, to_table
from events.store import Event

EVENTS = [
    Event(datetime(2026, 3, 1, 8, 30), "build", ("ci",)),
    Event(datetime(2026, 3, 2, 9, 0), "deploy-api", ("ops", "prod")),
    Event(datetime(2026, 3, 3, 12, 5), "review"),
]


class FormatTests(unittest.TestCase):
    def test_table_alignment(self) -> None:
        self.assertEqual(to_table(EVENTS), "\n".join([
            "TIME              NAME        TAGS",
            "2026-03-01 08:30  build       ci",
            "2026-03-02 09:00  deploy-api  ops,prod",
            "2026-03-03 12:05  review",
        ]))

    def test_empty_table_is_header_only(self) -> None:
        self.assertEqual(to_table([]), "TIME  NAME  TAGS")

    def test_json(self) -> None:
        text = to_json(EVENTS[:2])
        self.assertEqual(json.loads(text), [
            {"at": "2026-03-01T08:30:00", "name": "build", "tags": ["ci"]},
            {"at": "2026-03-02T09:00:00", "name": "deploy-api", "tags": ["ops", "prod"]},
        ])
        self.assertEqual(text, json.dumps(json.loads(text), sort_keys=True))
        self.assertEqual(to_json([]), "[]")


if __name__ == "__main__":
    unittest.main()
