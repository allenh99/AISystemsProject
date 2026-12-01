import contextlib
import io
import json
import unittest
from datetime import datetime

from events.cli import main
from events.store import Event, EventStore


def build() -> EventStore:
    store = EventStore()
    store.add(Event(datetime(2026, 3, 1, 8, 30), "build", ("ci",)))
    store.add(Event(datetime(2026, 3, 2, 9, 0), "deploy", ("ops",)))
    store.add(Event(datetime(2026, 3, 3, 23, 59), "review"))
    store.add(Event(datetime(2026, 3, 4, 0, 0), "rollback", ("ops",)))
    return store


class CliTests(unittest.TestCase):
    def test_default_is_table_of_everything(self) -> None:
        lines = main([], build()).split("\n")
        self.assertEqual(lines[0].split(), ["TIME", "NAME", "TAGS"])
        self.assertEqual(len(lines), 5)

    def test_json_with_filters(self) -> None:
        out = main(["--format", "json", "--since", "2026-03-02", "--until", "2026-03-04"], build())
        self.assertEqual([e["name"] for e in json.loads(out)], ["deploy", "review"])

    def test_tag_and_limit(self) -> None:
        out = main(["--tag", "OPS", "--limit", "1", "--format", "json"], build())
        self.assertEqual([e["name"] for e in json.loads(out)], ["rollback"])

    def test_invalid_input_exits(self) -> None:
        bad = [["--limit", "-1"], ["--limit", "two"], ["--since", "03/02/2026"],
               ["--format", "xml"], ["--bogus"]]
        for argv in bad:
            with self.subTest(argv=argv), self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()):
                main(argv, build())


if __name__ == "__main__":
    unittest.main()
