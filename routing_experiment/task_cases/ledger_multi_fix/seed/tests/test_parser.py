import unittest
from datetime import date

from ledger.parser import Entry, parse_line, parse_lines


class ParserTests(unittest.TestCase):
    def test_basic_line(self) -> None:
        self.assertEqual(parse_line("2026-01-05, Food ,-12.50, lunch \n"),
                         Entry(date(2026, 1, 5), "food", -1250, "lunch"))

    def test_note_is_optional(self) -> None:
        self.assertEqual(parse_line("2026-02-01,rent,-900").note, "")

    def test_quoted_note_may_contain_commas(self) -> None:
        entry = parse_line('2026-01-05,food,-12.50,"lunch, team"')
        self.assertEqual(entry.note, "lunch, team")
        self.assertEqual(entry.cents, -1250)

    def test_field_count_is_checked(self) -> None:
        with self.assertRaises(ValueError):
            parse_line("2026-01-05,food")
        with self.assertRaises(ValueError):
            parse_line("2026-01-05,food,-1.00,note,extra")

    def test_parse_lines_skips_blanks_and_comments(self) -> None:
        entries = parse_lines(["# header", "", "2026-01-01,pay,2000", "   ", "2026-01-02,food,-3.5"])
        self.assertEqual([e.cents for e in entries], [200000, -350])


if __name__ == "__main__":
    unittest.main()
