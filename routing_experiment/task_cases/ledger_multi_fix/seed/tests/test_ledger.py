import unittest
from datetime import date

from ledger.ledger import Ledger
from ledger.parser import parse_lines

LINES = [
    "2026-01-01,pay,2000",
    "2026-01-15,food,-45.20",
    "2026-01-31,food,-10",
    "2026-02-01,rent,-900",
    "2026-02-10,Food,-4.80",
]


class LedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = Ledger(parse_lines(LINES))

    def test_total_balance(self) -> None:
        self.assertEqual(self.ledger.balance(), 200000 - 4520 - 1000 - 90000 - 480)

    def test_category_is_case_insensitive(self) -> None:
        self.assertEqual(self.ledger.balance(category="FOOD"), -4520 - 1000 - 480)
        self.assertEqual(self.ledger.balance(category="food"), -4520 - 1000 - 480)

    def test_date_range_is_inclusive(self) -> None:
        self.assertEqual(self.ledger.balance(start=date(2026, 1, 15), end=date(2026, 1, 31)),
                         -4520 - 1000)
        self.assertEqual(self.ledger.balance(end=date(2026, 2, 1)), 200000 - 4520 - 1000 - 90000)

    def test_categories_are_unique_and_sorted(self) -> None:
        self.assertEqual(self.ledger.categories(), ["food", "pay", "rent"])


if __name__ == "__main__":
    unittest.main()
