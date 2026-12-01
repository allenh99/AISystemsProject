import unittest

from ledger.ledger import Ledger
from ledger.parser import parse_lines
from ledger.report import monthly_totals, render

LINES = [
    "2025-12-24,gifts,-80",
    "2026-09-03,food,-12.05",
    "2026-10-01,pay,1500",
    "2026-10-02,food,-0.5",
]


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = Ledger(parse_lines(LINES))

    def test_months_are_zero_padded_and_chronological(self) -> None:
        self.assertEqual(monthly_totals(self.ledger),
                         [("2025-12", -8000), ("2026-09", -1205), ("2026-10", 149950)])

    def test_render(self) -> None:
        self.assertEqual(render(self.ledger),
                         "2025-12  -80.00\n2026-09  -12.05\n2026-10  1499.50")


if __name__ == "__main__":
    unittest.main()
