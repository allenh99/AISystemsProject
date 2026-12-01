import unittest

from ledger.money import format_amount, parse_amount


class MoneyTests(unittest.TestCase):
    def test_parse_amount_fractions(self) -> None:
        self.assertEqual(parse_amount("12.50"), 1250)
        self.assertEqual(parse_amount("3.5"), 350)
        self.assertEqual(parse_amount("3.05"), 305)
        self.assertEqual(parse_amount("7"), 700)

    def test_parse_amount_negative(self) -> None:
        self.assertEqual(parse_amount("-0.5"), -50)
        self.assertEqual(parse_amount(" -12.25 "), -1225)

    def test_parse_amount_rejects_bad_input(self) -> None:
        for bad in ("", "abc", "1.234", "1.", "-", "1.2.3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_amount(bad)

    def test_format_amount_two_digits(self) -> None:
        self.assertEqual(format_amount(5), "0.05")
        self.assertEqual(format_amount(-1250), "-12.50")
        self.assertEqual(format_amount(700), "7.00")
        self.assertEqual(format_amount(0), "0.00")


if __name__ == "__main__":
    unittest.main()
