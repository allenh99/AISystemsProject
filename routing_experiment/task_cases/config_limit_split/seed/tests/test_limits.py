import unittest

from limits import resolve_limit


class ResolveLimitTests(unittest.TestCase):
    def test_override_wins_over_configured(self) -> None:
        self.assertEqual(resolve_limit(configured=6, override=8), 8)

    def test_configured_wins_over_default(self) -> None:
        self.assertEqual(resolve_limit(configured=5), 5)

    def test_zero_is_a_real_value(self) -> None:
        self.assertEqual(resolve_limit(configured=0), 0)
        self.assertEqual(resolve_limit(configured=6, override=0), 0)

    def test_default_and_negative_values(self) -> None:
        self.assertEqual(resolve_limit(), 12)
        with self.assertRaises(ValueError):
            resolve_limit(override=-1)


if __name__ == "__main__":
    unittest.main()
