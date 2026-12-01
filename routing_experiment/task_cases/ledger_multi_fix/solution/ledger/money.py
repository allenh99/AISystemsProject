"""Money helpers. Amounts are stored as integer cents."""


def parse_amount(text: str) -> int:
    """Parse a decimal amount such as "12.50", "-3.5" or "7" into integer cents."""
    text = text.strip()
    if not text:
        raise ValueError("empty amount")
    negative = text.startswith("-")
    if negative:
        text = text[1:]
    whole, dot, frac = text.partition(".")
    if not whole.isdigit() or (dot and not frac) or (frac and not frac.isdigit()) or len(frac) > 2:
        raise ValueError(f"invalid amount: {text!r}")
    cents = int(whole) * 100 + int(frac.ljust(2, "0") or 0)
    return -cents if negative else cents


def format_amount(cents: int) -> str:
    """Format integer cents with two decimals, for example -1250 -> "-12.50"."""
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return f"{sign}{cents // 100}.{cents % 100:02d}"
