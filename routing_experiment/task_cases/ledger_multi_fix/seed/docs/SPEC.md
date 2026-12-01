# Ledger specification

The `ledger` package parses household spending records and reports totals.
The tests in `tests/` are the acceptance criteria. Do not change them.

## Amounts (`ledger/money.py`)

- Amounts are stored as integer cents.
- `parse_amount` accepts an optional leading `-`, one or more digits, and an
  optional fraction of one or two digits. `"3.5"` is 350 cents, `"3.05"` is
  305 cents, `"-0.5"` is -50 cents, and `"7"` is 700 cents. Anything else,
  including an empty string or three fraction digits, raises `ValueError`.
- `format_amount` always prints two fraction digits: 5 -> `"0.05"`,
  -1250 -> `"-12.50"`, 700 -> `"7.00"`.

## Lines (`ledger/parser.py`)

- A line is CSV: `date,category,amount[,note]`. The date is ISO `YYYY-MM-DD`.
- Fields follow CSV quoting rules, so a quoted note may contain commas:
  `2026-01-05,food,-12.50,"lunch, team"` has the note `lunch, team`.
- Categories are lowercased and stripped. Notes are stripped.
- Fewer than 3 fields or more than 4 fields raises `ValueError`.
- `parse_lines` skips blank lines and lines starting with `#`.

## Ledger (`ledger/ledger.py`)

- `balance(category, start, end)` sums matching entries.
- Category matching is case-insensitive.
- `start` and `end` are both inclusive dates; either may be omitted.

## Report (`ledger/report.py`)

- `monthly_totals` keys are `YYYY-MM` with a zero-padded month and are sorted
  chronologically.
- `render` prints one line per month: `YYYY-MM  <amount>`.

## Background reading

Read these files too, one file per read call. They are synthetic project
history and do not change the contract above.

- docs/history/history_1.md
- docs/history/history_2.md
- docs/history/history_3.md
