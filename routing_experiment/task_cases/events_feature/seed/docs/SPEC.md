# Events specification

Implement the three stubs that raise `NotImplementedError`:
`EventStore.query` in `events/store.py`, `to_table` and `to_json` in
`events/format.py`, and `main` in `events/cli.py`. The tests in `tests/` are
the acceptance criteria. Do not change them. Use only the standard library.

## Querying (`EventStore.query`)

- Return matching events sorted by `at`, oldest first. Events with the same
  `at` keep the order in which they were added.
- `tag`: keep only events that have this tag, compared case-insensitively.
- `since`: keep events with `at >= since`. `until`: keep events with
  `at < until`. Either may be omitted.
- `limit`: after filtering, keep only the newest `limit` events, still
  returned oldest first. `limit=0` returns an empty list. A negative limit
  raises `ValueError`.
- `query` must not change the store.

## Table format (`to_table`)

- Columns, in order: `TIME`, `NAME`, `TAGS`.
- `TIME` is `at` formatted as `%Y-%m-%d %H:%M`. `TAGS` is the tags joined by
  `,` with no spaces, or empty when there are none.
- Each column is left-aligned and padded to the width of its widest cell,
  header included. Columns are separated by two spaces.
- Trailing spaces are removed from every line. Lines are joined with `\n`
  and there is no trailing newline.
- With no events, the output is only the header line, `TIME  NAME  TAGS`.

## JSON format (`to_json`)

- A JSON array with one object per event, in the given order. Each object has
  `at` (ISO 8601 via `datetime.isoformat()`), `name`, and `tags` (a list).
- Serialize with `json.dumps(..., sort_keys=True)` and default separators.

## Command line (`main`)

- `main(argv, store)` parses `argv` with `argparse` and returns the rendered
  string. It does not print.
- Options: `--tag TAG`, `--since YYYY-MM-DD`, `--until YYYY-MM-DD`,
  `--limit N`, `--format {table,json}` (default `table`).
- Dates mean midnight at the start of that day.
- Invalid input exits through argparse (`SystemExit`): an unknown option, a
  bad date, a non-integer or negative `--limit`, or an unknown format.

## Background reading

Read these files too, one file per read call. They are synthetic project
history and do not change the contract above.

- docs/history/history_1.md
- docs/history/history_2.md
- docs/history/history_3.md
