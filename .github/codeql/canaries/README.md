# CodeQL detection canaries

Small pieces of code that are wrong on purpose, and correct look-alikes next to them. They
test the CodeQL setup itself: a scan that stops flagging an `EXPECT ALERT` case, or starts
flagging an `EXPECT CLEAN` case, has drifted.

Nothing here is imported, built, shipped or run. The regular scan ignores this directory
(`paths-ignore` in `.github/workflows/codeql.yml`), so the canaries never appear as alerts.
`.github/workflows/codeql-canaries.yml` scans with the directory included, uploads nothing,
and fails if any case gives the wrong result.

## Markers

`scripts/ci/check_codeql_canaries.py` reads one marker per case, from a comment or docstring:

| Marker | Meaning |
|---|---|
| `EXPECT ALERT: why` | Some query must report a result between this marker and the next |
| `EXPECT ALERT (py/tarslip): why` | That query must report it |
| `EXPECT ALERT (sink: utils/files.py): why` | The result is reported in that file, on a path that starts in this case |
| `EXPECT ALERT (only: windows): why` | Expected only in the scan whose category ends in `-windows`; clean elsewhere |
| `EXPECT CLEAN: why` | No query may report a result here |

Options combine with `;`, as in `EXPECT ALERT (py/tarslip; only: windows)`.

## Layout

One directory per CodeQL language, named as in the workflow matrix. The Actions canary is a
workflow file, and CodeQL only reads workflows from `.github/workflows`, so the canary run
copies it there for the length of the scan.

## Adding a case

Add the function and its marker, then run the canary workflow (`gh workflow run
codeql-canaries.yml --ref <branch>`). A change to a query, model, suite or to `codeql.yml`
should come with a case that fails without it.
