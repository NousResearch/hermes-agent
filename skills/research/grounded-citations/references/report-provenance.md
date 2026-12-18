# Report Provenance: Scope, Read State, Limitations, Receipts

Use this for research reports written to disk, parallel research, and any
deliverable whose reader must know how much of the evidence was actually read
and how independent it is. Chat answers rarely need it.

All fields below are optional additions to the ledger. A ledger written before
them loads, lists, renders and verifies exactly as before.

## 1. Scope the ledger to the report

```bash
S=~/.hermes/skills/research/grounded-citations/scripts/sources.py
R=~/reports/heat-pumps            # the report's own folder

python "$S" --report "$R" add https://example.com/a --title "A"
```

`--report DIR` keeps the ledger and a private manifest in `DIR/.citations/`
(created on first use, mode 0700). The profile ledger is untouched, so a second
report, or a `reset` for an unrelated chat answer, can never renumber or erase
this report's citations.

**Parallel writers.** Give each one `--report DIR --worker <name>`. Each writer
gets its own fragment, `DIR/.citations/fragments/<name>.json`, numbered
from `[1]`. Commands for one report take the same lock, so concurrent merges
cannot lose each other's draft records. Different reports remain independent.
The parent then merges:

```bash
python "$S" --report "$R" merge --rewrite lane1=lane1.md --rewrite lane2=lane2.md
# lane1: [1]->[1], [2]->[2]
# lane2: [1]->[2], [2]->[3]
```

Sources are merged by normalized URL, so a page both writers found becomes one
report id. Quotes, read events, classes and claims carry over. Each draft is
rewritten in one pass (no chained remaps), and only once: the manifest records
the draft path, so a later `--rewrite` of it is skipped even after the prose was
edited (its numbers are report ids by then, and converting them again would
point claims at other sources). A draft citing an id its fragment never
assigned fails with the ids named. The id map is kept in the manifest, and a
claim's resolving account is remapped together with its accounts. This also
remaps `[n]` references in worker annotations, but leaves verbatim quotes,
fenced code, URL array keys and tool diagnostics intact. Older `unavailable`
notes have no author marker; they are kept as literal errors. Use `read --note`
to explicitly author a new annotation. Overlapping origin groups join transitively. A later merge
can resolve an open claim but never replaces an existing report decision.

Draft paths and their symlink aliases refer to the same file. If a rewrite
was interrupted, retry it with the same worker and draft. The manifest records
the before and after fingerprints until the rewrite commits; if the draft
matches neither, the command refuses to guess. Recover a known worker-local
copy under a fresh path instead of converting the edited file again.

**Starting over.** `--report DIR reset` clears that report's ledger, worker
fragments, id maps and rewrite records. `--report DIR --worker NAME reset`
clears just that worker's fragment and its maps and rewrite records; sources
already merged into the report stay there. Neither command edits drafts. Use
fresh worker-local numbers before passing a draft to `--rewrite` again after
reset. Keep drafts outside the private `.citations/` store.

## 2. Record what was actually read

Pass the raw tool JSON to `ingest`; the entry shape decides the state:

| Tool result | State | Badge |
|---|---|---|
| `web_search` entry (`description` snippet) | `discovered` | search result only |
| `web_extract` entry with `[TRUNCATED]` footer | `partial` | read in part |
| `web_extract` entry with full content | `retrieved` | retrieved |
| `web_extract` entry with `error` (failed fetch, refused redirect) | `unavailable` | unavailable |

```bash
python "$S" --report "$R" ingest search.json --via web_search
python "$S" --report "$R" ingest extract.json --via web_extract
python "$S" --report "$R" read 4 --state partial --via browser_exec --note "paywall after first section"
```

The strongest read wins, so a later full fetch beats an earlier snippet. A
snippet followed by a failed fetch reads `unavailable — search result only`.
A matched `quote` adds `excerpt matched` to a partial or full read. Citing a
source never changes its badge. `verify` warns on any cited source whose
recorded reads never reached a full page, and `--strict` turns that warning
into a failure. Ledgers with no read events get no warning.

Local files: `input <path> --alias "<reader name>" --state retrieved|partial|discovered`.
Use `discovered` for a file you only listed with `search_files`; it is never
reported as read. The path stays in the private ledger, and the Sources block
shows `private:<hash> — <alias> (private input)`.

## 3. Classes, origins, disputes

```bash
python "$S" --report "$R" classify 1 2 3 --class vendor --reason "the vendor's own release"
python "$S" --report "$R" origin 2 3 --same-as 1 --reason "verbatim reprint of [1]"
python "$S" --report "$R" claim "Battery lasts 12 hours" --accounts 1,4 --reason "vendor says 12h, lab measured 9h"
python "$S" --report "$R" resolve C1 --by 4 --reason "lab method is published and repeatable"
```

Classes: `primary, government, academic, conference, vendor, news, community,
other`. Every classification, origin grouping, claim and resolution needs a
reason of at least two words. A claim needs at least two distinct accounts, and
it stays `unresolved` until `resolve` names one of those accounts. A claim
whose accounts share one origin is flagged as such.

## 4. Render and share

```bash
python "$S" --report "$R" limitations --cited-in draft.md
python "$S" --report "$R" receipt --cited-in draft.md
python "$S" --report "$R" publish draft.md --out report.md --limitations --receipt
```

- **Source limitations** shows independent origins vs sources, which copies
  were grouped and why, the class mix counted once per origin under the
  original's class (a reprint classed `news` does not turn one vendor release
  into news evidence; it flags evidence that is vendor-only), cited sources not
  fully read with their notes, and open claims with every account. When
  published, the Sources block also lists the origins and claim accounts the
  appendix names, so every reference in it resolves.
- **Inputs used** lists read public sources and private inputs by alias (cited
  ones are marked), gives only a count of files that were merely listed, and
  lists unresolved questions. It is built from recorded read events and
  citations, never from the session trace.
- **publish** verifies the composed document against the ledger in memory
  first. If verification fails, nothing is written and an existing `--out`
  stays exactly as it was. Otherwise the reader-safe copy replaces `--out` in
  one atomic step. One text policy covers every section (prose, titles,
  aliases, quotes, notes, claims and URLs). Public URLs (`http(s)://` in any
  case, or `//host.tld`) are read first and kept whole, parentheses included,
  so `?q=file:x.pdf` or `/wiki/A_(b)` survive and their public links keep
  working; only credentials are dropped and query or fragment values whose key
  looks secret (`token`, `key`, `sig`, `auth`, `session`, `code`, ...) become
  `REDACTED`. A markdown link or image keeps a public target and drops a local
  one to its label. Everywhere else any absolute local path (`~/x`,
  `/any/root/x`, `C:\x`, `C:/x`, `\\server\share`, `//server/share`) or
  `file:` URI becomes `[local path]`, also right after a delimiter such as
  `Path:`, `(` or a backtick. A citation marker glued to a URL (`?token=x[2]`)
  stays a citation. The ledger and manifest stay in `.citations/`.

## 5. Amend the brief mid-run

When the user narrows the research while it runs ("drop that site", "only
official sources"), amend the report's brief instead of starting over:

```bash
python "$S" --report "$R" brief --exclude vendor.example --reason "user removed this site" --draft draft.md
# brief revision 2: new retrieval paused
# retired [2] https://vendor.example/pricing (excluded: vendor.example)
# sections to recompute (no other section changes):
#   draft.md § Pricing: cites [2]
```

- Each amendment is a new revision in the report manifest, with the previous
  scope kept in its history. A report starts under an unrestricted revision 1.
  `--exclude SITE` (a host, which covers its subdomains, or `host/path`) adds
  to the exclusions; `--only SITE` replaces the allow-list. A reason of at
  least two words is required. `brief` with no flags shows the current
  revision, scope and queue.
- The amendment retires every source the new scope excludes, in the report
  ledger and in every worker fragment. Sources stay in the ledger with their
  ids, so nothing is renumbered.
- `add`, `ingest` and `input` refuse while the amendment is paused, for the
  parent and every worker. A worker's result from an excluded site that
  arrives later (a fragment merged after the change, or an `add` after
  `resume`) is quarantined on arrival and printed as such.
- Only the sections (markdown headings) of the given drafts that cite a
  retired source are queued. Leave every other section as it is.
- `verify` and `publish` fail on any citation of a retired source, and an
  open claim whose accounts include one is dropped from the appendix.
- After rewriting the queued sections, `resume` lifts the pause. It refuses,
  naming the sections, while any of them still cites a retired source.

### Follow the chat's `/research` brief

When the user scoped the research with `/research` in the chat, bind the
report to that chat once instead of repeating each change by hand:

```bash
python "$S" --report "$R" brief --session "${HERMES_SESSION_ID}" --draft draft.md
```

- From then on, every report command (parent or worker) first applies the
  newest approved brief revision: its `avoid` domains become exclusions and
  its `only` domains the allow-list, as the next report brief revision with
  the same retire, quarantine and requeue steps as above. Exclusions you
  added with `--exclude` stay; a domain the user takes off `avoid` again is
  un-retired.
- While the user edits the brief (`/research set`, before `approve`), `add`,
  `ingest`, `input` and `resume` refuse, as the web tools do.
- An approval that changes only the wording, not the domains, is recorded
  without pausing. A cancelled brief changes nothing in the report.
- A report that was never bound does not read the chat's brief at all.

