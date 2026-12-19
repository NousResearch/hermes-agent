# Documentation drift recipe

`scripts/docs_drift.py` reads an approved release list and a folder of exported help content and writes a review report. It opens help files read-only.

## Release list

```json
{
  "releases": [
    {"id": "R-12", "status": "released", "date": "2026-11-20", "source": "https://example.com/changelog#r12",
     "changes": [{"id": "upload-limit", "summary": "Upload limit raised", "old": "100 MB", "new": "250 MB",
                  "match": ["100MB"]}]},
    {"id": "R-13", "status": "announced", "date": "2027-01-15", "source": "https://example.com/blog/roadmap",
     "changes": [{"id": "legacy-api", "summary": "Legacy API retired", "old": "v1 API", "new": "v2 API"}]}
  ]
}
```

| `status` | Result |
|---|---|
| `released` | `rewrite`: before passage, proposed after passage (old phrase replaced by `new`) |
| `announced`, `planned` | `watch`: passage listed, no after passage |
| `reverted` (or anything else) | ignored |

A released change without `new` (a removed feature) still produces a rewrite finding, with no proposed passage and an uncertainty note asking the owner to draft one.

Matching is case-insensitive, tolerant of spacing (`100 MB` also matches `100MB`; list other spellings such as `100 megabytes` in `match`), and anchored so `100 MB` does not match inside `1100 MB`.

## Help export

Any folder of `.md`, `.markdown`, `.mdx`, `.txt`, `.html` or `.htm` files. Markdown headings (`#` to `######`) and HTML `<h1>`–`<h6>` build the heading path (`Uploads > Limits`); paragraphs, list items, table cells and block quotes are the passages.

## Owners

Optional JSON mapping a glob on the page path to an owner. The first matching glob wins; otherwise `unassigned`.

```json
{"faq.*": "support-docs", "api/*": "developer-docs"}
```

## Reruns

`--state <file>` stores one fingerprint per finding (change, release status, page, heading, passage text). A rerun reports only new or changed findings and prints how many were suppressed and how many earlier findings no longer appear (resolved). A release moving from `announced` to `released` changes its fingerprint, so the watch item comes back as a rewrite proposal.
