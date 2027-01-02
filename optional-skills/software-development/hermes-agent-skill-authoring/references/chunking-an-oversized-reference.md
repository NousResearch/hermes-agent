# Chunking an oversized reference file

Depth for the always-on rules in SKILL.md's "Size Limits" section.

Covers the case where a SUPPORTING file — `references/*.md`, `templates/`, `scripts/` — is over the write caps and must be split into a numbered chunk set. Trimming an oversized `SKILL.md` is a different job; see `references/trimming-an-oversized-skill.md`.

## Two caps apply to supporting files, not only to SKILL.md

`tools/skill_manager_tool.py` defines both:

- `MAX_SKILL_CONTENT_CHARS = 100_000` — enforced by `_validate_content_size()`, which is applied to supporting files as well as `SKILL.md`. A `skill_manage(action='write_file')` whose RESULT exceeds it is refused.
- `MAX_SKILL_FILE_BYTES = 1_048_576` — a separate byte cap.

**For Markdown the CHAR cap binds first, so a byte-only reading of an over-limit file is wrong.** A file at 810,852 chars / 813,089 bytes is comfortably under the byte cap and still cannot be written. Measure BOTH and size the chunks against the char cap; leave a margin under it because the chunk also carries a provenance header.

A supporting file that exceeds either cap can never be written through the managed path again — that is the trigger for chunking, not a reason to leave it alone.

**Both caps are WRITE-path guards; the LOAD path enforces neither.** The loader serves an over-cap `references/` file normally and reports the package as ready, so "over-cap" is not a load failure and an over-cap file you are not rewriting is INHERITED STATE to report, not a defect to fix. Chunking one destroys upstream content to satisfy a constraint the running package does not violate — and it is not yours to restructure. The question that decides the work is therefore "will this file be written through the managed path?", not "is this file large?".

**Size the cap to the FILE TYPE you are writing.** `SKILL.md` is measured against the char cap alone; a supporting file is measured against BOTH the char cap and the byte cap, and for Markdown the char cap binds first. A sweep that applies one threshold to every file in a package reports a wrong verdict in both directions, and the verdicts arrive multiplied by the number of profiles — which reads as a widespread regression in a tree where nothing regressed. DERIVE the threshold from the loader's own source rather than typing a number; `scripts/check-skill-loader-readiness.py` in this package does exactly that, and running it beats hand-rolling a sweep in scratch.

## Split on authoritative boundaries, not on raw heading lines

A `#` line inside a fenced code block is not a heading, so a naive `^#{1,6}` scan invents page boundaries inside code samples and mis-sizes every section below it. Parse fences (CommonMark) before looking for headings.

Better: use the package's OWN table of contents as the authoritative page list, then locate each page start in the body. A generated docs dump usually ships an index; its entries are the real boundaries, and matching against them PROVES the scan is right. Assert every index entry was found and every located start falls OUTSIDE a code block — an index entry that lands inside a fence means the fence parser is wrong, not that the document is.

Pack the pages into chunks under a target size (85,000 chars leaves room for a header under the 100,000-char cap). Keep the two pages that share an `##` heading title in DIFFERENT chunks — see the checker model below for why.

**The page list may not be a heading list.** A `llms.txt`-style dump marks each page with a `## Title` line followed by a `**URL:** …` line; the page start is the HEADING, not the URL marker, and the two are usually separated by a blank line. Anchoring on the URL marker and then walking back to the nearest preceding `## ` heading recovers the real page list — anchoring on the marker itself silently off-by-one's every boundary. A leading preamble before the first page is NOT a page: exclude it from the page count or the index reports one page too many.

## Prove the split is byte-exact by reconstruction

**Chunk by CHARACTER OFFSETS, not by joining line arrays.** Splitting on line indices and rejoining with `"\n"` mangles the blank-line boundaries at the seams; the reconstruction will not match even though every chunk looks right on its own.

- Compute each line's start offset into the original buffer.
- Slice the original character buffer; the final chunk's end offset is `len(text)`. One-past-the-last-line's-start is wrong and silently drops or duplicates the final newline.
- The proof: strip the per-chunk provenance header, concatenate the chunk bodies in order, and assert the result is IDENTICAL to the original — compare content, not length. A length-only match passes while the seams are still wrong.
- **A deficit of exactly one character per chunk is a COMPARATOR artefact, not content loss.** The provenance header sits on its own line, so a comparator that strips the header line together with the newline after it removes one byte from every chunk; the shortfall then equals the chunk count exactly. Read the DELTA before blaming the content — a deficit equal to the chunk count localises the fault to the comparator, and the fix is to strip only the header line.
- The chunks carry headers the source did not, so the reconstruction target is the body WITHOUT headers. Assert the header count equals the chunk count, so no chunk silently loses its header and shifts every later seam.

## Chunk headers and the pointer index

Give each chunk a short provenance header — source filename, line range, page titles it covers — so a reader can tell what it holds. The header is NEW content: it is not part of the byte-exact source and must be excluded from the reconstruction proof above.

Name the chunks so a directory listing reads as a table of contents: `llms-full-01-<first-page-slug>.md` … `llms-full-16-<first-page-slug>.md`. The zero-padded index keeps them sorted and stable when the set is regenerated.

Derive the slug rule from the SHIPPED set rather than inventing one: slugify the first page's title, cut it to a fixed width, strip a trailing separator, and add `-2`/`-3` on later duplicates. A slug that ends mid-word is correct behaviour under a width-capped rule, not a bug — and matching the width exactly matters, because a different width renames the entire set.

Two chunks can legitimately cover the SAME first page (a page split across a boundary), so their slugs collide. Append a `-2`, `-3` … suffix on the SECOND and later occurrences rather than letting one file overwrite the other, and assert global filename uniqueness across the whole chunk set before writing. Rebuilding a chunk set also means deleting the previous set's files first — a stale chunk from an earlier split survives a rename and silently duplicates content.

**Replacing the `SKILL.md` reference list wholesale can silently drop a sentence.** A block replacement between two anchors removes everything between them, including prose that lived in the gap. Diff the new file against the pre-split backup and read the diff — that is how a lost "Use `view` to read specific reference files…" line gets caught. The same loss happens when the WHOLE file is regenerated from a template string, and it includes WHITESPACE: a dropped blank line before a `##` heading is easy to miss and hard to spot in a char-count diff, so diff the bytes and restore both the prose and the section spacing.

Advertise the chunk set from the skill's `references/index.md` (OPTIONAL: an example of the index a chunked skill ships) and from the `SKILL.md`, then REMOVE the monolith. A chunk set nobody points at is not discoverable to a search that greps the body.

## Apply one chunk set to every profile holding the package

The chunk set is a package: identical bytes in every profile that has it. Write it from ONE staged source — e.g. a JSON manifest of `{filename, content}` — so divergence is impossible by construction rather than by three careful copies. Verify with a digest over the whole chunk set per profile, not a per-file eyeball.

Do NOT create the package in a profile that never had it, and do not touch a profile whose copy is a different generation. Inventory first.

## The checker that judges the result has its own naive model — read it before optimising for it

`scripts/verify-skill-propagation.py` (shipped in THIS package) is the gate for a chunked package, and its fence and heading models are NOT CommonMark:

- `fence_report()` is a **toggle**: it flips state on every line matching `^\s{0,3}``` ` — openers AND closers — and calls the file unbalanced when the count is ODD. A list-nested opener (`1. ```python`) is not matched, but its indented closer (`   ``` `) is, so a correctly-fenced document can carry odd parity and be reported as unclosed.
- `duplicate_h2()` counts every `^##\s+\S` line, INCLUDING headings inside code blocks, and flags two lines sharing the same stripped text. A source document that repeats a section title across pages reports a duplicate the split cannot remove — unless those two pages are put in different chunks.

**So the achievable target is not "every chunk passes" — it is "every chunk is CommonMark-valid AND the checker's failure set for the chunked package is a SUBSET of the failure set for the original monolith."** Prove the second half by staging the ORIGINAL package and running the same checker over it, then comparing the failure sets. A FAIL you can show was already there is inherited debt; only a NEW failure is your edit's.

An odd total fence count in the source means at least one chunk must carry odd parity under the toggle model, whatever the boundaries. Splitting cannot change the source's parity — only rewriting the source's fences could, and that is a content change, not a split. Report it rather than silently normalising the upstream document.

### The parity floor is provable — state it instead of guessing

Count the validator's visible fence lines in the WHOLE source. If that total is ODD, the chunk fence counts must sum to an odd number, so an ODD number of chunks carry odd parity — at least one, no matter where the boundaries fall. One odd chunk per source document is therefore the FLOOR, and hitting it is a proof, not a shortfall. Count it and say so; do not chase a PASS that cannot exist.

The toggle model also MISSES list-nested openers (`1. ```python` — not matched, since the marker precedes the fence) while counting their indented closers. So a chunk can be CommonMark-valid and still trip the checker. Report the discrepancy as `validator-visible fences = N (odd), of which M are list-nested openers the regex cannot see` and show the CommonMark parser finds zero unclosed fences.

### An odd chunk's damage is measured by the headings it SWALLOWS

`fence_report` returns the headings that fall AFTER the unclosed opener inside that file. An odd chunk that swallows nothing is a far smaller complaint than one that swallows nine section headings, and the difference is purely a boundary choice. Optimise for it: the swallowed count is `headings after the chunk's last visible fence line`, so ending a chunk right after a fence line zeroes it.

### Choose boundaries with a DP, not by hand

Score candidate cut points and let a dynamic program pick the set. Model:

- **Candidate cut positions** = the authoritative page starts PLUS every position right after a fence CLOSER line. The latter is what lets a chunk end where the parity flips without swallowing headings.
- **Hard constraints per chunk**: size under target; no duplicate `##` inside the chunk (the checker counts headings inside code blocks too).
- **Cost, minimised lexicographically**: (1) number of odd-parity chunks, (2) total swallowed headings, (3) number of chunks. Lexicographic order matters — odd parity first, because it is the provable floor, then collateral, then file count.

Never cut INSIDE a fenced code block: a chunk that opens with a code block and closes it in the next file renders as broken Markdown in both. Derive the safe cut positions from a real CommonMark parse (`markdown_it` is available in the Hermes venv: `MarkdownIt("commonmark")`, each fence token's `map` gives its line span, and the lines strictly between opener and closer are the interior you must not cut through).

### Implement the checker's model by IMPORTING the checker

Re-deriving `fence_report` / `duplicate_h2` from a regex reading of the source is how subtle mismatches get in — and a prefix-array bug (computing heading counts against a stale loop variable) silently corrupted a whole optimisation objective while the plan still "looked" optimal. Load the module and call its functions:

```python
import importlib.util
spec = importlib.util.spec_from_file_location("vsp", "<package>/scripts/verify-skill-propagation.py")
vsp = importlib.util.module_from_spec(spec); spec.loader.exec_module(vsp)
balanced, opener, swallowed = vsp.fence_report(text)
dups = vsp.duplicate_h2(text)
```

Then VERIFY the DP's predicted cost against the checker's own output on the real chunk text — if the DP claims zero swallowed headings and the checker reports nine, the objective is wrong, not the checker. That round-trip is the cheapest defence against a whole optimisation run silently optimising the wrong quantity.

The same import gives you `check_links(file, inventory)` and `skill_inventory(root)` for an estate-wide link audit, and `profile_root(name, home)` / `walk_md(dir)` for enumerating what the checker itself would examine. A hand-rolled link audit flags globs (`scripts/fill_excel_*.py` — OPTIONAL: an example, not a pointer), CLI invocations with arguments, and cross-skill pointers as "missing" — noise the real checker does not produce. Use the checker's resolution for the audit, and reserve your own scan for the tree-wide sweep it does not cover.

## Verify before declaring done

- Byte-exact reconstruction (above) — content, not length.
- Every chunk under BOTH caps.
- CommonMark fence balance per chunk, checked with a real fence parser rather than the toggle.
- Chunk filenames globally unique, and no stale chunk left over from a previous split.
- `skill_view("<skill>", file_path="references/<chunk>.md")` resolves — the loader serves the chunk, not just the `SKILL.md`.
- `skill_view("<skill>")` returns `readiness_status: available` and exposes the chunk set.
- The all-profile linked-reference audit reports ZERO missing AND a non-zero CHECKED count — an audit that checked zero files is a false pass.
- The propagation checker run per profile that holds the package, with the pre-split package staged as the baseline for comparison.
- The DP's predicted cost (odd chunks, swallowed headings) re-derived from the checker's own functions on the FINAL chunk text.
- The estate-wide scan for over-cap `SKILL.md` excludes `.archive/` — a dormant archived copy is not a live skill and is not what the cap is about.

## Repairing polluted labels in a chunk set's index

A generated docs dump can carry page headings that are NOT titles: the generator takes the first line of the page body, which is often a code fragment — `!pip install huggingface_hub hf_transfer`, `os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"`, `tokenizer.push_to_hub("your_name/lora_model", token = "...")`. The chunk set inherits those verbatim into its provenance headers and its pointer index, so the index reads as a wall of code.

### Resolve titles from canonical sources, in priority order

1. The package's own canonical page index (`llms.md` — URL → title). Match on the slug of the URL's last path segment.
2. The SIBLING document's own H1 titles (`llms-full.md`), slugified. The two documents cover the same site, so a page present in one usually has a clean title there.
3. A hand-written override, for pages neither source resolves.
4. The raw heading, only when it is already prose.

Assert the resolver's coverage — every page resolved — and print the full resolved list for review. A resolver that silently leaves a dozen pages on the fallback is the failure mode, not a detail. Read the page BODY when writing a manual override; the override's text comes from what the page is about, not from restating the code line.

**Never title-case an anchor slug to invent a title.** The slug has already lost the information you need: `huggingface_hub` → "Huggingface", `gguf` → "Ggufs", `vllm` → "Vllm". Prefer an exact upstream title over a reconstructed one, and where a manual override is unavoidable, restore the product's real spelling (Hugging Face, GGUF, vLLM).

**A live upstream `llms.txt` is unreliable for PAGE IDENTITY but authoritative for TITLE TEXT.** The docs site restructures, so the upstream page set has moved: slug-matching a packaged snapshot's pages against it can leave a dozen unmatched, and an unmatched page is not proof the page vanished. Resolve page identity against the package's OWN two documents. But when the task is to replace a title the upstream has since RENAMED, the upstream entry is the source of truth for the new string — that is the whole point of the edit. Keep the two axes separate: identity from the package, wording from upstream.

### Split the anchor on the known prefix, not on `#`

`llms-txt#some-anchor` carries the anchor after the document prefix — but the anchor itself can contain `#` (`...quantize.cpp#l19`, `import-os-#-optional-for-faster-downloading`). Splitting on the first `#` truncates those anchors and yields a wrong slug, a wrong title, and a silent miss in the resolver. Split on the document prefix (`llms-txt#`), take the remainder WHOLE, and lowercase when slugifying.

### Repair labels without disturbing the split

Changing a displayed label must not move a boundary or touch chunk content:

- Keep the existing chunk line ranges; rewrite only the provenance header and the index text.
- Rebuild chunk BODIES from the ORIGINAL source using those ranges, so the byte-exact reconstruction still holds after the edit.
- The chunk FILENAME carries the first page's slug, so a repaired title changes the name. Recompute all names, assert global uniqueness, and DELETE the previous set before writing — a stale chunk from the old naming survives and duplicates content.
- Re-run the byte-exact reconstruction and the cross-profile digest after the rename. A label change that breaks reconstruction is a content change wearing a label change's clothes.
- **The polluted heading STAYS in the chunk body.** The fix lives in the provenance header and the manifest; the body keeps the inherited heading verbatim because the body must still reconstruct the source byte-for-byte. A chunk that still shows `## !pip install …` is CORRECT after the fix — rewriting it breaks the reconstruction proof and turns a label change into a content change. (Exception: when the chunk body carries the package's OWN index surface — the `## Heading` + `**URL:**` marker pair — that pair is index, not inherited prose, and fixing the index rewrites it in both halves. See "A dump can ship its OWN index inside the body" below.)
- **A chunk manifest carries the page list in MORE THAN ONE PLACE.** Typically a per-chunk summary row AND a per-chunk "pages covered" bullet, plus a per-file character count. Every copy must mirror the chunk's provenance-header list exactly, and each character count must equal the chunk's real length — assert that coupling mechanically after the edit, because a bullet list left stale reads as a second, contradictory table of contents.

### Which index a label fix touches

A chunked package commonly ships a canonical SOURCE index (URL → title for the captured snapshot, often byte-identical to the upstream packaged copy) ALONGSIDE the chunk MANIFEST describing the live chunk set. A title fix follows the upstream's current wording, so it belongs in the manifest's labels — but the source index documents WHAT WAS CAPTURED and stays historical. Fixing one and not the other is intentional, not an inconsistency; say which file plays which role in the package's reference so a later session does not "correct" the divergence.

**A page that straddles a boundary appears in TWO chunks, so the index's per-chunk page counts sum to MORE than the true page count** (136 pages reported as 148 across 13 chunks). Do not "fix" the sum to match the header's stated page count — the overlap is correct and the header's count is the page count. Consequently, audit index membership by SPAN OVERLAP, not by per-file headings: "is this title a heading in THIS file" fails for every boundary-spanning page, because its H1 sits in the PREVIOUS chunk while its body continues here — that check reports false failures across most chunks and leads to deleting legitimate entries. A chunk covers page P when P's span overlaps the chunk's line range.

### Two label defects, two different resolvers

POLLUTED labels are code fragments lifted from the page body (`!pip install …`); resolve them from the package's own canonical index, the sibling document's H1 titles, then a body-derived override. STALE labels are well-formed titles the upstream has since RENAMED (`Docker` → `Install Unsloth via Docker`); there is nothing to decode — the upstream entry carries the current string and the fix is a substitution, not a reconstruction. Decide which defect you are facing before choosing a resolver.

### Resolve stale titles against the upstream INDEX, and disambiguate by description

Fetch the upstream plain-text page index — the file listing `- [Title](url): description` per page — and match a local page by the BASENAME of its URL. Basename matches can be AMBIGUOUS when upstream carries the same leaf at two paths; rank candidates by similarity of their descriptions to the local page's description, and REPORT an ambiguity rather than picking one silently — a silently-chosen wrong path yields a confidently wrong title.

The index endpoint carries TITLES; the full-text endpoint carries CONTENT. A title-only correction needs only the index, so a full-text dump that is huge, slow, or unavailable does not block the job. Fetch a plain `.txt` index DIRECTLY (`urllib.request.urlopen` inside `execute_code`) rather than routing it through a scraping or browser path — a static text file served with HTTP 200 needs none of the bot-wall handling those paths add, and a direct fetch leaves a file you can re-read for the rest of the session instead of a cached scrape artefact.

#### A stale-title fix is a LINEAGE problem, and redirect matching alone cannot solve it

Fetch every packaged page's OWN historical URL and record where it lands now: the redirect target and the current H1. That partitions the set before any matching — pages whose own URL still serves the same title need no change, and only the remainder need a successor.

**A redirect target shared by several pages carries NO per-page signal.** A docs site that restructures often redirects a whole page family into one catch-all hub page; a rule that maps "old URL → redirect destination" then assigns EVERY page in the family to that same hub, and every one of those titles comes back wrong. Treat a shared destination as evidence of NOTHING for that family, and resolve the family by path lineage plus catalogue description plus body similarity instead.

Evidence, strongest first:

1. Own-URL redirect whose destination is UNIQUE to that page.
2. The upstream catalogue entry whose DESCRIPTION matches exactly — a description survives a title change, so this is rename-proof.
3. Path-family lineage: the old subtree re-rooted under a new parent upstream.
4. Body-similarity rank of the local body against each upstream body.
5. Body-token containment: every distinctive token in the local body (env-var names, CLI flags, model ids) appears in the candidate — decisive when BOTH slug and title are ambiguous, and rename-proof.

**An exact description match outranks body similarity.** Two pages can share most of their boilerplate — a Docker install page and a Docker fine-tuning page do — so similarity can rank the WRONG page first while the catalogue description names the right one. Rank by description; use similarity to break ties, not to decide.

**Assert the map is a BIJECTION.** A title fix must send each packaged page to a DISTINCT current URL, and every target must exist in the current catalogue. A many-to-one map silently mislabels a page; a one-to-many map leaves a page unresolved. Print the map and read it before writing anything.

**Read the upstream catalogue with an INDENTATION-TOLERANT parser.** Catalogue entries sit INDENTED under their section headings; a parser anchored at column zero captures only the top-level entries and reports a partial catalogue, which then presents as a set of unresolved pages.

**The individual `.md` page is the authoritative title when the aggregate dump is blocked.** When the aggregate full-text endpoint refuses a plain fetch, the individual page endpoints still serve their content — fetch each candidate page directly with a browser user-agent and read the H1 out of the page itself. Fetch the whole candidate set ONCE, cache bodies and titles, then run every matching stage offline: the network cost is paid once and the cache stays re-readable for the rest of the session.

**Compare the packaged snapshot against the upstream packaged copy to DATE it.** When both carry the same H1 title list but their bodies first differ at some line, the two are different revisions of one document — the packaged copy is a specific revision, not simply "older upstream", and its titles are its own until proven otherwise.

**A sibling artefact can be Cloudflare-blocked while the index serves fine.** The full-text endpoint may return a bot-wall page (HTTP 200 with an "Attention Required!" body, so a status check alone passes) while the plain-text index fetches cleanly. Check the CONTENT of a full-text fetch, not its status code — a Cloudflare challenge page is ~4 KB and begins with `<!DOCTYPE html>`. A blocked full-text fetch is NOT evidence that titles changed; fetch the per-page `.md` endpoints instead, which usually serve fine.

**Upstream may have MIGRATED URL structure, so a fetch can 404 on the old path while the old path's content still lives at the new one.** A 404 body that lists "Suggested Pages" is upstream's own redirect guidance, and it names the new index path. When the packaged copy and the live index differ in SIZE and SHAPE, check whether the live one is a section index (a flat `- [Title](url): description` list) rather than the packaged format (a `## Heading` + `**URL:**` marker set) — the two are different ARTEFACTS of the same site, not two versions of one file, so a byte comparison between them is meaningless.

**When live upstream no longer serves the packaged artefact's format, verify the map against the live INDEX's titles and the live PER-PAGE H1s, not against a format match.** The canonical map's correctness is a claim about each page's current title; prove it from the live index entry or the live page's own H1. A page-level H1 check (fetch each page, compare its H1) is the strongest available proof and does not depend on any aggregate endpoint being reachable.

**Persist the resolved map to disk BEFORE mutating.** The lineage work is the expensive part; the persisted map is both the assertion input for the write and the resume point if the run is interrupted mid-way.

### An unmatched local page is a MOVED page, and a successor may name a different VERSION

An unmatched local page usually means the upstream site restructured rather than deleted, so an unmatched entry is not proof the page vanished — resolve it through the lineage evidence above, using the old path's SIBLING pages to see where the subtree was re-rooted.

Where the upstream successor names a different VERSION of the content (a 2.0 page superseded by a 3.0 page), the successor's title describes content the packaged snapshot does not contain; keep the local title unless the change is a pure rename. Decide per page from the body, not by a blanket rule.

### A `«redacted:…»` marker in terminal output is a display artefact, not file content

The terminal's output scrubber rewrites credential-shaped strings on their way past, so a file's own clean bytes can read back as `«redacted:hf_…»` in a scan. Verify on disk (read the file's bytes directly) before treating a marker as corruption — "repairing" it bakes the scrubber's artefact into a file that was never damaged.

### A first-page title fix implies a FILENAME change — but only when the slug changes

A chunk's filename carries the SLUG of its first page's title, so correcting that title changes the name. Derive every new name from the NEW first title, not from the old name plus an edit.

**A title can change WITHOUT changing its slug.** `Qwen3: How to Run & Fine-tune` → `Qwen3 - How to Run & Fine-tune` slugs to `qwen3-how-to-run-fine-tune` both before and after, so that chunk KEEPS its filename while its header changes. A rename plan that assumes "title changed ⇒ file renamed" will rename files that need not move.

**The collision assertion must exclude the chunk's OWN old name.** The real invariant is that a new name must not equal a DIFFERENT chunk's old name; comparing against the whole old-name set fires on every legitimately-kept chunk. Check pairwise across distinct chunks, and assert the two facts separately: 14 distinct NEW names, and a specific rename count.

Assert the slug rule reproduces the SHIPPED set before trusting it on new names — run it over the existing filenames first. A rule that reproduces all of them exactly is the one to reuse.

### The slug rule includes a DUPLICATE suffix, and a rename pass must preserve it

Two chunks can cover the SAME first page (a page split across a boundary), so the shipped set gives the second one a `-2` suffix. A title-fix pass that re-derives names from the NEW first title must re-apply that suffix, and must assert that no chunk is renamed UNLESS its own first title changed. A rename that drops a suffix it did not need to touch hands the bare name to a sibling chunk that already owns it.

So the rename plan carries TWO independent facts: the slug changes only when the slug changes, and the suffix is recomputed from the NEW slug's collision count. Prove the rule against the SHIPPED set before applying it, and re-prove the resulting name set for uniqueness afterwards.

### Replace a title as a WHOLE element, never as a substring

A header's page list is a delimiter-separated string, so one title can be a substring of another (`Docker` inside `How to Fine-tune LLMs with Unsloth & Docker`). Split the list on its delimiter, map each element, and re-join — a global string replace corrupts the longer title and silently mislabels the page.

Prove the delimiter is unambiguous by parsing the header and REBUILDING it: if the rebuilt header differs from the original, the delimiter occurs inside a title and the split is unsafe.

### Key comparisons by CHUNK NUMBER, not by filename

A rename pass changes filenames, so a comparison keyed by filename reports the renamed chunks as missing and the new names as unexpected. The chunk NUMBER — in the filename and in the provenance header — is the stable identity. Key body comparisons by it, and assert both sides carry the same number set before comparing content.

### A package can ship TWO document sets with DIFFERENT title universes

A full-document set and a text set over the same site do NOT carry the same pages. A canonical-title map derived from one covers only that set's pages; the other set carries extra titles (code-fragment headings, per-page anchors) the map never mentions. So "every title in the index must be a canonical title" is a FALSE assertion on the second set — scope the check to the titles the map actually covers.

Assert the exact SET TRANSITION instead of a subset relation:

`new_titles == (old_titles - replaced_keys) | set(replacement_values)`

That one equality proves the replacements landed AND proves nothing else moved. A subset check (`new ⊆ canonical`) passes even when a required replacement silently never happened.

### A verification loop over an empty glob is a FALSE PASS

"Assert the live file equals the backup" is only a test if the loop BODY runs. Globbing a backup directory that does not contain the pattern yields no iterations, the assertion never executes, and the check reports PASS having tested nothing. This bit a real run: a backup dir holding only `llms-full-*` was globbed for `llms-txt-*`, so the "llms-txt is untouched" check passed vacuously. Assert the iteration COUNT (`checked == 39`, not just "no assertion fired") on every file-comparison sweep, and verify a backup directory actually contains the patterns you intend to compare against.

**The same trap exists in the propagation checker.** `--file <path>` for a path OUTSIDE the selected profiles reports "no files selected" and still prints `VERDICT: PASS` with `checked 0 file(s)`. A zero-checked verdict is not a verdict — always read the CHECKED count, and stage the baseline inside a real profile tree when you want the checker to judge a pre-change file.

### Prove the untouched set against the PRISTINE SOURCE, not only against a backup

When a sibling chunk set was built in an earlier session, the only independent baseline may be the original monolithic source. Rebuild each chunk from the pristine source using its own header's line range and compare CONTENT. Two boundary details make a naive rebuild mismatch by one character: the chunk body carries a leading separator newline that is not source content, and the FINAL chunk's slice has no trailing newline because the source ends there. Get both wrong and every chunk reports a one-character delta that looks like corruption but is arithmetic.

### Rewriting a chunk's HEADER must not disturb the body separator

A chunk file is `header\n` + `\n` + body — the provenance header sits on its own line, followed by a BLANK line, then the source content. When you rebuild the file to swap the header's title list, split the file as `head, rest = text.split("\n", 1)` and re-join it as `new_head + "\n" + rest` — `rest` already begins with the separator newline, so writing `new_head + rest` silently DELETES the blank line and shifts every byte of the body up by one. The chunk still looks right, the reconstruction check reports a one-character-per-chunk delta, and the fixture looks like source corruption when the mutation was supposed to be label-only.

Compare the BODY against the backup, not the whole file: the header is the only thing a label fix may change, so assert `new_body == old_body` for every chunk and `new_header != old_header` only where a title changed. A body comparison catches the separator loss; a whole-file comparison hides it inside the intended header delta.

**Roll a failed mutation back to the BACKUP and re-apply, never patch it forward.** When a write lands wrong, restore every touched file from the pre-mutation backup byte-for-byte, assert the restore is exact, then re-run the corrected write from the clean state. Editing the bad output in place compounds the first mistake — a dropped separator becomes a dropped separator plus whatever the correction gets wrong. Keep the backup directory as the single recovery source until the whole battery passes.

### Recompute the manifest from the POST-WRITE files, not the pre-write objects

The manifest's per-chunk row and bullet carry the chunk's FILENAME and CHARACTER COUNT. Both change under a label fix: the filename when the first title's slug changes, the count whenever any title's length changes. Deriving them from the in-memory chunk objects read BEFORE the write yields the OLD names and the OLD counts, and the manifest then contradicts the tree it describes. Read the files back from disk after writing them and build the manifest from THAT, then assert each row's count equals the live file's length and each bullet's title list equals the live header's list.

### Scope an integrity sweep to the PACKAGE under edit

A cross-profile digest over a whole skills tree reports differences that have nothing to do with the mutation: a skill that legitimately exists in only one profile, and reference files over the char cap that predate this work. Digest the package directory, not the tree, and treat a whole-tree finding as a prompt to check whether the file is in scope before acting on it. For the cap specifically, the char cap binds on the WRITE path (see "Two caps apply to supporting files" above), so an over-cap reference file written by a different route still loads and serves normally, so it is inherited state to report, not a defect to silently rewrite in the middle of an unrelated title fix.

### The chunk set is its own cut manifest

Each chunk's provenance header records its own source line range. When the cut manifest is lost or cleaned up, recover the ranges from the chunk headers themselves and rebuild from the original source — the boundaries do not need re-deriving.

## Repairing labels in a FRAGMENT-level docs set

A docs site can be dumped at TWO granularities inside one package: a PAGE-level set (one document per upstream page, one H1 each) and a FRAGMENT-level set (each page sliced at its own `##` headings, so the set's headings are SECTION headings). The two sets have different title universes, different failure modes, and different resolvers. The page-level resolver above assumes one heading per page — its "sibling document's H1 titles" tier resolves only the fragments that really are page entries.

### Segment a fragment-level set at its URL markers, not its headings

A fragment-level dump marks each fragment with a `##` heading followed by a `**URL:** <doc>#<anchor>` line whose anchor was derived FROM that heading. The heading count and the URL-marker count therefore differ, and the marker sits on the section that owns the anchor. Segment at the markers and take each section's first line as its heading; segment at headings and you invent sections whose bodies are unrelated code lines.

### The `**Contents:**` block is the page-OWNER marker

Each fragment's body opens with its parent page's own TOC (`**Contents:**`) followed by that page's sub-headings. That block names the owner page with no scoring at all. A section whose body does NOT open with it is either a page preamble or an out-of-order fragment — check both neighbours before assuming a page.

### Resolve a fragment's owner with n-gram containment, not token overlap

Token-overlap scoring identifies nothing: shared boilerplate (installs, imports, pip lines) drives most candidates to a tie at the top score, and a tie carries no owner. Use n-gram (shingle) containment of the fragment's DISTINCTIVE lines against the cached upstream bodies — distinctive means lines carrying unusual identifiers: env-var names, CLI flags, model ids, class names, magic constants. Then open the winning body and confirm the fragment's code line is actually there before you write its label.

Persist the segment→owner map to disk as you build it. A fragment set has enough sections that re-deriving the map after an interrupted run costs more than the write does.

### `markdown_it` token `map` holds LINE NUMBERS, not character offsets

`markdown_it` token maps are `[start_line, end_line]`, 0-based, end-exclusive. Feed them into a character-offset slice and you get a short or empty window — every "match" collapses onto a handful of pages, which reads as a matching failure rather than an indexing bug. Convert first:

```python
from markdown_it import MarkdownIt
md = MarkdownIt("commonmark")
tokens = md.parse(text)
line_starts = [0]
for line in text.splitlines(keepends=True):
    line_starts.append(line_starts[-1] + len(line))

def tok_span(tok, text=text, line_starts=line_starts):
    if tok.map is None:
        return None
    s, e = tok.map
    return line_starts[s], (line_starts[e] if e < len(line_starts) else len(text))
```

A block token's `map` spans its whole block, so a section's owner is the upstream page whose span CONTAINS the section's span — ask "which page contains this fragment", not "which fragment contains this line".

A raw `#` regex over the same documents counts code comments as headings and inflates the page count well past the truth. Parse with CommonMark and count real headings.

### A code-line fragment gets a SECTION label, not the owner page's H1

When a fragment's heading is a code or comment line, the owner page's H1 is the WRONG replacement: several fragments of one page would all take the same title, and the title would name the page rather than the step. Derive a label that names what the fragment's body DOES — `ssh-keygen -t rsa …` → "Generate SSH key pair"; `!pip install wandb --upgrade` → "Install library" — preserving exact technical names and acronyms from the body rather than title-casing them. Descriptive labels that resolve to NO catalogue entry are legitimate and expected; a set whose every title must appear upstream is over-constrained.

### Scope the mutation to the fragments that SURFACE in the headers

A fragment set holds far more raw headings than the chunk headers expose: most headings live inside bodies and never reach a header. Fix only the fragments that appear in a chunk's provenance header or in the manifest's labels; body-only fragments stay verbatim, and their presence in a body is not an unfinished edit. Derive the scope by scanning the live headers for raw fragments, then subtracting the body-only set — the counts will not match, and a mismatch here is the expected result, not a bug.

### Align a chunk's header titles to the source by BODY OVERLAP

A chunk's `Pages:` list is the contiguous run of source sections whose body overlaps the chunk's line range — so adjacent chunks OVERLAP by one section, the earlier chunk of a pair carries a leading title from its predecessor, and the later may drop a trailing title. Never infer a one-to-one correspondence between header title slots and body sections: the counts legitimately differ by one at each internal boundary. Compute the run from the chunk's own recorded line range.

### Sibling-set scope check: prove the defect class before mirroring a fix

When asked to apply a repair already completed on one document set to a SIBLING set in the same package, the two sets usually have DIFFERENT granularity, so the earlier defect class may be absent from the sibling.

- A **page-level** set is cut at upstream page boundaries; its chunk headers list PAGE titles, so its titles are upstream H1s by construction and need no code-fragment repair. Its inherited BODY still carries the OLD (pre-rename) page titles — that is expected and must stay byte-identical.
- A **fragment-level** set is cut at the source's own `##` headings; its headers list SECTION headings, many of which are code lines, so it does need the fragment repair.

Procedure for the sibling set:
1. Extract the sibling's HEADER title slots only (not its body headings) and diff the set against the canonical upstream title set. Equality ⇒ no repair needed.
2. Confirm no code-fragment string from the fragment set's label map appears among the sibling's header titles.
3. Parse the sibling's pristine source and check whether any code-fragment string occurs as a real HEADING (H1/H2/H3) — occurrence as ordinary body text is not a title defect.
4. Verify the sibling's live titles against LIVE upstream pages (fetch each page, compare its H1) to rule out drift.
5. If all four checks are clean, the correct deliverable is a verification report with the proof — NOT a mutation. Report it plainly: the sibling set is already canonical, and state the checks that established it.

Two traps:
- **Do not count inherited body headings as header titles.** A page-level set whose bodies still say `Docker` while its headers say `Install Unsloth via Docker` is CORRECT, not half-fixed.
- **Do not treat a page set as needing the fragment set's descriptive labels.** Section labels authored for a fragment set (e.g. `Set mask_truncated_completions for GRPO training`) have no place in a page set, whose headers must carry exact upstream H1s.

### Reconstruction and separator accounting for chunk sets

A chunk set reconstructs its source only when the header/separator bytes are stripped consistently:
- The provenance header line is followed by a BLANK line before the body. Stripping the header line alone leaves that separator newline in every chunk, so the reconstruction is long by exactly one character per chunk — a per-chunk constant that reveals the mistake even when every other check passes.
- Strip the header AND its following blank line, then compare the rebuilt string to the pristine source byte-for-byte (content, not length).
- When comparing bodies against a pre-mutation backup, strip the header and separator from BOTH sides: the body is what the backup comparison asserts, because a header rewrite legitimately changes the header bytes.

### Labels-only pattern across both sets

When a package ships both a page-level and a fragment-level set, apply the SAME pattern to each: HEADER labels canonical, inherited BODY verbatim. Verify the page-level set's bodies still contain their original upstream titles — that is the evidence the body was left untouched, not a defect.

This pattern assumes the bodies hold inherited PROSE. When a body instead carries the package's OWN index surface — the `## Heading` + `**URL:** doc#anchor` pairs a `llms.txt`-style dump uses as its section index — the body IS an index and the pattern does not hold: fixing that index rewrites the pair in both halves and re-points the reconstruction at the transformed source. Decide which case you are in before assuming the body is off-limits.

### A fragment-derived first title renames the chunk's file

A chunk whose FIRST title is a raw fragment carries a filename slugified from that fragment, so repairing the title changes the filename. Re-derive the whole name set from the new first titles, apply the width-capped slug rule and its duplicate suffix, then re-run the byte-exact reconstruction and the cross-profile digest. Derive the slug rule from the SHIPPED set before applying it to new names.

## A dump can ship its OWN index inside the body — then the body IS the index

A `llms.txt`-style dump marks each section with a `## Heading` line followed by a `**URL:** <doc>#<anchor>` line. Those two lines are ONE index entry: the marker is a self-reference to the anchor of the heading immediately above it. Every rule above about "the body stays byte-identical" governs inherited PROSE, not this pair. When the request is to fix the dump's index entries, the pair is exactly what must change — in BOTH halves — and the label-only rule does not apply.

### Prove the anchor rule empirically, against EVERY marker

Do not assume a slug algorithm. Extract every `**URL:**` marker with its preceding heading and test candidate rules against the full set:

- A naive GitHub-style slug (lowercase, strip punctuation, collapse separators) scores LOW against real dumps and reads as "upstream's convention has not been reproduced" — the upstream rule is often simply lowercase + spaces→dashes, which PRESERVES punctuation (`tutorials:-how-to-fine-tune-&-run-llms`, `!pip-install-huggingface_hub-hf_transfer`).
- The rule that reproduces EVERY marker exactly is the one to reuse. A rule matching 136/136 is proven; one matching 73/136 is disproven, not merely incomplete.

If the rule reproduces all markers, the anchor is MECHANICALLY DERIVED from the heading, so a rename REQUIRES regenerating the marker — leaving the old anchor behind points the index at a heading that no longer exists.

Before renaming, assert two collisions: no new anchor equals an existing heading's slug in the same document, and no new anchor equals another new anchor. Also assert the new anchor does not duplicate a slug already owned by a heading of a different level.

### A rename re-points relative links at shared slugs

A document can hold two headings with the SAME slug (`## Docker` and `### Docker`) plus a relative link `](#docker)`. Which element a relative link resolves to is POSITIONAL — the first slug wins — so renaming one heading silently changes the link's target, and renaming the only slug-`docker` heading BREAKS the link. Inventory every `](#slug)` target and every heading sharing that slug before renaming, and decide each link explicitly: re-point it at the new anchor, or leave it because a sibling heading still owns the old slug.

### Verify a rename set across the WHOLE document, not per chunk

A marker pair can STRADDLE a chunk boundary: the `## Heading` line sits in the previous chunk while its `**URL:**` marker opens the next one, because the cut fell between them. So a per-chunk check that walks BACKWARD from a marker to find its own heading reports the marker as heading-less — a false failure on a correct edit.

Two consequences:

- Resolve every marker against the CONCATENATED source, not against its own chunk file.
- Reconstruct a chunk set by reading each chunk's own declared source range and slicing the source with it, rather than stripping the header with a regex. A header-strip regex that also swallows the blank lines after the header deletes source content that the header never owned, and the reconstruction then reports a short deficit that looks like content loss.

The per-chunk body is `header line` + `blank separator line` + the source segment, so a faithful comparator is `body_lines[1:1+len(segment)] == segment`, with any trailing element required to be empty.

**Assert the count of changed lines, and read what changed.** A rename set must move exactly two lines per mapped entry — one heading, one marker — so the diff's removed and added totals are equal and both equal the map size times two. This catches an edit that touched a third line (a stray prose line, a TOC bullet) that a title-level assertion would not.

### An in-body index's markers must be checked for RESOLUTION, not just for correctness

After renaming an index pair, assert every marker in the document still resolves to a heading that exists — collect the slugs of all headings in the document, then assert each marker's anchor is in that set. Anchors that pointed at a page that the rename moved are the failure this catches.

**A rename can leave a relative `](#slug)` link pointing at a heading that no longer exists — but it can also be harmless, and the difference is POSITIONAL.** When the old slug is still owned by a sibling heading of a different level, the link still resolves and nothing needs to change; when the renamed heading was the only owner, the link breaks. The check is: for each relative link target, is that slug still present among the document's headings? Compare the dangling set BEFORE and AFTER the edit — an unchanged dangling set means the edit introduced no regression, and it also means the pre-existing danglings are upstream's own, not yours.

**Compare the dangling sets before and after, not against zero.** A dump inherited from upstream routinely carries relative links whose targets live on pages the dump does not include; a check that demands zero danglings demands a content edit. The correct assertion is that the AFTER set equals the BEFORE set.

### The manifest's CHAR COUNT is a per-file length, and a rename moves it

A manifest row's character count is the chunk's own file length, so ANY edit that changes a chunk's byte length moves the count — not only a rename, but the header rewrite that accompanies it. A manifest whose counts still describe the pre-edit files contradicts the tree.

Recompute the counts from the POST-WRITE files on disk. Validate the counting rule FIRST against a file the edit did not touch: if the stated count equals `len(file)` for the untouched rows, the rule is confirmed and the changed rows are safe to recompute. If untouched rows mismatch, the rule is something else (a body length excluding the header, a byte count rather than a char count) — read the rule off the untouched rows instead of assuming `len(file)`.

**A mismatch on a row you DID edit is expected; a mismatch on a row you did NOT edit means the rule is wrong.** Reporting all mismatches together, without saying which rows you touched, hides that distinction.

### A manifest's Pages column and its header's page list are two copies of one fact

A manifest row carries a page COUNT for its chunk. That count must equal the number of titles in the chunk's own provenance-header "Pages:" list. When a rename changes a header's list, the count changes with it — so a manifest whose counts still describe the pre-edit headers contradicts the tree. Recompute both from the post-write files.

### Read the DIFF, not just the delta, when a chunk set is rebuilt

The comparator tells you WHERE a mismatch is; the diff tells you WHAT it is. A one-character-per-chunk delta has a short list of causes — a mis-stripped separator, a mis-sliced boundary, a lost trailing newline — and each has a different fix. Guessing the cause from the delta's size alone is how a correct write gets rolled back for a wrong reason.

### A relative link resolves within its OWN file, so the link check is PER FILE

A `](#slug)` link points at a heading in the SAME file. A set-wide slug table makes every link look resolvable and hides a real break: the link's file may never have owned that slug.

Check per file: for each file, collect its own heading slugs and its own link targets, then compare the DANGLING SET before and after the edit. Two things can be true at once and both matter:

- The dangling set is unchanged (53 → 53) — the edit orphaned nothing.
- A target that RESOLVED before still resolves — this is the check that actually catches an orphaned link; a target that was ALREADY dangling before is not your regression, and a check that reports every dangling target conflates the two.

**A slug can have two owners in different files, and renaming one of them does not break a link to the other.** When the H1 `# Docker` is renamed in one chunk while a deeper `### Docker` in another chunk keeps the slug, a `](#docker)` link in the second chunk still resolves to the `### Docker` heading — the rename is safe for that link. Verify which heading in which file owns the slug a link targets, and whether the link's own file is the file being renamed.

**A page-title H1 and a code-fragment H1 can collide on a slug after a rename.** Renaming `# Docker` to `# Install Unsloth via Docker` removes the `docker` slug from that file; if a `](#docker)` link in the SAME file had relied on it, the link breaks. Assert, per file, that no link target lost its only owner.

### A fragment-label H1 and a page-title H1 are different populations — partition before comparing

A full-doc set's H1s mix two populations: page-title H1s (one per documented page) and code-fragment H1s (upstream headings that are really code labels, e.g. `# !pip install unsloth`). A rename touches only the first population.

Partition by the map itself: an H1 is a page title iff it is a KEY in the rename map; anything else is a fragment label. Then compare populations separately — page-title H1s must go from stale to canonical one-for-one, and fragment labels must be preserved VERBATIM. A single combined comparison reports false losses, because the page-title population legitimately changes size while the fragment population must not.

**Count the H1s before and after.** The total must be UNCHANGED by a pure rename. If the count moved, the edit added or removed a heading, which a rename should never do.

**A header-strip regex that eats the blank lines after the header deletes source content the header never owned.** A header plus a blank separator plus the source segment means the separator is ONE newline, not "the header and everything blank after it". Stripping `<!--...-->\n*` removes the separator AND the source's own leading blank lines, and the reconstruction then reports a short deficit that reads as content loss.

**Rebuilding a chunk set from its own declared ranges must respect each file's TRAILING convention.** The last file of a set often has no trailing newline (its source range ends at the source's last line, which has none), so the last chunk's body has one FEWER line than its range implies. Rebuilding by slicing a joined source adds that newline back and every chunk reports a one-line delta. Compare the concatenated bodies INCLUDING each file's trailing newline against the source, not a re-joined form that normalises it.

**A rename that rewrites a body line changes the file's CHAR COUNT, so the manifest moves with it.** Recompute the manifest's counts from the post-write files, and re-check the Pages column against the chunk headers in the same pass — a body rename can also change which pages a chunk's header lists.

### A `**Contents:**` TOC bullet names a SIBLING SECTION, not a page entry

A stale title appearing as a bullet inside a `**Contents:**` block is that page's own table of contents naming one of its SUB-HEADINGS. Replacing it because the string collides with a page title corrupts the TOC and mislabels a section. Classify EVERY occurrence of a stale title before replacing — marked heading, marker line, TOC bullet, other heading level, plain prose — and replace only the marked pair. A whole-word occurrence COUNT is not a scope; the occurrence CLASS is.

### The reconstruction target becomes the TRANSFORMED source

Once the body carries the mutation, the byte-exact proof runs against a transformed baseline, not the pristine source: build the transformed source by applying the exact title+anchor map to the pristine text, rebuild every chunk from that transformed text, and assert the chunks reconstruct the TRANSFORMED source byte-for-byte. Also assert the transformed source's LINE COUNT is unchanged (a rename is line-local), so every chunk's line range and provenance header stay valid, and that the changed-line count equals the mapped pairs times two — one heading line and one marker line each.

### Triage a post-write failure as WRITE-vs-COMPARATOR before rolling back

A failed reconstruction after a write is NOT proof the write is wrong. Spend one cheap run to decide which side is at fault: run the SAME comparator against the PRISTINE baseline. If it reproduces the pristine source exactly, the comparator is sound, the write is at fault — roll back from the backup and re-apply. If it fails on pristine too, the comparator is wrong — fix the comparator and re-verify the write in place. Rolling back a correct write because the comparator mis-stripped a separator discards good work and reopens the original defect.

### Extend the "is this fix even needed?" scope check to an INDEX FILE

The scope check for a sibling DOCUMENT SET also applies to an index FILE inside the same package. Before rebuilding a manifest's rows and bullets, diff them against the live chunk headers: when they already mirror the headers exactly, the correct deliverable is a report that the file is in sync, not a rewritten file. A redundant rewrite of an already-consistent index introduces churn without changing a single fact.

## Auditing a standalone page index file

A packaged doc set usually ships a page index (`references/llms.md` — OPTIONAL: an example of the index a packaged doc set ships) ALONGSIDE its chunk set: one bullet per page, `- [Title](path): description`. It is a THIRD surface — a separate file with its own edit history — so a chunk-header title fix leaves it pointing at old titles and old paths, and a body rename leaves it pointing at a page that no longer says what it said. Audit it on its own terms.

### Every entry has TWO slots, and they hold different kinds of content

The LABEL is the page title. The DESCRIPTION after the colon is a one-line summary. The audit is per-slot:

- **Label** → must equal the canonical upstream title for that page's canonical URL. Assert membership in the canonical title set, and assert the index's title set EQUALS the chunk headers' title set — that identity is what catches a partial sweep.
- **Path** → must equal the canonical upstream path. A stale path often still 307-redirects to the right place, so a link check passes on a stale path; only comparison against the canonical map catches it. Compare by PATH SUFFIX, not by string equality: the index stores site-root-relative paths while upstream lists absolute URLs, and comparing those two forms directly reports every entry as absent.
- **Description** → the upstream page's current summary. Upstream rewords summaries on its own schedule, so refresh from the LIVE page body, not from a cached catalogue.

### Join to upstream by ABSOLUTE URL, and expect the local index to be a SUBSET

Resolve each local entry to its absolute upstream URL and join on THAT. Matching local paths against upstream's absolute URLs is a guaranteed zero-match and reads as "everything is wrong".

Expect the local index to carry FEWER pages than the upstream catalogue: upstream nests hundreds of bullets under section headings, while a curated local index keeps a lookup-oriented subset. A count mismatch is not a defect. Expand only on an explicit instruction; otherwise repair the entries that exist and report the subset with its size, so a later session does not "complete" it by inflation.

### Split the descriptions into UPSTREAM-PROVIDED and CURATED

Join descriptions to upstream's summaries by URL. Two populations result, and they need different verification:

- **Upstream-provided** → the local text should be byte-identical to upstream's summary. Verify byte-identity. Keep upstream's text verbatim, INCLUDING any link label it contains: a shortened link label inside an upstream description (`[gpt-oss](…/gpt-oss-how-to-run-and-fine-tune.md)`) is upstream's own prose, and rewriting it to the canonical title alters a description that was byte-identical for a reason.
- **Curated** (upstream offers no summary) → the local text was written by hand, and needs its own source of truth. Verify it against the live page's first PROSE line.

### Extract the first PROSE line, not the first line

The live page opens with a documentation-index preamble and then code and tables before the first sentence of prose. Extract the first non-empty line that is not: a heading, a blockquote, a fenced-code line, a table row, a list bullet of code, or a bare URL. Treat a preamble blockquote as "the first paragraph" and every curated comparison misfires at once.

### Use the package's OWN curated set as the oracle

Ten curated descriptions extracted from ten live pages all matching their page's first prose line is a CONVENTION the package follows — and the one entry that does NOT match is the defect, identified without any upstream comparison at all. Compute first-prose-line for every curated entry, then look at the DISTRIBUTION: a lone outlier against a unanimous majority is the defect; a scattered set means the extraction rule is wrong, not the descriptions.

The failure mode this catches: a curated description that is a raw `###`-prefixed sub-heading lifted from the page body instead of a sentence of prose. That string is not a summary, and no amount of upstream comparison would flag it — upstream has no summary for that page to mismatch.

### A heading-syntax leak inside a description is a DEFECT, and the same string elsewhere is not

The same raw heading can appear in three places in a package, and only one of them is a defect:

- In a description slot of the index → a defect; replace with the page's first prose line.
- In a chunk BODY → inherited source content; leave it byte-identical, because the body must still reconstruct the source.
- In a chunk's provenance header → already handled by the fragment-label rules above.

Decide per POSITION, not per string. A sweep that replaces every occurrence of the string corrupts the body and breaks the reconstruction proof.

### The index file's OWN headings are not page titles

A packaged index usually opens with a document heading and a section heading (`# Unsloth Documentation`, `## Pages`). Those name the FILE and its section, not a documented page, so they are outside the canonical title set. Excluding them is what makes "the index's title set EQUALS the chunk headers' title set" a check that can actually pass — upstream's own section headings differ from the package's and that difference is not drift.

### The index file is EXEMPT from the byte-exact rebuild, so verify it differently

An index file is standalone: it is not part of any chunk reconstruction, so the character-exact rebuild requirement does not apply to it. Its coverage comes from the loader instead:

- `skill_view("<name>", file_path="references/<index>.md")` resolves and returns the edited file.
- `skill_view("<name>")` returns `readiness_status: available`.
- The package digest is byte-identical across every profile holding it.

When the index file ALSO carries a character count (in a manifest), recompute that count from the post-write file on disk — the index's length changes with every edit and a stale count is the same contradiction a stale manifest row creates.

### Verify a description fix by the package's OWN distribution, then by live prose

When replacing a defective description, the replacement is not free-form: take the live page's first PROSE line verbatim, confirmed against the majority convention already established in the package (see "Use the package's OWN curated set as the oracle" above). Assert the replacement string appears verbatim in the captured live page body before writing it, so a paraphrase can never slip in.

Guard the mutation so it cannot over-apply: assert the OLD string occurs exactly once, the NEW string occurs zero times, and the bullet/heading/line counts are unchanged. Then diff the result against a backup and require exactly one line changed — a description edit that touches two lines is a bug in the edit, not a richer fix.

### A package that lives in several profiles can drift in its SKILL.md

Byte-identity checks usually run over the reference files. The package's top-level `SKILL.md` is just as easy to drift: editing it in one profile and not the others leaves every reference file identical while the package is not.

Include the top-level `SKILL.md` in the cross-profile byte-identity check, not just `references/`. When a profile's copy is a strict superset (for example it carries an extra paragraph documenting a convention the package follows), propagate the superset to the others rather than deleting the paragraph — but read the added text first and correct any claim it makes that the verification disproves.

### A multi-profile regression script in scratch is disposable — rebuild it, do not skip it

Scratch-directory helper scripts get pruned. If the regression script is gone, rebuild it from the checks it printed rather than dropping that step from the chain. It must cover the whole profile set (including trial profiles), and for each profile: every live skill resolves through the REAL loader (`skill_usage._find_skill_dir`), no duplicate skill names, and no archive-vs-live restore collision — an archived skill whose name is already taken by a live skill would overwrite it on restore.

Derive live skills by finding every `SKILL.md` under the profile's skills directory while excluding any path containing `.archive`; derive the loader-visible name from the frontmatter `name:` field when present, otherwise the directory name.
