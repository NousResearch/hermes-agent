# Cleanup policy — internal material does not ship

Two categories of internal material exist after an extraction job, and
neither belongs in the handed-over document:

1. **Captured images** — page screenshots, cropped regions, upscaled
   crops, rendered diagram PNGs. Working material for reading.
2. **The verbatim capture** (`source/`) — the source text as read, with
   the book name and page numbers in it. It is the reading copy and the
   baseline for the verbatim checker; it must not travel with the
   deliverable, which cites nothing.

Both are deleted once the deliverable is written and verified.

## Why it matters

1. **Copyright** — the cropped page and the captured text are copies of
   protected content. Handing a folder that contains both the copy and
   the rewrite makes the "derived work" claim meaningless.
2. **Disk** — a 100-page job produces hundreds of intermediate PNGs at
   ~800 KB each.
3. **Clarity** — what ships should be exactly: the deliverable, its
   substitute figures, and the provenance file.

## Procedure

1. Work inside one directory per job:

```
<job_dir>/
  source/page_0042.md       # verbatim capture   (INTERNAL - delete)
  sections/section_001.md   # rewritten content  (ships)
  scratch/                  # working captures   (INTERNAL - delete)
    page_0042.png
    table_2_5.png
  images/                   # SUBSTITUTE figures (ships)
    fig_2_5_elements.png
  final.md                  # the deliverable    (ships)
  SOURCES.md                # external provenance (ships)
```

2. Capture into `scratch/`, write the verbatim copy into `source/`,
   write the rewrite into `sections/`.
3. Crop, read, rewrite, substitute figures, write the section files.
4. Assemble and verify the deliverable (including `verbatim_check.py`).
5. **Then** delete the internal material:

```
python3 scripts/cleanup_captures.py <job_dir> --keep-final           # dry run
python3 scripts/cleanup_captures.py <job_dir> --keep-final --apply   # delete
```

## What survives and what goes

| Path | Fate |
|---|---|
| `source/*.md` (verbatim capture) | **delete** |
| `scratch/*` (page captures, crops) | **delete** |
| rendered Mermaid PNG (build artifact) | **delete** |
| `images/*` referenced by the final `.md` | **keep** |
| `sections/*.md` | keep (the editable source of the deliverable) |
| `final.md` | keep (the deliverable) |
| `SOURCES.md` | keep (external image provenance) |

`--keep-final` reads every `.md` in the job directory and keeps the
images they reference. Everything else with an image extension is
deleted.

The `source/` folder is text, not images, so `cleanup_captures.py` does
not touch it — remove it explicitly after the verbatim check passes:

```
rm -rf <job_dir>/source        # bash
Remove-Item -Recurse <job_dir>\source   # PowerShell
```

Do it only **after** `verbatim_check.py` reported `VERBATIM=0`: the
checker needs the verbatim copy to compare against.

## Rules

- The script is a **dry run by default** — read the list, confirm it
  contains only artifacts, then pass `--apply`.
- It only touches image extensions (`.png .jpg .jpeg .webp .gif .bmp`)
  and only inside the directory you give it. It never walks up or out.
- Every deletion is appended to `<job_dir>/cleanup.log`.
- If the final document embeds no images at all, delete `images/` and
  run without `--keep-final`.
- Report the reclaimed size in the delivery summary.

## What NOT to delete

- The user's own files: the e-book, the app cache, the DRM library.
  Point the cleanup script at a job directory, never at
  `Documents/YES24eBook/` or any library folder.
- Downloaded free images that the document cites — they are part of the
  deliverable and their license travels with it.
- The `sections/` files — they are the editable source of the
  deliverable and the audit trail of which section came from where.
- `source/` until the verbatim check has passed.
