# OCR & Document Text Extraction (merged from the ocr-and-documents skill)

Scripts referenced below live in this skill's scripts/ directory.
# PDF & Document Extraction

For DOCX: see the `microsoft-office` skill (create/edit) or use `python-docx` for structured reads.
For PPTX: see the `microsoft-office` skill (full create/read/edit support).
For PDF manipulation (merge, split, forms, watermarks, creation): see the `pdf` skill.
This skill covers **text extraction from PDFs and scanned documents**.

> **Coming from a `read_file` EXTRACTION COVERAGE WARNING?** `read_file` auto-converts local PDFs but reads the text layer only; the warning footer lists the pages that yielded no text (scanned images). For a handful of pages, render + vision is fastest: `pdftoppm -jpeg -r 150 -f N -l N file.pdf $TMPDIR/page` then `vision_analyze` each image. For bulk OCR of many pages, use liteparse `--ocr` below (~34 MB, CPU), and marker-pdf only for equations or scans liteparse misreads.

## Step 1: Remote URL Available?

If the document has a URL, **always try `web_extract` first**:

```
web_extract(urls=["https://arxiv.org/pdf/2402.03300"])
web_extract(urls=["https://example.com/report.pdf"])
```

This handles PDF-to-markdown conversion via Firecrawl with no local dependencies.

Only use local extraction when: the file is local, web_extract fails, or you need batch processing.

## Step 2: Choose Local Extractor

| Feature | pymupdf (~25MB) | liteparse (~34MB) | marker-pdf (~3-5GB) |
|---------|-----------------|----------------------|---------------------|
| **Text-based PDF** | ✅ | ✅ | ✅ |
| **Scanned PDF (OCR)** | ❌ | ✅ `--ocr` (built-in Tesseract, CPU) | ✅ (90+ languages) |
| **Tables** | ✅ (basic) | ✅ reconstructed; quality varies with layout | ✅ (high accuracy) |
| **Equations / LaTeX** | ❌ | ❌ | ✅ |
| **Code blocks** | ❌ | ❌ | ✅ |
| **Forms** | ❌ | ⚠️ optional structured AcroForm extraction | ✅ |
| **Headers/footers removal** | ❌ | ✅ for repeated page bands in Markdown | ✅ |
| **Reading order detection** | ❌ | ✅ useful fast check | ✅ |
| **Images extraction** | ✅ (embedded) | ✅ optional bytes and metadata | ✅ (with context) |
| **Images → text (OCR)** | ❌ | ✅ optional OCR | ✅ |
| **EPUB** | ✅ | ❌ | ✅ |
| **Markdown output** | ✅ (via pymupdf4llm) | ✅ headings, tables, lists, images, and links; quality varies | ✅ (native, higher quality) |
| **Install size** | ~25MB | ~34MB native wheel | ~3-5GB (PyTorch + models) |
| **Speed** | Instant | ~0.03s/page text, ~1-4s/page OCR (CPU) | ~1-14s/page (CPU), ~0.2s/page (GPU) |

**Decision**: Use pymupdf/pymupdf4llm as the safe default for text PDFs. Use `liteparse --ocr` for scanned PDFs (OCR without a 5 GB ML stack) or when pymupdf's tables/reading order come out scrambled. Prefer marker-pdf when equations, code blocks, difficult OCR, or complex layout fidelity matter most.

If the user needs marker capabilities but the system lacks ~5GB free disk:
> "This document needs OCR/advanced extraction (marker-pdf), which requires ~5GB for PyTorch and models. Your system has [X]GB free. Options: free up space, provide a URL so I can use web_extract, or I can try pymupdf which works for text-based PDFs but not scanned documents or equations."

---

## pymupdf (lightweight)

Give it a separate side environment (~110 MB with its deps; never
`pip install` into Hermes's own interpreter): Hermes builds it when `hermes`
is on PATH, otherwise (a Docker sandbox without Hermes) a venv in the sandbox
home takes the same requirements. Then run the helper and the inline snippet
below with `"$PY"` instead of `python`:

```bash
if command -v hermes >/dev/null 2>&1; then
  PY="$(hermes pm environment pdf-pymupdf --requirement 'pymupdf>=1.26,<3' --requirement 'pymupdf4llm>=0.2,<3')"
else
  PY="$HOME/.cache/hermes-pdf-pymupdf-venv/bin/python"
  "$PY" -c "import pymupdf, pymupdf4llm" 2>/dev/null || (
    # concurrency-safe build: see the documents block in SKILL.md
    mkdir -p "$HOME/.cache" && cd "$HOME/.cache" && stage="$(mktemp -d hermes-pdf-pymupdf-venv.XXXXXX)" || exit 1
    old="$(readlink hermes-pdf-pymupdf-venv)"  # the published build, if any (another agent may have just published it)
    python3 -m venv "$stage" &&
      "$stage/bin/python" -m pip install -q --disable-pip-version-check 'pymupdf>=1.26,<3' 'pymupdf4llm>=0.2,<3' &&
      "$stage/bin/python" -c "import pymupdf, pymupdf4llm" &&
      if [ -z "$old" ]; then python3 -c 'import os, sys; os.symlink(*sys.argv[1:])' "$stage" hermes-pdf-pymupdf-venv
      elif [ "$(readlink hermes-pdf-pymupdf-venv)" = "$old" ] && ! "$old/bin/python" -c "import pymupdf, pymupdf4llm" 2>/dev/null; then
        ln -s "$stage" "$stage.lnk" && python3 -c 'import os, sys; os.replace(*sys.argv[1:])' "$stage.lnk" hermes-pdf-pymupdf-venv &&
          case "$old" in hermes-pdf-pymupdf-venv.??????) rm -rf "$old" ;; esac
      fi 2>/dev/null
    [ "$(readlink hermes-pdf-pymupdf-venv)" = "$stage" ] || rm -rf "$stage" "$stage.lnk"
  )
fi
export PY
```

**Via helper script**:
```bash
"$PY" scripts/extract_pymupdf.py document.pdf              # Plain text
"$PY" scripts/extract_pymupdf.py document.pdf --markdown    # Markdown
"$PY" scripts/extract_pymupdf.py document.pdf --tables      # Tables
"$PY" scripts/extract_pymupdf.py document.pdf --images out/ # Extract images
"$PY" scripts/extract_pymupdf.py document.pdf --metadata    # Title, author, pages
"$PY" scripts/extract_pymupdf.py document.pdf --pages 0-4   # Specific pages
```

**Inline**:
```bash
"$PY" -c "
import pymupdf
doc = pymupdf.open('document.pdf')
for page in doc:
    print(page.get_text())
"
```

---

## liteparse (light OCR + Markdown, ~34 MB)

LiteParse 2.21.0 is a native wheel (pdfium + Tesseract built in, no system
`tesseract` binary, no PyTorch). With `output_format="markdown"` it rebuilds
headings, tables and lists; with `--ocr` it reads scanned/image-only pages on
CPU (1-4 s per page; ~92% word match on a 150-dpi grayscale scan of a
paper page). Use it for scanned PDFs before
reaching for marker-pdf; inspect the output, since reconstruction quality
varies with layout. Equations, code blocks and hard scans still go to
marker-pdf.

Side environment (never `pip install` into Hermes's own interpreter):

```bash
if command -v hermes >/dev/null 2>&1; then
  LP="$(hermes pm environment pdf-liteparse --requirement 'liteparse==2.21.0')"
else
  LP="$HOME/.cache/hermes-pdf-liteparse-venv/bin/python"
  "$LP" -c "import liteparse" 2>/dev/null || (
    # build in a staging dir, publish only a working venv
    mkdir -p "$HOME/.cache" && cd "$HOME/.cache" &&
      stage="$(mktemp -d hermes-pdf-liteparse-venv.XXXXXX)" &&
      python3 -m venv "$stage" &&
      "$stage/bin/python" -m pip install -q --disable-pip-version-check 'liteparse==2.21.0' &&
      "$stage/bin/python" -c "import liteparse" &&
      rm -rf hermes-pdf-liteparse-venv && mv "$stage" hermes-pdf-liteparse-venv ||
      rm -rf "$stage"
  )
fi
export LP
```

**Via helper script** (prints Markdown to stdout; run from this skill's
directory, or give `scripts/extract_liteparse.py` its absolute path):
```bash
"$LP" scripts/extract_liteparse.py document.pdf                 # text layer only (fast)
"$LP" scripts/extract_liteparse.py document.pdf --ocr           # scanned / image-only pages
"$LP" scripts/extract_liteparse.py document.pdf --pages 1-3     # 1-based page selector
"$LP" scripts/extract_liteparse.py document.pdf --max-pages 5
```

Keep `--ocr` off for text PDFs (it only adds time). Without `--ocr`, a scan
makes the helper exit 1 with `liteparse returned no text (image-only pages?
rerun with --ocr)`: rerun with `--ocr`. If `liteparse` is missing the helper
exits 1 and prints the install line above.

### Opt-in: OCRia-nano-1 backend (better scans, separate license)

LiteParse 2.21+ can run OCRia-nano-1, LlamaIndex's 8.1M-parameter CPU OCR +
table/layout model (ONNX, ~58 MB with ONNX Runtime). On a blurred, slightly
rotated 250-dpi scan with a paragraph and a 4-row table it returned the
paragraph in reading order and an exact Markdown table in 0.6 s, where
Tesseract interleaved the lines and merged table cells (3.9 s).

**License: ask the user before pulling it.** The weights are not Apache like
LiteParse: free for research, personal use, and commercial use by
organizations under $2M annual revenue; above that (or inside a
document-parsing/OCR product) a commercial license from LlamaIndex is needed
(model card: https://huggingface.co/llamaindex/OCRia-nano-1). Never pull it on
your own initiative.

```bash
LIT="$(dirname "$LP")/lit"
"$LIT" models pull ocria-nano      # once; sha256-verified, LITEPARSE_MODEL_DIR moves it
"$LP" scripts/extract_liteparse.py scan.pdf --ocr --ocr-backend ocria-nano
"$LIT" models rm ocria-nano        # uninstall
```

The helper passes `--ocr-backend tesseract` unless told otherwise, because a
pulled model otherwise becomes liteparse's default for every caller. Without
the models, `--ocr-backend ocria-nano` exits 1 with `ocria-nano models not
found ... lit models pull ocria-nano`. `--ocr-language` does not apply to
OCRia (it routes each line to a Latin/CJK/RTL/world-script recognizer itself).

---

## marker-pdf (high-quality OCR)

```bash
# Check disk space first
python scripts/extract_marker.py --check

# its own side environment (PyTorch + models); run the helper with "$PY"
if command -v hermes >/dev/null 2>&1; then
  PY="$(hermes pm environment pdf-marker --requirement 'marker-pdf>=1.8,<3')"
else
  PY="$HOME/.cache/hermes-pdf-marker-venv/bin/python"
  "$PY" -c "import marker" 2>/dev/null || (
    # concurrency-safe build: see the documents block in SKILL.md
    mkdir -p "$HOME/.cache" && cd "$HOME/.cache" && stage="$(mktemp -d hermes-pdf-marker-venv.XXXXXX)" || exit 1
    old="$(readlink hermes-pdf-marker-venv)"  # the published build, if any (another agent may have just published it)
    python3 -m venv "$stage" &&
      "$stage/bin/python" -m pip install -q --disable-pip-version-check 'marker-pdf>=1.8,<3' &&
      "$stage/bin/python" -c "import marker" &&
      if [ -z "$old" ]; then python3 -c 'import os, sys; os.symlink(*sys.argv[1:])' "$stage" hermes-pdf-marker-venv
      elif [ "$(readlink hermes-pdf-marker-venv)" = "$old" ] && ! "$old/bin/python" -c "import marker" 2>/dev/null; then
        ln -s "$stage" "$stage.lnk" && python3 -c 'import os, sys; os.replace(*sys.argv[1:])' "$stage.lnk" hermes-pdf-marker-venv &&
          case "$old" in hermes-pdf-marker-venv.??????) rm -rf "$old" ;; esac
      fi 2>/dev/null
    [ "$(readlink hermes-pdf-marker-venv)" = "$stage" ] || rm -rf "$stage" "$stage.lnk"
  )
fi
export PY
```

**Via helper script**:
```bash
"$PY" scripts/extract_marker.py document.pdf                # Markdown
"$PY" scripts/extract_marker.py document.pdf --json         # JSON with metadata
"$PY" scripts/extract_marker.py document.pdf --output_dir out/  # Save images
"$PY" scripts/extract_marker.py scanned.pdf                 # Scanned PDF (OCR)
"$PY" scripts/extract_marker.py document.pdf --use_llm      # LLM-boosted accuracy
```

**CLI** (installed with marker-pdf next to `"$PY"`, not on PATH):
```bash
"$(dirname "$PY")/marker_single" document.pdf --output_dir ./output
"$(dirname "$PY")/marker" /path/to/folder --workers 4    # Batch
```

---

## Arxiv Papers

```
# Abstract only (fast)
web_extract(urls=["https://arxiv.org/abs/2402.03300"])

# Full paper
web_extract(urls=["https://arxiv.org/pdf/2402.03300"])

# Search
web_search(query="arxiv GRPO reinforcement learning 2026")
```

## Split, Merge & Search

pymupdf handles these natively — use `execute_code` or inline Python:

```python
# Split: extract pages 1-5 to a new PDF
import pymupdf
doc = pymupdf.open("report.pdf")
new = pymupdf.open()
for i in range(5):
    new.insert_pdf(doc, from_page=i, to_page=i)
new.save("pages_1-5.pdf")
```

```python
# Merge multiple PDFs
import pymupdf
result = pymupdf.open()
for path in ["a.pdf", "b.pdf", "c.pdf"]:
    result.insert_pdf(pymupdf.open(path))
result.save("merged.pdf")
```

```python
# Search for text across all pages
import pymupdf
doc = pymupdf.open("report.pdf")
for i, page in enumerate(doc):
    results = page.search_for("revenue")
    if results:
        print(f"Page {i+1}: {len(results)} match(es)")
        print(page.get_text("text"))
```

No extra dependencies needed — pymupdf covers split, merge, search, and text extraction in one package.

---

## Notes

- `web_extract` is always first choice for URLs
- pymupdf/pymupdf4llm is the safe default — instant, no models, works everywhere, and gives better markdown for text PDFs
- LiteParse 2.21.0 is the light OCR path (~34 MB, CPU, no system Tesseract); keep `--ocr` off for text PDFs
- marker-pdf is for OCR, scanned docs, equations, complex layouts — install only when needed
- Helper scripts accept `--help` for full usage
- marker-pdf downloads ~2.5GB of models to `~/.cache/huggingface/` on first use
- For Word docs: python-docx via the microsoft-office skill's `"$PY"` setup block (better than OCR — parses actual structure)
- For PowerPoint: see the `microsoft-office` skill (uses python-pptx)
