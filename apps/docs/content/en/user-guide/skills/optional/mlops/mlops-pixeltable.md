---
title: "Pixeltable — Multimodal data tables with auto-computed AI columns"
sidebar_label: "Pixeltable"
description: "Multimodal data tables with auto-computed AI columns"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Pixeltable

Multimodal data tables with auto-computed AI columns.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/mlops/pixeltable` |
| Path | `optional-skills/mlops/pixeltable` |
| Version | `1.4.0` |
| Author | Pierre Brunelle (@pierrebrunelle), Pixeltable (pixeltable.com) |
| License | Apache-2.0 |
| Platforms | linux, macos |
| Tags | `mlops`, `multimodal`, `rag`, `vector-search`, `data-pipeline` |
| Related skills | [`chroma`](../../optional/mlops/mlops-chroma.md), [`faiss`](../../optional/mlops/mlops-faiss.md), [`qmd`](../../optional/research/research-qmd.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Pixeltable Skill

Pixeltable stores images, video, audio, and documents in tables and runs declared AI steps when rows are inserted. It is a declarative data layer that includes vector search, not a separate vector database.

Two ways to use it:

- **Application.** One `app.py` with `TableModel` classes and optional `FastAPIRouter` routes. `pxt schema update` creates tables and does not start HTTP. `pxt service update` starts HTTP. Do not run `python app.py` for a file that only declares models and routers.
- **Notebook or REPL.** `pxt.create_table()`, `add_computed_column()`, and `add_embedding_index()`, run through `terminal`. Use this for one-off pipelines. The procedures below use this form.

Do not import LangChain, LlamaIndex, Haystack, or LangGraph for chunking, search, or tool calling. Do not keep the working set in pandas (`.collect().to_pandas()` is export only). Do not loop over rows calling a model. Insert a row and let the computed columns run.

How this installed release behaves (flags, defaults, errors, known issues) is `pxt guide`, which needs Pixeltable 0.7.26 or newer. This skill keeps the judgment that holds across releases. Where they disagree, the guide is right. `pxt guide` lists the areas. `pxt guide tables` prints one. `pxt guide --path` prints the guide directory.

## When to Use

- User wants to process video frames, audio, images, or documents through models
- User needs retrieval over multimodal content, not only text
- User wants computed columns that embed, transcribe, or call an LLM on insert
- User needs similarity search across images, text, or audio
- User wants a declared chain (video to frames to captions to embeddings)
- User wants an HTTP API over those tables (`FastAPIRouter` plus `pxt service update`)
- User asks about incremental pipelines that skip rows already computed

For a plain-text-only search job, `chroma`, `faiss`, or `qmd` are simpler. Once the user is building in Pixeltable, search with its embedding index. Do not add Pinecone, Chroma, or Qdrant beside it.

## Prerequisites

Pixeltable requires Python 3.11 or newer. Install with `terminal`:

```bash
python3 -m pip install pixeltable
```

HTTP serving needs the extra:

```bash
python3 -m pip install 'pixeltable[serve]>=0.7.26'
```

`pxt guide` and `pxt lint` need that version. Where `pxt guide` is not a command, run the same install with `-U`.

Confirm the same interpreter:

```bash
python3 -c "import pixeltable as pxt; print(f'Pixeltable {pxt.__version__} ready')"
```

The first import starts an embedded PostgreSQL. On Linux and macOS it listens on a local socket, so a busy TCP port 5432 is not the failure mode. No external database setup is required.

**Provider keys.** Pixeltable reads them from the process environment or `~/.pixeltable/config.toml` (override the file with `PIXELTABLE_CONFIG`). Putting a key only in `~/.hermes/.env` is not enough unless that process exports it. The `pxt` daemon reads config and the environment once, at startup. After either changes, `pxt daemon restart`, then `pxt service restart NAME` for a running service. Until the restart, commands answer 409.

The daemon identity also fingerprints installed package metadata, so after `python3 -m pip install` or uninstall that changes site-packages the client replaces the daemon without a manual `pxt daemon restart` (still restart after env or `config.toml` edits).

Common names: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `TOGETHER_API_KEY`. Gemini accepts `GOOGLE_API_KEY` or `GEMINI_API_KEY` (or `api_key` under `[gemini]`). An OpenAI-compatible proxy uses `OPENAI_BASE_URL` or `[openai] base_url`. DeepSeek uses `DEEPSEEK_BASE_URL` or `[deepseek] base_url`. Ollama uses `OLLAMA_HOST` or `[ollama] host`, not `base_url`. Other providers do not read a Pixeltable base URL. Never pass `api_key=` into the call.

## How to Run

Check the interpreter before any other command:

```bash
python3 -c "import pixeltable as pxt; print(f'Pixeltable {pxt.__version__} ready')"
python3 -m pip show pixeltable
```

If import fails, use the full path of the interpreter that has Pixeltable (conda or a virtualenv) for every later command, including `python3 -m pip`.

**Notebook path.** List tables first, then run short scripts with `terminal`. For more than a few lines, `write_file` a script and execute that file.

```bash
python3 -c "import pixeltable as pxt; print(pxt.list_tables())"
```

```bash
python3 -c "
import pixeltable as pxt
pxt.create_dir('demo', if_exists='ignore')
t = pxt.create_table('demo.docs', {'text': pxt.String}, if_exists='ignore')
t.insert([{'text': 'hello world'}])
print(t.collect())
"
```

**Application path.** From the project directory, with `terminal`:

```bash
python3 -m pip install 'pixeltable[serve]>=0.7.26'
pxt init
pxt service example --out app.py
pxt schema check app.py
pxt lint app.py
pxt schema update app.py my_app
pxt service update app.py my_app -f
pxt service list
```

`my_app` is a catalog directory, not a folder on disk. `pxt lint` reviews `app.py` against `pxt guide review`. Allow 10 minutes, and fix its findings before the first table in the user's catalog. The phases are below. Without a TTY, a pending `pxt service update` exits 3 unless given `-f`. `pxt service list` prints the URL; do not assume port 8000. `pxt service run` is a foreground container entrypoint, not the command to start a service. After a later schema change, routes answer 409 until `pxt service update ... -f` again. Full flags, Cloud, secrets, and retries: `references/apps-and-cloud.md`. Where that file and `pxt guide` disagree, the guide is right.

## Quick Reference

| Operation | Code |
|---|---|
| Create directory | `pxt.create_dir('mydir', if_exists='ignore')` |
| Create table | `pxt.create_table('mydir.t', {'text': pxt.String, 'img': pxt.Image})` |
| Insert rows | `t.insert([{'text': 'hello', 'img': 'path/to/img.jpg'}])` |
| Add computed column | `t.add_computed_column(emb=embed_fn(t.text), if_exists='ignore')` |
| Add embedding index | `t.add_embedding_index('text', embedding=embed_fn, if_exists='ignore')` |
| Similarity search | `t.order_by(t.text.similarity(string='query'), asc=False).limit(5).collect()` |
| Create view | `pxt.create_view('mydir.chunks', t, iterator=document_splitter(t.doc, separators='token_limit', limit=300))` |
| Query with filter | `t.where(t.category == 'science').select(t.text, t.score).collect()` |
| Define a UDF | `@pxt.udf` on a typed function. Optional input is `T \| None` |
| Define a query function | `@pxt.query` returns a query. No `.collect()` inside it |
| Drop table | `pxt.drop_table('mydir.t')` |
| List tables | `pxt.list_tables()` |
| Get existing table | `t = pxt.get_table('mydir.t')` |
| Row count | `t.count()` |
| Read one version | `pxt.get_table('my_app.products:1')` |
| Named snapshot | `pxt.create_snapshot('my_app.baseline', t, if_exists='ignore')` |
| Apply an app | `pxt schema update app.py my_app` then `pxt service update app.py my_app -f` |
| Lint before the first table | `pxt schema check app.py` then `pxt lint app.py` |
| Read release behavior | `pxt guide` or `pxt guide tables` |
| Bind models in a process | `app.TableModel.bind_all('my_app')` |
| List built-in functions | `pxt.list_functions()` or `pxt functions` |
| Update rows by primary key | `t.batch_update([{'id': 1, 'score': 2.0}], if_not_exists='ignore')` |

Column types: `pxt.String`, `pxt.Int`, `pxt.Float`, `pxt.Bool`, `pxt.Timestamp`, `pxt.Json`, `pxt.Array`, `pxt.Image`, `pxt.Video`, `pxt.Audio`, `pxt.Document`. Types are non-nullable by default. Optional is `T | None`. `pxt.Required` was removed in 0.7.25.

**ResultSet.** `.collect()` returns a `ResultSet`. `print(results)` shows a table. `for row in results` yields a dict per row. `results[i]` is that dict, `results['col']` is a list, `results[i, 'col']` is one value. `.to_pandas()` exports. Do not call `.iterrows()`, `.to_string()`, or `results[i][1]`.

Call `.where()` once. A second `.where()` raises. Combine predicates with `&` and `|`.

## Building from a spec

Work through these phases in order. Each phase ends with a check. Start the next one only when it passes. Run the commands with `terminal`.

1. **Separate requirements from the proposed design.** Meet the outcomes, the input files, the API and report contracts, and the acceptance scenarios exactly. The spec's tables, columns, workers, queues, status columns, cron jobs, and metrics tables are a conventional design. Translate them with `references/conventional-design.md`. Do not copy them. A slow step behind an HTTP request is a route with `background=True`, and its job URL is the status to poll. Keep a list of departures for the report.
2. **Look at the data before you create a table.** Read the sample files with plain Python: types, nulls, time zones, formats, duplicates. Do not load them into the project's tables yet.
3. **Design the schema in `app.py`.** Entities, primary keys, types, nullability, and whether each value is stored, computed from its row, or queried across rows: `references/schema-design.md`. An aggregate per base row over a view goes in a second table keyed like the base, with a `@pxt.query` column. Run `pxt guide AREA` before writing each part.
4. **Write derived values as expressions.** A UDF is for one step that has no expression form: `references/expressions.md`. Before writing one, run `pxt functions --search <task>` and `pxt functions --on <Type>`. Python's own operations do not work on a column: no f-strings, `str()`, `is None`, `and`, `or`, or `not`.
5. **Get the design clean before any table exists.** Run `pxt schema check app.py`, then `pxt lint` on `app.py` and the load scripts. Allow 10 minutes. Repeat until it reports no findings, or a remaining finding does not work in this release (say what you tried). A finding stands even when the spec describes that design. Until this passes, try a call with `pxt.eval_udf()`, or tables in a scratch directory (`pxt schema update app.py my_app_dev`) that you drop. Insert a few rows there, never the full data.
6. **Create the tables and load a small sample.** Run `pxt schema update app.py my_app` and insert a few rows. Check `pxt errors`, and compare a few results with an independent calculation. Fix key, type, and nullability mistakes now.
7. **Load everything, serve it, and run the acceptance scenarios.** Run each report, query, and request in the spec, and check the results against the data.
8. **Report.** What you built, each departure from the spec's design and why, each declined lint finding and why, what does not work yet, and Pixeltable gaps (`pxt feedback` in Pitfalls).

Changing a project that already has data: show the plan and ask before you drop, revert, pass `--allow-destructive`, or add or recompute a paid model column on existing rows (`references/safe-changes.md`). Edit the files, run `pxt lint`, then `pxt schema diff app.py my_app`. Additive changes apply directly. Follow that file for a DESTRUCTIVE or UNSUPPORTED change, and ask first.

## Procedure

### 0. Discover existing tables (always run first)

```python
import pixeltable as pxt
print(pxt.list_tables())
```

Reuse a table that already exists:

```python
t = pxt.get_table('images.local_gallery')
print(t.count())
print(t.select(t.image).limit(3).collect())
```

Create a table only when `list_tables()` shows nothing relevant. Pass `if_exists='ignore'` so a re-run is safe. Do not pass `if_exists='replace'` unless the user asked to destroy the table.

### 1. Image search with CLIP (no API key)

```python
import pixeltable as pxt
from pixeltable.functions.huggingface import clip

pxt.create_dir('images', if_exists='ignore')
t = pxt.create_table('images.local_gallery', {'image': pxt.Image}, if_exists='ignore')

embed_fn = clip.using(model_id='openai/clip-vit-base-patch32')
t.add_embedding_index('image', embedding=embed_fn, if_exists='ignore')

if t.count() == 0:
    t.insert([
        {'image': '/path/to/sunset.jpg'},
        {'image': '/path/to/city.jpg'},
    ])

sim = t.image.similarity(string='a sunset over mountains')
results = t.order_by(sim, asc=False).limit(5).select(t.image, sim).collect()
print(results)
```

`embedding=` covers text and image when the function's signature matches both. `image_embed=` alone cannot answer `similarity(string=...)`.

If import reports `numpy.dtype size changed`, reinstall numpy in that same interpreter:

```bash
python3 -m pip install 'numpy>=1.22.4,<2.3.0'
```

If import reports `No module named 'pillow_heif'`:

```bash
python3 -m pip install pillow-heif
```

Public image URLs can be inserted in place of file paths.

### 2. Video captions (requires OPENAI_API_KEY)

`frame_iterator` yields `frame` and `frame_attrs` (`index`, `time`, `key_frame`, and the other pyav fields). It does not yield `frame_idx` or `pos_msec`. Pass the image column itself as `image_url`. Pixeltable serializes it. The API form with a `url` field also works, including a public URL string such as `frames.frame.fileurl`. OpenAI fetches a URL string itself, so that string has to be publicly reachable.

```python
import pixeltable as pxt
from pixeltable.functions.video import frame_iterator
from pixeltable.functions.openai import chat_completions

pxt.create_dir('video', if_exists='ignore')
videos = pxt.create_table('video.raw', {
    'video': pxt.Video,
    'title': pxt.String,
}, if_exists='ignore')
frames = pxt.create_view(
    'video.frames', videos,
    iterator=frame_iterator(videos.video, fps=1.0),
    if_exists='ignore',
)
frames.add_computed_column(
    caption=chat_completions(
        messages=[{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': frames.frame},
            {'type': 'text', 'text': 'Describe this frame in one sentence.'},
        ]}],
        model='gpt-4.1-mini',
    ).choices[0].message.content,
    if_exists='ignore',
)
videos.insert([{'video': '/path/to/video.mp4', 'title': 'Demo'}])
print(frames.select(frames.frame, frames.caption, videos.title).limit(5).collect())
```

Model ids in examples go stale. Check the provider's current list. Extra request fields (`temperature`, `max_tokens`, OpenAI `language` on transcriptions) go in `model_kwargs={}`. An unknown top-level keyword fails. Anthropic `messages` is the exception: it requires top-level `max_tokens=`.

### 3. Document retrieval

`separators='token_limit'` needs `tiktoken`. `separators='sentence'` needs spaCy. The `image` element is supported only with `separators='page'` on PDFs. Default elements are text only.

```python
import pixeltable as pxt
from pixeltable.functions.document import document_splitter
from pixeltable.functions.huggingface import sentence_transformer

pxt.create_dir('rag', if_exists='ignore')
docs = pxt.create_table('rag.docs', {
    'doc': pxt.Document,
    'source': pxt.String,
}, if_exists='ignore')
chunks = pxt.create_view(
    'rag.chunks', docs,
    iterator=document_splitter(docs.doc, separators='token_limit', limit=300),
    if_exists='ignore',
)
embed_fn = sentence_transformer.using(model_id='intfloat/e5-large-v2')
chunks.add_embedding_index('text', embedding=embed_fn, if_exists='ignore')
docs.insert([
    {'doc': '/path/to/paper.pdf', 'source': 'arxiv'},
    {'doc': '/path/to/report.pdf', 'source': 'internal'},
])
sim = chunks.text.similarity(string='What is the main conclusion?')
print(chunks.order_by(sim, asc=False).limit(5).select(
    chunks.text, sim, docs.source
).collect())
```

More notebook recipes: `references/multimodal-pipeline-examples.md`.

### 4. Application file

`pxt service example --out app.py` writes this shape. Edit it, then `pxt schema update app.py my_app`. An annotation is a stored column. An assignment is a computed column. `add_update_route` matches rows by the primary key, so the request body still carries `id`.

```python
import pixeltable as pxt
import pixeltable.functions as pxtf
from pixeltable.serving import FastAPIRouter

TableModel = pxt.model_base()

class Docs(TableModel, name='docs'):
    id = pxt.Column(value=pxtf.uuid.uuid7(), primary_key=True)
    title: pxt.String
    body: pxt.String | None

ingest = FastAPIRouter(name='ingest')
ingest.add_insert_route(
    Docs, path='/docs', inputs=[Docs.title, Docs.body],
    outputs=[Docs.id, Docs.title],
)
```

There is no `pxt.bind_all()` function. After schema update, bind with `app.TableModel.bind_all('my_app')`, then `app.Docs.insert(...)`. Indexes on the model use `__indexes__ = [pxt.EmbeddingIndex(..., name=...)]`. The notebook method spells the same idea `idx_name=`.

Directory names from the project root down to `app.py` must be Python identifiers. `pxt schema check app.py` before the first update. If a warning says an installed package named `app` shadows the project, rename the file. `check` warns and still exits 0. `schema update` does not warn and imports the wrong module.

Cloud sign-in, secrets, and the hosted wait: `references/apps-and-cloud.md`. Ask the user to run `pxt login` in their own terminal. Never ask them to paste a key into the chat.

## Pitfalls

- **Home directory.** Catalog and media live under `PIXELTABLE_HOME` (default `~/.pixeltable`). Media files are in `PIXELTABLE_HOME/media`. Postgres data is `PIXELTABLE_PGDATA` or `PIXELTABLE_HOME/pgdata`. `PXT_HOME` is not a Pixeltable setting.
- **Daemon.** The CLI daemon listens on `127.0.0.1:22089`. Override with `PXT_PORT`. One daemon serves one project per port. A `pxt` command from another project on that port restarts it.
- **`if_exists='ignore'` does not fix logic.** On `create_*` and `add_*` it skips a call that already exists. It does not change an expression. In a notebook, change the expression with `t.alter_computed_column(summary=new_expr)`, which recomputes that column and its dependents. In an app, edit the expression, run `pxt schema update` (existing values stay), then `pxt recompute my_app/docs summary -f`. On insert, `t.insert(rows, if_exists='ignore')` skips rows whose primary key is already present (`row_count_stats.skipped_rows`) and does not evaluate their computed columns. The table needs a primary key. A Json or Array primary key is unsupported.
- **Row counts.** Read `row_count_stats.inserted_rows`, `deleted_rows`, `updated_rows`, and `skipped_rows`. `ins_rows`, `del_rows`, and `upd_rows` were removed in 0.7.25.
- **Built-in functions.** Before writing a UDF, check `pixeltable.functions` with `pxt.list_functions()` or `pxt functions`. The list includes functions, aggregates, and iterators, with signatures. Filter with a module (`pxt.list_functions('video')`, `pxt functions video`), `on=pxt.Json` (`pxt functions --on Json`), `search=` (`pxt functions --search detect`), or `kind=` (`pxt functions --kind udf`). Try one on Python values with `pxt.eval_udf(excerpt, 'hello world', n=4)`. A media argument can be a path or URL. Aggregates and iterators cannot be evaluated this way.
- **Batch update.** `t.batch_update([{'id': 1, 'score': 2.0}], if_not_exists='ignore')` updates rows by primary key. `cascade=`, `if_not_exists=`, and `return_rows=` are keyword-only. `if_not_exists` is `'error'`, `'ignore'`, or `'insert'`.
- **Type changes.** Changing a column's type, nullability, or `stored` flag is unsupported. `--allow-destructive` does not apply it. Rename a computed column in one `--allow-destructive -f` pass. Declare `T | None` before data exists when the column must accept nulls.
- **Recompute.** `t.recompute_columns('summary', errors_only=True)`. The column is a positional argument, not `columns=[...]`.
- **Nullable UDF parameters.** A non-nullable parameter that receives `None` skips the call. The cell is `None` and `errormsg` is empty. Annotate `x: str | None` and handle `None`.
- **Provider retries.** OpenAI, Anthropic, and Gemini retry rate-limit failures up to 10 times. Other providers retry up to 3 times, paced by `rate_limit` (600 requests a minute when unset). HTTP 429, 503, 408, and 504, plus connection errors and timeouts, are retried, and `Retry-After` is honored. Do not wrap the call in `tenacity` or another client. A cell that still fails is listed by `pxt errors PATH`.
- **`next:` lines.** Since Pixeltable 0.7.20, a command refused for want of `-f` or `--allow-destructive` exits 3 and ends with `next: <command>  # <what it does>`. Run that command when it does what the user asked. Ask first when it drops data, stops or restarts what others call, or recomputes rows the user did not mention. `pxt errors PATH` prints a `next:` line for each recomputable failed column. A snapshot column never changes, so it names no recompute. A hosted wait stopped with SIGTERM exits 143, and Ctrl-C exits 130 (0.7.22+). Both print a `next:` line (`pxt db status ...` for a database change, `pxt service list ...` for a service) and the change continues in Cloud. Run that line.
- **Gaps.** When Pixeltable cannot do what the task needs, or you work around it, show the user `pxt feedback --kind gap '<what was needed, what you tried, what happened>'`. That prints a preview and sends nothing. Add `--send` only after they agree. Single quotes keep the shell from running a command or expanding a variable in the text. Use placeholder data. Never put customer names, hosts, paths, or secrets in the text.
- **Files are not the store.** Embeddings, caches, and progress markers that the app reads back belong in a table, an embedding index, or a stored computed column. JSON, pickle, and NumPy files are exports. Do not wrap a provider call in `tenacity` or a second client. Provider calls retry on their own (`pxt guide providers`).
- **First import is slow.** The first `import pixeltable` prepares PostgreSQL. Later imports are faster.
- **Wrong interpreter.** `python3 -c "import pixeltable"` must succeed in the interpreter you will keep using.
- **Versions.** `t.history()` lists versions. `pxt.get_table('my_app.products:1')` reads that version and does not take writes. `pxt.create_snapshot('my_app.baseline', t, if_exists='ignore')` stores a named frozen copy. `t.revert()` and `pxt revert` drop the latest version permanently. Revert cannot pass version 0, and it refuses while a snapshot still references the current version. Run `pxt history` first.

| Wrong | Correct |
|---|---|
| `openai.vision(...)` | Deprecated since 0.5.18. Use `chat_completions` with `image_url` set to the image column, or `responses` |
| `{'image_url': {'url': frames.frame}}` | `{'type': 'image_url', 'image_url': frames.frame}`. The API form with `'type': 'image_url'` and a `url` field also works. A URL string must be public |
| `add_query_route(..., one_row=True)` or `@pxt.query(return_scalar=...)` | Removed in 0.7.22. Shape follows the query. An aggregate without `group_by()`, or a literal `limit(1)`, is one row (no row is a 404). One unnamed expression returns values. `select(text=t.text)` keeps dicts |
| `openai.decisions(...).choices` | `decisions(input, questions=..., model=...).answers`, in question order. `model` is required. Needs `openai>=3.32` (0.7.22+) |
| `from pixeltable.iterators import FrameIterator` | Removed in 0.7.25 (the import fails). `from pixeltable.functions.video import frame_iterator` |
| `pxt.Required[pxt.String]` | Removed in 0.7.25. Non-nullable by default. Optional is `T \| None` |
| `f'{t.title}'` or `'{}'.format(t.title)` | Raises on a Pixeltable expression. Concatenate with `+`, or `pxt.functions.string.format('Hello {0}', t.title)` |
| `row_count_stats.ins_rows` | `inserted_rows`. Also `deleted_rows`, `updated_rows`, and `skipped_rows` |
| `t.col.similarity('query')` | `t.col.similarity(string='query')`. Also `image=`, `audio=`, `video=`, `document=`, `vector=`. `idx=` picks among indexes |
| `t.col.select()` / `t.col.count()` | Those ColumnRef helpers do not exist. Use `t.select(t.col)...` and `t.count()`. `t.show()` and `t.head()` still exist on the table |
| `t.where(a).where(b)` | One `.where()`. Combine with `&` and `\|` |
| `chat_completions(..., temperature=0)` | `model_kwargs={'temperature': 0}` |
| `generate_videos(...)` | `generate_video(prompt, model='gemini-omni-1.1-flash')` from `pixeltable.functions.gemini`. `model` is keyword-only. Extra fields go in `config=` |
| `pxt.Table(...)` or `pxt.connect(...)` | `pxt.create_table(...)` and `pxt.get_table(...)` |
| `for row in data: model.predict(row)` | A computed column, which runs on insert |

## Troubleshooting

- After API keys or `config.toml` change, run `pxt daemon restart`, then `pxt service restart NAME` for a running service. The daemon reads the environment and config once, at startup. After `python3 -m pip install` or uninstall that changes site-packages, the client replaces the daemon without that restart.
- Define `@pxt.udf` and `@pxt.query` in a module that `pxt schema update` imports. A script run as `__main__` is not that module.
- `order_by` on a Python UDF expression has no SQL translation. Descending (`asc=False`) raises `AttributeError`. Ascending does not sort by that expression. Order by a stored column.

## Verification

Run from the installed skill directory. The helper creates a uuid-suffixed scratch directory, inserts two rows, then drops only that directory. Existing tables stay in place.

```bash
python3 scripts/verify.py
```

The same check as a pasteable snippet:

```python
import uuid
import pixeltable as pxt

existing = set(pxt.list_tables())
ns = 'pxtverify_' + uuid.uuid4().hex
pxt.create_dir(ns)
t = pxt.create_table(ns + '.probe', {'text': pxt.String})
t.insert([{'text': 'hello'}, {'text': 'world'}])
assert t.count() == 2
pxt.drop_dir(ns, force=True)
assert existing <= set(pxt.list_tables())
print('Pixeltable verification passed')
```

## Where to look

| Need | File |
|---|---|
| Turn a spec's workers, queues, and status columns into tables | `references/conventional-design.md` |
| Keys, types, nullability, references, history | `references/schema-design.md` |
| Expressions, and when to write a UDF | `references/expressions.md` |
| Drops, recomputes, schema changes on a project with data | `references/safe-changes.md` |
| Wrong stack | `references/anti-patterns.md` |
| CLI, Cloud sign-in, secrets, hosted wait, retries, API traps | `references/apps-and-cloud.md` |
| How this release behaves in one area | `pxt guide` (tables, expressions, queries, views, indexes, udfs, json, providers, serving, cli, cloud) |
| Versions, snapshots, time travel | `references/apps-and-cloud.md` |
| Hermes MCP config and tool names | `references/mcp-integration.md` |
| Notebook recipes (audio, chained summary) | `references/multimodal-pipeline-examples.md` |
