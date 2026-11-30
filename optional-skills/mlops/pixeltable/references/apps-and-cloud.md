# Apps, CLI, Cloud, and retries

Hermes runs these commands with `terminal`. Install with `python3 -m pip`, not a bare `pip`, so the interpreter matches the one that imports Pixeltable. Python 3.11 or newer. Official CLI reference: https://docs.pixeltable.com/platform/cli

Release-specific flags, exit codes, error codes, and known issues also live in `pxt guide` (areas: `cli`, `cloud`, `providers`, `serving`, `tables`). `pxt guide` and `pxt lint` need Pixeltable 0.7.26 or newer. Where this file and the installed guide disagree, the guide is right. Build from a spec in the phases in `SKILL.md`.

There is no `pxt serve`, `pxt deploy`, `pxt app`, or `pxt db create`. `pxt db update` creates a hosted database. Do not write a `[tool.pixeltable.service]` table. Hosted service size is `[pixeltable.database.services.'<path>']` in `pixeltable.toml`, or `[tool.pixeltable.database.services.'<path>']` in `pyproject.toml`.

## Application contract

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

- `pxt init` marks the project root. A fresh directory gets `pixeltable.toml`. An existing `pyproject.toml` gets `[[tool.pixeltable.database]]` appended. Nested under another root, it exits 3. It also exits 3 for the home directory, a directory above it, or the Pixeltable home (0.7.22+). `pxt db diff` and `pxt db update` refuse those roots too, because the project archive will not include the home directory.
- `pxt schema update` creates or migrates tables. It does not start HTTP. An additive or no-op schema update does not prompt.
- `pxt service update` starts or restarts HTTP. It does not create tables. Without a TTY, a pending update exits 3 unless given `-f`.
- `pxt schema check APP` before the first update. It reads no catalog. It warns when an installed package shadows a project module (`app` is the usual collision). `check` still exits 0. `schema update` and `service update` do not warn, and they import the installed package.
- Names of directories from the project root to `app.py` must be Python identifiers.
- `my_app` is a catalog directory. Local handle: `pxt.get_table('my_app.docs')`. After import, `app.TableModel.bind_all('my_app')`. There is no module-level `pxt.bind_all()` or `pxt.create_all()`.
- Do not call `pxt.create_table()` or `pxt.get_table()` at import time in `app.py`. Import must not mutate the catalog.
- `pxt service list` prints the assigned URL. Do not hard-code port 8000. `pxt service run` stays in the foreground for a container entrypoint and is not recorded by `list` or `stop`.
- After `pxt schema update` changes a table, its routes answer 409 until `pxt service update ... -f`. The restarted service keeps its port.
- A safe alter of a computed expression records the new expression and does not recompute existing rows. Follow it with `pxt recompute my_app/docs summary -f`.
- Dropping a column or index is DESTRUCTIVE and needs `--allow-destructive`. Without that flag the whole plan applies nothing.
- A type change, a nullability change, or a `stored` change is UNSUPPORTED. No flag applies it, including `--allow-destructive`. Rename the computed column instead (one `--allow-destructive -f` pass). A stored-column rename drops its data, so declare `T | None` up front when nulls are required.
- UDFs are stored as a module path relative to the project root (`app.excerpt`).

Notebook equivalent of a logic fix: `t.alter_computed_column(summary=new_expr)`. That recomputes the column and its dependents. `if_exists='ignore'` does not.

## Exit codes

Since Pixeltable 0.7.20: `0` is done. `1` is an error, including a usage error from `schema`, `service`, `db`, and `init`. `2` is a usage error from any other command (for example `pxt feedback` without `--kind`), pending changes on a `schema`, `service`, or `db` plan (`diff` or `-n`), or a hosted change still under way after the three-hour wait. `3` is refused, for want of `-f` or `--allow-destructive`, or because the prompt was declined. A catalog dry run such as `pxt drop PATH -n` exits `0`.

A failed request ends with its code, as in `[TABLE_NOT_FOUND]`. With `--json` it prints `error_code`, `message`, and `retryable`, and `retry_after` when Cloud gives a wait. In text output, `PLAN_LIMIT`, `PAYMENT_REQUIRED`, and `STORE_FULL` print Cloud's reason with no error code after it. Tell the user. Do not retry those. `next:` on stderr names the command that finishes the job.

Without a TTY, a prompt exits 3 and prints `next: <the same command with -f>  # <what it does>`. With `--json` that refusal is `{"error_code": "CONFIRMATION_REQUIRED", "next": [{"command", "effect"}]}`. `schema update`, `service update`, and `db update` print the refused plan instead of that document. `--json` is also accepted by `pxt usage`, `pxt feedback`, and `pxt functions`.

A person who declines a prompt also exits 3. With `--json` that document is `CONFIRMATION_DECLINED` and has no `next` (0.7.22+). A destructive plan without `--allow-destructive` is `DESTRUCTIVE_SCHEMA_CHANGE` and carries `next`. A plan the database blocks is `PLAN_BLOCKED`, exits 1, and names the command that unblocks it.

A hosted wait stopped with Ctrl-C exits 130. SIGTERM, which a tool timeout sends on Linux and macOS, exits 143 (0.7.22+). Both print a `next:` line and leave the change running in Cloud. A database wait names `pxt db status ...`. A service wait names `pxt service list ...`. Run that line. Off a TTY the wait prints a progress line on stderr when the step changes and at least once a minute. On a terminal the spinner is on stderr.

## Daemon and config

The first catalog command starts a daemon at `127.0.0.1:22089` unless `PXT_PORT` is set. `pxt daemon status`, `stop`, `start`, `restart`.

The daemon reads `config.toml` and the environment once. Local services inherit that copy. After a new key is exported or `config.toml` changes, every command answers 409 until `pxt daemon restart`, then `pxt service restart NAME`.

The daemon identity also fingerprints installed package metadata, so after `python3 -m pip install` or uninstall that changes site-packages the client replaces the daemon without a manual `pxt daemon restart` (still restart after env or `config.toml` edits).

Home is `PIXELTABLE_HOME` (default `~/.pixeltable`). Config file is `PIXELTABLE_CONFIG` or `PIXELTABLE_HOME/config.toml`. Postgres data is `PIXELTABLE_PGDATA` or `PIXELTABLE_HOME/pgdata`. Media is `PIXELTABLE_HOME/media`. `PXT_HOME` is not read.

On Linux and macOS the embedded Postgres uses a Unix socket, chosen so it does not collide with TCP 5432. Windows picks a free TCP port. Do not aim users at port 5432.

Provider keys come from the environment or the config file, never from `api_key=` on the call. Gemini accepts `GOOGLE_API_KEY` or `GEMINI_API_KEY`, or `[gemini] api_key`. An OpenAI-compatible proxy is `OPENAI_BASE_URL` or `[openai] base_url`. DeepSeek is `DEEPSEEK_BASE_URL` or `[deepseek] base_url` (0.7.22+). Ollama is `OLLAMA_HOST` or `[ollama] host`. Other providers do not read a Pixeltable `base_url`.

## Cloud sign-in, databases, and secrets

`pxt login` uses an OAuth device grant and waits up to 10 minutes. That is longer than most agent tool calls. Ask the user to run `pxt login` in their own terminal, then check with `pxt whoami`. `PIXELTABLE_API_KEY`, or `api_key` under `[pixeltable]`, wins over the cached session and does not expire. Never ask the user to paste a secret into the chat.

A new account has no organization. `pxt org create NAME` creates one and its first database. URIs are `pxt://org` or `pxt://org:db`.

Hosted order:

```bash
pxt db update pxt://org:db --add-config-entry -f
pxt schema update app.py pxt://org:db -f
pxt service update app.py pxt://org:db -f
```

`pxt db update` uploads the project and sets the image and workers. It does not load secrets, rows, or HTTP. Prefer `--add-config-entry` on `pxt db diff` or `pxt db update` over writing the hosted `[[pixeltable.database]]` entry by hand. The flag appends `name = 'pxt://org:db'` unless an entry already matches. `pxt db diff pxt://org:db --add-config-entry` appends it, then previews the deployment. `pxt db update ... --add-config-entry` creates the database in one command. A URI with no matching entry is an error, and the error names `pxt db diff <uri> --add-config-entry`. A hand edit can collide with the local entry or put `name` on it. If `pxt db diff` says the hosted project is behind the working copy, run `pxt db update` before schema or service. Taking capacity away needs `--allow-destructive`. `pxt db delete` removes the database and its storage. Without a TTY it exits 3 unless given `-f`.

Non-secret settings (`vars`, `db_*`, and section values such as `[openai] base_url`) reach a hosted database without an upload. `pxt db diff --json` reports those changes under target `config`. Applying them restarts the database so the pods read the new settings. Size a hosted service on the hosted database entry, after that entry: `[pixeltable.database.services.'<path>']` in `pixeltable.toml`, or `[tool.pixeltable.database.services.'<path>']` in `pyproject.toml`. Fields are `cpu`, `memory_mb`, `workers`, and `file_cache_gb`. The path is `'<directory>/<service name>'`, or the name alone at the database root. `services` on the local entry is an error. `pxt service update` applies the size. A change to a service's `workers` does not restart that service. Any other size field does. A setting left out keeps the current value.

These `pxt db` verbs wait until Cloud finishes the change: `update`, `start`, `stop`, `restart`, `retry`, `build-image`, `delete`. `--no-wait` exists only on those verbs. It returns once Cloud accepts the change. Ctrl-C (exit 130) or SIGTERM (exit 143) also stops only the waiting. The change keeps running, and stderr prints `next: pxt db status pxt://org:db`. Run that line. Off a TTY the wait prints a progress line on stderr when the step changes and at least once a minute. On a terminal the spinner is on stderr. After three hours the command exits 2 and the change is still in progress. Follow a timed-out or `--no-wait` call with `pxt db status pxt://org:db`.

`pxt service update` has no `--no-wait`. On a hosted target it waits for the receipt. `pxt schema update` is separate from that wait flag. A failed hosted update can be retried unchanged with `pxt db retry pxt://org:db` or `pxt service retry pxt://org:db/NAME`, or by running the same `pxt db update` again.

Secrets:

```bash
pxt secret set pxt://org OPENAI_API_KEY=<value>
```

Also `pxt://org:db` for one database. An org secret applies to every database in the org. A database secret wins on the same name. The `PIXELTABLE_` prefix is reserved and refused. A `secrets` mapping inside `pixeltable.toml` fails to load. `pxt db update` also refuses a secret key in the project config, such as `[openai] api_key`. Remove it and use `pxt secret set`. Give the user the `pxt secret set` command to run themselves. Do not put the value in the command you run.

When Pixeltable cannot do the task, or you work around it, show the user `pxt feedback --kind gap '<what was needed, what you tried, what happened>'`. The command prints a preview and sends nothing. Add `--send` only after they agree. With `DO_NOT_TRACK` set to `1`, `true`, or `yes` (trimmed, any case), `--send` exits 3, sends nothing, and prints no `next:` line. Any other value, including empty, still sends. Single quotes keep the shell from running a command or expanding a variable in the text. Use placeholder data. Never put customer names, hosts, paths, or secrets in the text.

A process reads secrets once, at startup. After `pxt secret set` or `pxt secret delete`, run `pxt db restart pxt://org:db` and `pxt service restart pxt://org:db/NAME`. On Cloud, a proxy is `pxt secret set pxt://org OPENAI_BASE_URL=https://<proxy>/v1`, then those restarts.

Hosted media defaults to the database home bucket unless a column sets `destination=`, or the database entry sets `db_input_media_dest` / `db_output_media_dest`. The bucket is private. Sharing uses a signed URL from the storage API, not a public object link. See https://docs.pixeltable.com/cloud

Some older notes say a hosted command can fail with `CLIENT_OUTDATED` when the local install predates the control-plane protocol. That string is not raised by current Pixeltable. If a hosted command fails, read the error it actually printed and run `pxt <command> --help`.

## Retries and proxies

A computed column that calls a provider retries on its own.

- OpenAI, Anthropic, and Gemini use the rate-limit scheduler and retry up to 10 times.
- Other providers use the request-rate scheduler and retry up to 3 times. The pace is `rate_limit` in that provider's config section, 600 requests a minute when unset.
- Retried failures: HTTP 429, 503, 408, and 504, connection errors, and timeouts. A `Retry-After` value is honored, capped at 60 seconds.
- A cell that still fails keeps the error. `pxt errors PATH` lists it (the table needs a primary key). `pxt recompute PATH COLUMN --errors-only -f` runs that column again. Notebook form: `t.recompute_columns('summary', errors_only=True)`.

Do not add a retry loop, `tenacity`, or a second client around the call.

OpenAI reads `OPENAI_BASE_URL` or `[openai] base_url`. DeepSeek reads `DEEPSEEK_BASE_URL` or `[deepseek] base_url` (0.7.22+). Pointing `[openai] base_url` at Ollama does nothing. Set `OLLAMA_HOST` instead.

## Versioning

Every insert, update, delete, and schema change adds a version. `t.history()` lists them. `pxt.get_table('my_app.products:1')` is that version. A version pin is a snapshot, so it does not take new writes. `pxt.create_snapshot('my_app.products_baseline', t, if_exists='ignore')` stores a named frozen copy. Later inserts, updates, and deletes on `t` leave it unchanged. `create_view(..., is_snapshot=True)` is the same as `create_snapshot`. `t.revert()` and `pxt revert` permanently drop the latest version. Run `pxt history` first. Revert cannot pass version 0, and it refuses while a snapshot still references the current version.

## Query routes

`add_query_route` wraps a `@pxt.query` or `pxt.retrieval_udf`. There is no `one_row=` argument (0.7.22+). `@pxt.query(return_scalar=...)` is an unknown argument and raises. The response follows the query:

- Several rows, one unnamed expression (`select(t.text)`): a JSON array of values.
- Several rows, any other select list: `{"rows": [...]}`.
- At most one row, from an aggregate without `group_by()` or a literal `limit(1)`: the row, or the value when the expression is unnamed. No row is a 404.
- `limit(n)` with a parameter stays multi-row even when `n` is 1.
- Name the column (`select(text=t.text)`) to keep objects instead of bare values.
- A stored query function keeps the shape it was created with. An older function whose return type is untyped Json stays a list of dicts.

`return_fileresponse=True` requires a single-row query and returns the one media column as a file. It cannot be combined with `background=True`.

`background=True` returns `{"id", "job_url"}`. Poll `job_url`. Status is `pending`, `done`, or `error`. `done` carries `result`. `error` carries `error` and `error_detail`. Each router accepts at most 64 unfinished background jobs on a service instance. A refused submit is HTTP 503, `error_code` `JOB_REFUSED`, and `retryable` true.

A computed column that raises during an insert or update route fails the request and stores nothing. `detail` is `{"error_code", "message", "retryable"}`, plus `retry_after` when set. A `Retry-After` header goes out with every error that has a `retry_after` (0.7.22+). Retry when `retryable` is true. After a schema change, routes still answer 409 until `pxt service update ... -f`.

`pxt.retrieval_udf(..., limit=1)` returns the matching row as a dict, or `None`. A larger `limit` returns a list.

## OpenAI decisions

`from pixeltable.functions.openai import decisions`. `decisions(input, questions=..., model=...)` answers predicate, choice, and score questions (0.7.22+, package `openai>=3.32`). `model` is required. Read `.answers` in question order. Do not read `.choices[0].message.content` on this result.

## Coding-agent APIs

Before writing a UDF, check `pixeltable.functions` with `pxt.list_functions()` or `pxt functions`. The list includes functions, aggregates, and iterators, with signatures and the first paragraph of each docstring. Filter with a module (`pxt.list_functions('video')`, `pxt functions video`), `on=pxt.Json` (`pxt functions --on Json`), `search=` (`pxt functions --search detect`), or `kind=` (`pxt functions --kind udf`). `pxt functions --json` emits the records.

Try a UDF on Python values without a table: `pxt.eval_udf(excerpt, 'hello world', n=4)`. The first argument is the function. A media argument can be a path or URL. Aggregates and iterators cannot be evaluated this way.

`t.batch_update([{'id': 1, 'score': 2.0}], if_not_exists='ignore')` updates rows by primary key. `cascade=`, `if_not_exists=`, and `return_rows=` are keyword-only (0.7.25). `if_not_exists` is `'error'`, `'ignore'`, or `'insert'`.

Counts on `UpdateStatus.row_count_stats` are `inserted_rows`, `deleted_rows`, `updated_rows`, and `skipped_rows`. `ins_rows`, `del_rows`, and `upd_rows` were removed in 0.7.25. On a table with a primary key, `t.insert(rows, if_exists='ignore')` skips rows whose key is already present (`skipped_rows`). Their computed columns are not evaluated. The table needs a primary key, and that key cannot be Json or Array. `if_exists='ignore'` on `create_*` and `add_*` skips a call that already exists.

## Call shapes that differ from the HTTP APIs

| Wrong | Correct |
|---|---|
| `{'image_url': {'url': t.image}}` | `{'type': 'image_url', 'image_url': t.image}` inside `chat_completions`. Pixeltable serializes the image column. The API form `{'type': 'image_url', 'image_url': {'url': t.image}}` also works, as does a public URL string such as `t.image.fileurl`. OpenAI fetches a URL itself |
| `add_query_route(..., one_row=True)` or `@pxt.query(return_scalar=...)` | Removed in 0.7.22. The response shape follows the query. See Query routes |
| `openai.vision(...)` | Deprecated since 0.5.18. `chat_completions` or `responses` |
| `transcriptions(..., language='en')` | The signature is `(audio, *, model, model_kwargs=None)`. Put `language` in `model_kwargs`. The docstring example that passes `language=` is stale |
| `messages(..., max_tokens=...)` omitted | Anthropic `messages` requires top-level `max_tokens=` |
| `chat_completions(..., temperature=0)` | `model_kwargs={'temperature': 0}` on OpenAI and the other OpenAI-compatible providers. Gemini uses `config=`. Bedrock `converse` uses `inference_config=`. Ollama uses `options=`. vLLM uses `sampling_params=` |
| `generate_videos(...)` | `generate_video(prompt, model='gemini-omni-1.1-flash')` from `pixeltable.functions.gemini`. `model` is keyword-only. Extra fields go in `config=` |
| `similarity('query')` | `similarity(string='query')`. Also `image=`, `audio=`, `video=`, `document=`, `vector=`. `idx=` selects among indexes on one column |
| `EmbeddingIndex(col, image_embed=clip)` for text queries | `embedding=` when the function covers text and image, or both `string_embed=` and `image_embed=` |
| `add_embedding_index(..., name=)` | Notebook: `idx_name=`. Model DSL: `EmbeddingIndex(..., name=)` |
| `make_video(order_by=t.pos)` | `make_video` is `requires_order_by`. The order key is the first positional argument: `make_video(t.pos, t.frame, fps=25)`. `order_by=` raises |
| `uuid_col.astype(pxt.String)` | `uuid.to_string()` from `pixeltable.functions.uuid` |
| `json_col.astype(pxt.String)` on a dict or list | `pxtf.json.dumps(json_col)`. Insert fails with `Expected string, got dict` |
| `recompute_columns(columns=['summary'])` | `t.recompute_columns('summary', errors_only=True)` |
| `t.where(a).where(b)` | One `where()`. Compose with `&` and `\|` |
| `pxt.Required[pxt.String]` | Removed in 0.7.25. Non-nullable is the default. Optional is `T \| None` |
| `@pxt.udf def f(x: str)` over a nullable column | Annotate `x: str \| None`. Otherwise a `None` input skips the call and leaves `errormsg` empty |
| `whisper.load_model(...)` inside the UDF body | Weights reload every row. Use `pixeltable.functions.whisper.transcribe`, or a module-scope loader |
| `from pixeltable.iterators import ...` | Removed in 0.7.25 (the import fails). Import the function from `pixeltable.functions.*`, for example `from pixeltable.functions.video import frame_iterator` |
| `f'{t.title}'` or `'{}'.format(t.title)` | Raises on a Pixeltable expression. Concatenate with `+`, or `pxt.functions.string.format('Hello {0}', t.title)` |
| `row_count_stats.ins_rows` | `inserted_rows`. Also `deleted_rows`, `updated_rows`, and `skipped_rows` |

Extract the text field before embedding or concatenating: `.choices[0].message.content` for OpenAI-compatible chat, `.output_text` for OpenAI `responses`, `.content[0].text` for Anthropic. A Json field that holds a string needs `.astype(pxt.String)` before string operations. That cast is for a string value, not for a dict or list.

`frame_iterator` output columns are `frame` and `frame_attrs` (`index`, `time`, `key_frame`, and the other pyav fields). `fps` is a float (`fps=1.0`). `document_splitter(..., separators='token_limit')` needs `tiktoken`. `separators='sentence'` needs spaCy.

Model ids in any example are illustrations. Confirm the provider's current id. `sentence_transformer` takes `model_id=`. Most chat functions take `model=`.

Gemini video. Video generation uses Omni models via `generate_video` (e.g. `model='gemini-omni-1.1-flash'`). The call is `generate_video(prompt, model='gemini-omni-1.1-flash')` from `pixeltable.functions.gemini`. `model` is keyword-only. There is no `generate_videos`.
