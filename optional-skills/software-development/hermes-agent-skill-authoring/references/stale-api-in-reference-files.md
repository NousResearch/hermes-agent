# Stale API in a package's reference files

A package that teaches a library API states the current API in a top-level note and demonstrates it in the fenced code blocks under `references/`. When only the note was updated, the package contradicts itself: a reader who loads a reference file gets the removed API, a reader who reads only `SKILL.md` gets the right one.

The class is easy to miss because no existing gate looks inside a code block. The frontmatter audit reads metadata, the prose-pointer audit reads pointer sections, the loader battery reads file sets and caps. A package can pass every gate and still teach a dead API.

## Diagnose before you rewrite

### 1. Prove the drift exists

`scripts/scan-package-api-drift.py` reports the candidates, so you do not have to search blind:

```
scripts/scan-package-api-drift.py --package mlops/inference/outlines \
    --pattern 'outlines\.generate\.' --pattern 'outlines\.models\.transformers'
```

The scanner clusters the stale blocks BY SHAPE — the normalised stale lines — so the rewrite cost is a shape count rather than a block count. A package with 60 stale blocks across 20 shapes is 20 edits; a package with 60 stale blocks across 60 shapes is 60 edits. Know which you have before you start.

It also separates top-level `SKILL.md` hits from reference hits, and classifies a top-level hit as `declared-removed` when the symbol appears next to removal language. That is a heuristic to adjudicate, not a verdict: read each hit and decide.

Run `--self-test` before trusting a scan of a real tree.

### 2. Establish the current API from the library's own source

Published docs can 404, can describe an older release, and can disagree with the installed version. The authoritative statement of what a library accepts is the library's own code. Read the installed package, or download the distribution for the version your package targets, and read the actual signature:

```
wheel_dir="$(mktemp -d)"
pip download outlines==1.2.9 --no-deps -d "$wheel_dir"
python -c "import zipfile,glob,sys; print(zipfile.ZipFile(glob.glob(sys.argv[1] + '/*.whl')[0]).read('outlines/models/vllm.py').decode())" "$wheel_dir"
```

Reading the wheel's source needs NO import and no interpreter compatibility, so it is the reliable half of the probe. IMPORTING the library is the half that gives you the runtime truth — the actual signature, the exported names, the exception a constraint path raises — so it is worth doing when the interpreter can load it. **A MODERN LIBRARY CAN REQUIRE A NEWER INTERPRETER THAN THE ONE AT HAND**, because a package that uses PEP 604 union syntax in its annotations fails at IMPORT time on an older interpreter with a `TypeError` about `type | _GenericAlias` that looks like a bug in the library and is not. When the import fails that way, the version skew is the cause: build the probe environment with a NEWER interpreter and re-run, rather than reading the failure as evidence about the API. Check which interpreter the probe uses before concluding anything from an import error.

Two probe patterns, in order of preference: read the downloaded wheel's source for the SIGNATURE, then import in a fresh environment for the RUNTIME behaviour.

Check FIVE things that a tutorial will not tell you:

- does the FUNCTION still exist at that version, or is the module gone entirely (a `generate.py` that no longer ships)?
- what is the ARGUMENT LIST — how many positionals, and what TYPE does the first one take (a client object versus the engine object the old example passed)?
- what is the RETURN TYPE — an object, a dict, a JSON string? A return-type change is the defect that a symbol rename misses.
- does the constructor FORWARD its `**kwargs` to a downstream client, and does THAT client accept them? A constructor whose own signature takes `**kwargs` will swallow any keyword, so the call site reads as valid while the forwarded keyword raises `TypeError` several layers down.
- is the replacement BACKEND CAPABLE of what the example demonstrates? Two backends of the same library can differ in capability, and the surviving class is not always a substitute for the removed one.

#### The capability question, and why the surviving class is often NOT the substitute

The removed class usually has no one-for-one replacement, so the rewrite picks the nearest surviving class — and the example then quietly stops working, because the substitute does not support the FEATURE the example demonstrates. A remote API backend and a local model backend are the same library and different products: the remote one has no token access, so it cannot enforce a regex, a selection list or a stop condition, while the local one can.

So classify the example by what it DEMONSTRATES, not by which class replaced the removed one:

| The example demonstrates | Substitute with |
|---|---|
| a regex / selection / stop-constrained output | a LOCAL backend — the one with token access |
| plain chat, `gen()`, or an unconstrained completion | the remote API backend, which is cheaper and needs no GPU |
| structured output from a hosted service | the remote backend, but only where the service's own schema mode is used |

When the removed class was itself a REMOTE backend and the example is constraint-heavy, the correct rewrite moves the example to a LOCAL backend rather than to another remote one. Read the backend's own capability check in the library source — the constraint-support path usually raises rather than falling back, so the failure is loud, but only when the example is actually run.

#### The forwarded-kwarg trap

A wrapper constructor that accepts `**kwargs` and passes them to a vendor client gives its OWN signature no discriminating power: any keyword looks accepted. The invalid keyword then fails inside the vendor constructor, with a traceback that names the vendor rather than the wrapper, so the error reads like a vendor bug rather than a broken example.

Two ways to catch it:

- Read the wrapper's body, not its signature, and follow where `**kwargs` lands. Then check the destination constructor's signature.
- Construct the object with the example's keywords and see whether it raises. This needs no network and no credentials for the constructor itself.

The same trap hides a VALID keyword in an INVALID position: a constructor may accept `max_tokens` while the parameter it forwards to expects `max_completion_tokens`, or a sampling parameter belongs on the generation call rather than on the model object. Where a library splits parameters across the model and the call, the model object takes the CLIENT options and the call takes the SAMPLING options — a configuration block that puts both on the constructor is wrong in a way no signature check will catch, because the constructor accepts `**kwargs`.

#### Decide validity by CONSTRUCTING the object, not by introspecting it

The constructor is the arbiter, and a class's own field list is a WEAKER proxy than it looks. A config class inherits its fields from a base class, so the inherited field is absent from the subclass's declared fields — a probe that reads the subclass's field list reports a VALID inherited keyword as invalid, and the repair then renames a parameter that works exactly as written:

```python
GRPOConfig(max_completion_length=512)   # accepted
GRPOConfig(max_new_tokens=512)         # TypeError
```

**Read the signature of the class you actually instantiate, including the base it inherits from** — `dataclasses.fields()` on the subclass returns only the subclass's own declarations, so it is the wrong source for what the constructor accepts.

### 3. Separate inherited drift from local regression

Compare the installed package against upstream at the revision it was ported from. If the upstream copy contains the SAME stale shapes, the drift is INHERITED, not a local regression. This distinction decides the remedy:

- **Inherited, upstream still ships it** — a local fix DIVERGES from upstream and becomes a maintenance liability. Do not fix it silently under the porting umbrella; route it to an upstream PR.
- **Inherited, upstream DROPPED the package** — there is no upstream copy to diverge from, so the local fix is the only fix. Author it, and record that it now has no upstream counterpart.
- **Local-only** — a genuine local regression; fix in place.

### 4. Classify each shape before editing

Not every stale shape is the same work:

| Shape class | Work | Trap |
|---|---|---|
| Argument renamed | one token, assertion-guarded | none |
| Argument list changed | restructure the call | the old call still looks plausible |
| Module removed | pick the surviving helper | the old helper may still be IMPORTABLE in a stale env |
| Return type changed | add a parse/validate step | **the call site compiles and then fails at runtime** |
| Constructor missing | rewrite the backend selection | the note and the body may disagree about the fix |
| Class removed, no equivalent | substitute a NEARER class, then re-check CAPABILITY | the substitute parses but cannot do what the example shows |
| Kwarg moved to another object | move it, do not delete it | the old object still accepts `**kwargs`, so the wrong placement is silent |

The last four are where a mechanical sweep silently produces broken code. The last two are also where the sweep produces code that is BROKEN WITHOUT LOOKING BROKEN — no NameError, no TypeError, no missing import — so they survive every check that does not consult the library itself.

### 5. Adjudicate every RESOLVER finding before you edit the package

A static resolver is a CANDIDATE source, not an oracle: it reports a call as stale when it cannot BIND the name, and a name it cannot bind is usually the RESOLVER's defect rather than the package's. Five binding failures produce findings on CORRECT code, and every one of them is silent — the package looks broken and the repair makes it wrong:

- **A class whose metaclass defines `__call__` reports `(*args, **kwargs)`.** `inspect.signature(cls)` then answers with the METACLASS's call signature, so every keyword on the class reads as a forwarded kwarg. Read `cls.__init__` instead, dropping `self`.
- **A DECORATED function reports the WRAPPED function's signature.** `inspect.signature` follows `__wrapped__`, so a decorated method leaks a leading `self` that the public wrapper does not accept — and binding the call's first positional against it turns every correct call into "missing a required argument". Drop a leading `self`/`cls`; shift the positional arguments only for a genuine unbound method, which has no `__wrapped__`.
- **An alias binds an OBJECT, not its module.** `from transformers import AutoModelForCausalLM` binds the CLASS, so `AutoModelForCausalLM.from_pretrained(...)` resolves against the class; resolving it against the module reports a valid call as missing. Resolve the attribute on the object the alias names.
- **A bare name can mean different objects in different modules.** `Trainer` is PyTorch Lightning's in one file and transformers' in another, and a resolver that keys a name to one module reports the other file's correct call as invalid. A name that resolves to more than one module is AMBIGUOUS: report it and SKIP it, never guess.
- **An ALIASED import resolves through the module ATTRIBUTE.** `from M import N as A` binds `A` to `M.N`, so the probe must test `M.N`; testing `M.A` reports a live symbol as removed.

And one classification that decides whether a finding is drift at all: **a library that cannot be IMPORTED is UNVERIFIABLE, never evidence of removal.** Distinguish `MODULE_MISSING` (the interpreter lacks the package — install it and re-run) from `SYMBOL_MISSING` (the package is installed and the symbol is gone). Reporting the first as the second drives a rewrite of correct code.

## Rewrite discipline

- Work from a BACKUP of the package across every profile that holds it, with a manifest, before the first write.
- Use EXACT, ASSERTION-GUARDED replacements: assert the old text occurs exactly the expected number of times, assert the new text is absent, then replace. A replacement that matches zero times is a silent no-op that reads as success.
- **Edit a keyword AT ITS AST POSITION, not by string replacement.** Parse the block, take the `ast.keyword` node's `lineno`/`col_offset` and its value's extent, and splice that span: the surrounding formatting, the inline comments and the other arguments survive, and a rename that would collide with a keyword already present in the SAME call is caught. A whole-line string replace cannot see the collision, and renaming `max_prompt_length` to `max_completion_length` in a call that already carries `max_completion_length` produces a DUPLICATE KEYWORD — a `SyntaxError` in the example.
- **Re-parse every edited block.** `ast.parse` rejects a duplicate keyword argument, so parsing the edited block is the cheapest proof that the rewrite is still valid Python — and it is a proof the string-level comparison cannot give.
- **Make the repair script IDEMPOTENT by RESTORING from a snapshot first.** A run that fails part-way leaves a half-edited tree, and the next run's exact-anchor assertions then fail on text that is already fixed. Snapshot the tree once, and have the script restore from the snapshot before it applies anything, so a re-run always starts from the same bytes.
- Fix the PROSE alongside the code. A section heading, a feature-comparison table, a memory-footprint table and a "when to use X vs Y" paragraph all carry the same stale claim as the code block. A package whose code is current but whose tables still name the removed API is still self-contradictory.
- If the top-level note is ITSELF wrong — as when the note's example passes an engine object to a function that now takes a client — the note is part of the defect, not the arbiter of it.
- Do not introduce a helper the package does not ship. If a reference points at a script that was never written, either write the script or rewrite the instructions to not need it.

## Verify

- Re-run the scanner: stale shapes for the targeted patterns must be ZERO.
- Resolve every library call in every fenced python block against the INSTALLED library. `scripts/validate-package-code-blocks.py` does this statically: it parses each python block, resolves the calls against the real module, and reports a constructor that does not exist, a keyword the constructor rejects, and a call whose arity does not bind. Point it at the package and name the resolution specs:

  ```
  scripts/validate-package-code-blocks.py --package mlops/inference/guidance \\
      --root-attr models:guidance.models \\
      --callable guidance.library:gen
  ```

  `--root-attr ALIAS:MODULE` resolves calls of the form `ALIAS.Name(...)` against `MODULE.Name`; `--callable MODULE:FUNC` resolves a bare function call. **The two forms take their parts in OPPOSITE order**, so a transposed `--root-attr` does not resolve to the wrong object — it imports the ALIAS as a module and dies with `No module named '<alias>'`, naming a module the code never mentions. Read the spec's own parser before writing it. Run `--self-test` first. **Only blocks explicitly tagged `python` are parsed** — a `bash` or `json` block is counted as skipped, because a YAML or JSON block can parse as a Python expression and produce nonsense findings. A forwarded keyword is an ADVISORY, not an error: the wrapper accepted it, and only the downstream constructor knows whether it is legal — resolve it by constructing the object. **A zero-resolved-calls run proves nothing** and the script says so; treat a resolution spec that matches no call site as a broken spec, not a clean package.
- Re-run the frontmatter audit, prose-pointer audit, loader readiness, collision check and propagation check. A rewrite that breaks a gate it was not aimed at is a regression.
- Confirm the copies in every profile that held the package are byte-identical to each other.
- Re-verify the top-level note and the reference bodies AGREE. Compare the API each one names; a fix that made them disagree differently is still a contradiction.
- **Compare the syntax-error count against the PRE-EDIT BACKUP, not against zero.** A package can carry parse failures that predate the rewrite; what the rewrite must not introduce is a NEW one. Scan the backup and the current file with the same comparator and compare the two SETS — a count that rises because the backup was scanned with a different path reports a phantom regression, and a count that is checked against zero instead of against the baseline reports a phantom improvement.

## Report honestly

Distinguish what was fixed from what was found. A package whose reference bodies still teach a removed API is an OPEN defect even after its note was corrected upstream, and saying "upstream fixed it" when only the note changed is the same error in a new place.

State the shape count, the class of each shape, whether the drift was inherited or local, and what remains. If the fix was deliberately not applied because it would diverge from upstream, say that and name the upstream PR instead of implying the package was fixed.

## API drift observed in the MLOps estate

Verified against the libraries' own source, not their docs. Re-verify before reuse — these move.

| Package | Stale form in the reference bodies | Current form |
|---|---|---|
| `trl-fine-tuning` | `PPOTrainer` / `PPOConfig`, `python -m trl.scripts.ppo` | removed from TRL 1.x; `RLOOTrainer`/`RLOOConfig` or `GRPOTrainer`/`GRPOConfig` |
| `trl-fine-tuning` | `DPOConfig(max_prompt_length=…)`, `GRPOConfig(max_new_tokens=…)`, `SFTConfig(max_seq_length=…)`, `SFTTrainer(tokenizer=…)` | the length control is named PER TRAINER — `max_length` on `DPOConfig` and `SFTConfig`, `max_completion_length` on `GRPOConfig` — and the trainer takes `processing_class=` rather than `tokenizer=` |
| `guidance` | `models.Anthropic(...)` | no such class exists — the module exports only `LlamaCpp`, `Mock`, `Model`, `OpenAI`, `Transformers` and the Azure factories; an Anthropic endpoint is reached through the OpenAI-compatible route with `base_url="https://api.anthropic.com/v1/"` |
| `guidance` | a REMOTE backend used to demonstrate a regex / selection / stop-constrained output | remote backends have no token access and RAISE on those constraints — the constraint examples move to a LOCAL backend, while plain chat stays remote |
| `guidance` | `models.OpenAI(..., max_tokens=..., temperature=..., top_p=...)` | those keywords are forwarded to the vendor client, which rejects them — the constructor takes CLIENT options (`base_url`, `timeout`, `max_retries`, `api_key`) and the sampling options belong on the generation call |
| `guidance` | `models.AzureOpenAI(...)` | not a class in the module — the Azure factories are `create_azure_openai_model` / `create_azure_aifoundry_model` |
| `guidance` | `gen(..., top_k=…, repetition_penalty=…)`, `gen(..., token_healing=False)` | the generation call rejects both: `top_k`/`repetition_penalty` are guidance-level sampling knobs set on the model's own sampling parameters, and token healing is gone from the library — the local backend exposes backtracking as its own option instead |
| `outlines` | `outlines.generate.json`, `outlines.models.transformers`/`llamacpp`/`vllm`/`openai` | `outlines.from_transformers`/`from_llamacpp`/`from_openai`/`from_vllm`; the model is then CALLED as `model(prompt, output_type)` |
| `outlines` | `from_vllm(llm)` with a `vllm.LLM` instance | `from_vllm` takes an OpenAI-compatible CLIENT; a local `LLM` instance goes through `from_vllm_offline` |
| `outlines` | `outlines.models.transformers("name")` | the loader takes a MODEL and a TOKENIZER, two arguments, so the example needs the model-loading imports it never had |
| `outlines` | `result["key"]`, `result.attr` | v1 returns a JSON STRING — validate with `YourModel.model_validate_json(result)` or parse it |
| `modal` | `keep_warm=1`, `concurrency_limit` | `min_containers`, `max_containers`; `container_idle_timeout` → `scaledown_window` |
| `modal` | `allow_concurrent_inputs=N` | the `@modal.concurrent(max_inputs=N)` decorator — the parameter moved off the function entirely |
| `dspy` | `dspy.Claude(model=…)`, `dspy.OpenAI(model=…)`, `dspy.OllamaLocal(…)` | dspy 3.x folded the vendor classes into one `dspy.LM("provider/model")` — the provider is a PREFIX on the model string, not a class |
| `dspy` | `dspy.teleprompt.MIPRO` | `MIPROv2` |
| `dspy` | `dspy.primitives.Retry`, `dspy.Assert`, `dspy.primitives.assertions` | removed in 3.x — `dspy.Refine(module, N, reward_fn, threshold)` retries until the reward clears a threshold, and `dspy.BestOfN` keeps the best of N; the assertion becomes the reward function |
| `dspy` | `dspy.ProgramOfThought(sig)` | `dspy.ReAct(sig, tools=[PythonInterpreter()])` — the `tools` argument is REQUIRED, not optional |
| `dspy` | `dspy.TypedPredictor(Sig)` | `dspy.Predict(Sig)` over a typed signature |
| `dspy` | `KNNFewShot(k=3)` | the constructor now REQUIRES `trainset` AND `vectorizer` |
| `transformers` 5.x | `TrainingArguments.logging_dir`, `.evaluation_strategy`, `.warmup_ratio`, `.max_seq_length` | `logging_dir` and `max_seq_length` are GONE (logs live under `output_dir`; the tokenizer sets the length); `evaluation_strategy` → `eval_strategy`; `warmup_ratio` → `warmup_steps` |
| `trl` 1.21 | `GRPOConfig(warmup_ratio=…, max_prompt_length=…)` | `warmup_steps=…`, `max_completion_length=…` — and a block that already carried `max_completion_length` needs the stale kwarg DROPPED, not renamed |
| `trl` 1.21 | `SFTConfig(max_seq_length=…)`, `SFTTrainer(max_seq_length=…, tokenizer=…)` | `max_length` on the config; `processing_class` on the trainer |
| `trl` 1.21 | `DPOTrainer(beta=…, max_length=…, max_prompt_length=…, tokenizer=…)` | the first three live on `DPOConfig`; `tokenizer` → `processing_class` |
| `accelerate` | `Accelerator(cpu_offload=True)` | removed — `device_placement` is the surviving knob |

Three traps live in that table:

- **A renamed argument is the easy case; a changed ARGUMENT TYPE is not.** `from_vllm` exists in both versions, so a rename sweep leaves it looking correct while it now rejects the object the example passes. Read the signature, not the symbol list.
- **A changed RETURN TYPE breaks the code that CONSUMES the result, not the call that produces it.** A v0→v1 migration renames the call site and leaves `result["key"]` in place, where it now indexes a string. The parse step is a separate edit per consumption site.
- **A REMOVED class is not a RENAME, so the substitute can be the wrong KIND of class.** The nearest surviving class is frequently a different KIND of backend — local rather than remote, or a different vendor — and the example then demonstrates a capability the substitute does not have. Classify the example by the FEATURE it demonstrates and choose the backend that supports it, rather than by name similarity.

The `guidance` rows are the sharpest instance: the same file carried a removed class, a capability mismatch, a forwarded-keyword error and a non-existent class name, and only the FIRST is visible to a name-level scan. The remaining three are found by resolving the calls against the installed library.

## Scope the rewrite before promising it

A package dropped by upstream has no upstream counterpart to port from, so a fix authored locally DIVERGES from upstream forever and must be recorded as such. Check that BEFORE promising to fix a package, not after:

- does upstream still carry this package? (if yes, route the fix upstream rather than diverging locally)
- was it dropped upstream? (if yes, a local fix is the only fix — author it and say it has no upstream counterpart)

Do not bundle a divergence-heavy repair into a porting or propagation pass. The two have different blast radii: a port is expected to be byte-identical to a known upstream state, and a divergence inside one makes that comparison unverifiable for the whole pass. Give it its own backup set, its own ledger entries, and its own verification run.

## Cross-profile propagation is part of the fix, not a follow-up

A package held identically by several profiles is one GROUP, not several packages. A fix applied to one copy and not the others leaves the estate internally inconsistent, and the inconsistency is invisible in any single profile's view. Apply the identical bytes to every holding profile, then verify byte-equality across them as a gate — before the fix is called done.
