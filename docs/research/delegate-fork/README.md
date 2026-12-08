# Forked subagents (`delegate_task` `tasks[i].fork`): built, measured, not merged

**Status:** closed without merging (PR #166099, December 2026). This branch (`feat/delegate-fork-kv-cache`) keeps
the implementation, its tests, the benchmark harness and the raw data, so anyone who tries this again can start from
the evidence instead of the idea.

**Harness and raw data:** https://gist.github.com/kshitijk4poor/d4b68bee4e7afc30d828876eca3b0ee7. They live there
because the repo's push gates reject loose research scripts, data dirs and archives. In that gist, `bench_*` files
belong in `bench/` and `traces_*` in `traces/`; its `00_README.md` restores the layout. Data files named below
(`analysis.txt`, `results*.jsonl`, ...) are in the gist too.

**Bottom line:**
- When the model delegates, a forked child is **28% cheaper on deepseek-v4.1-flash**, **no different on
  qwen4-35b-a3b** and **32% more expensive on glm-5.3-flash**.
- Across all three models there is no cost difference (×1.03 [0.89–1.18]).
- There is no accuracy difference we could detect (81/81 vs 79/81).
- Hermes delegates in only 0.46% of real benchmark trials, so even a free fork would move leaderboard cost by well
  under 1%.

## 1. The idea

Every `delegate_task` child starts with an empty conversation, so the parent re-explains the task and the child
re-reads the code. A *forked* child would instead start from the parent's conversation at the moment it delegated.

If the child is on the parent's route (same model, provider, base URL, API mode and reasoning config), it could also
send the parent's exact system prompt and `tools[]`. Its first request would then be the parent's own last request
plus a short tail, and the provider's prompt cache would serve the prefix. DeepSeek Harness's `subagent_fork` was the
model for this.

The hoped-for gains:
- **Cost:** no briefing for the parent to write, a cheap cache read in place of the child's re-reading.
- **Accuracy:** the child sees everything the parent saw, so nothing is lost in the briefing.

## 2. What was built (all on this branch)

### Source

Credit:
- The start is Yuan Li's #130844 (`context_mode` forks) and Teknium's follow-up in #138222.
- On top of those, kshitijk4poor reshaped the feature into a per-task boolean and pinned the exact prefix.

`agent/subagents/fork.py`:
- **Snapshot:** taken on the dispatching thread, at the moment of the delegate_task call. It is a structural copy of
  the parent's `_session_messages`, with the parent's durable-row bookkeeping dropped. The parent's list, its dicts
  and its SQLite rows are never touched.
- **In-flight tool round:** every `tool_call_id` of the assistant turn that called delegate_task is closed inside the
  copy:
  - the delegate_task call gets a "handed off" result;
  - sibling calls still running get "not available";
  - calls already answered keep their real results.

  Unanswered calls make providers return 400. Worse, sequence repair pruned them and merged the parent's request into
  the child's goal, so the child redid the parent's whole job.
- **Fork directive:** one user turn appended at the end. It holds the fork notice ("do only this task, don't redo the
  prefix") and the goal.
- **Prefix pin, on the parent's route only:**
  - The child gets the parent's exact system prompt (both tiers, so the Anthropic system breakpoint lands where the
    parent's did) and its exact `tools[]`.
  - It reuses `background_review._inherit_parent_tool_surface`, the same helper the `/btw` review fork uses, with a
    frozen tool-snapshot generation.
  - It inherits the parent's cache scope: OpenAI `prompt_cache_key` and Portal affinity.
- **Refused tools stay listed:** tools a child may not use (`clarify`, `memory`, `cronjob_manage`, `send_message`,
  and `delegate_task` past `max_spawn_depth`) stay in `tools[]` and are refused when called (`agent/tool_executor.py`,
  `forked_subagent_tool_refused`). Removing them would change the cached prefix.
- **Compaction:** it keeps the fork directive as the task. With `pin_task_turn` on, the parent's opening message
  would be pinned as the child's brief.
- **`action="continue"`:** the forked rows are written to the child's own transcript. A continue re-pins the prefix
  while it is still on the parent's route. Every fork, shared or not, keeps a marker, so the task turn stays unpinned
  across continues.
- **Prompt-cache gate:** `prefix_gate.py` neither holds nor follows a shared-prefix fork, because its prefix is
  already warm.
- **Size cap:** a parent prompt over min(128K tokens, half the child's compaction trigger) gives a blank child, with
  `fork_fallback: "prefix_too_large"`. See section 3 for why.
- **No live delegate_task round:** the child runs blank (`no_parent_turn`).
- **`delegation.allow_fork: false`:** the field is removed from the schema and the child runs blank (`disabled`).
- **Telemetry:** result entries carry `forked`, `fork_prefix` / `fork_fallback`, and `fork_first_call_tokens` (input
  and cache read/write of the child's first call).

`tools/delegate_task_tool.py`:
- The `fork` property on each task, plus one clause in the rules line ("Children know nothing of this conversation
  unless their task sets fork=true").
- The description was trimmed from about 85 tokens to about 45. The tool prompt grew by 107 tokens per session before
  the trim; we estimate about 65 after it, but the prompt-surface snapshot was not regenerated.
- `_model_tasks`: a legacy single-`goal` call that sets `fork` is turned into a one-entry task list. The benchmark
  found glm-5.3-flash using that shape, and the flag was being dropped silently.

### Tests

`tests/agent/subagents/test_delegate_fork.py` has 18 tests. They run on the fake LLM provider with a real `AIAgent`.

**Prefix and in-flight round:**
- Byte-level prefix equality, on both the Messages wire and the Responses wire:
  - system prompt;
  - `tools[]` (exact JSON, same order);
  - `prompt_cache_key`;
  - `messages[:len(parent_prefix)]`.
- Every `tool_call_id` is closed before the child's turn, including a sibling that is still running.

**Tools and isolation:**
- Refused tools stay listed and return a clear refusal when called.
- The child appending turns and compacting leaves the parent's live messages and session-DB rows unchanged.

**Fallbacks, continue and the gate:**
- `allow_fork: false` gives a blank child.
- No parent round gives a blank child.
- A different route forks the conversation but not the prefix.
- A continued fork re-sends the prefix.
- A continued fork off the parent's route keeps its task turn unpinned.
- The prompt-cache gate neither holds nor follows a fork.

**Recent additions:**
- The 128K / half-trigger cap.
- The single-`goal` + `fork` shape.

**Mutation checks:** each guarded behaviour was broken on purpose and the tests went red. The behaviours were:
- the sibling and delegate_task closure;
- the prompt pin;
- the tools pin;
- the refusal;
- cache-scope inheritance;
- gate hold;
- the continue markers.

## 3. Why it doesn't pay: the cost model

A forked child costs `N_child_calls × (P_parent × cached_rate + own_tokens × input_rate) + output`, where `P_parent`
is the parent's prompt size at the fork. A blank child costs `N'_calls × (≈10K + what it re-reads) × input_rate` (at
the full rate on its first call, cached after that), plus the parent's briefing output.

What follows from that:
- **Cache reads are not free.** At a 10× cache discount, a fork at 500K re-reads about 50K input-equivalent tokens on
  every call. A blank child starting at 10K costs 10K. The fork loses about 5× per call, and keeps losing on every
  turn.
- **Break-even depends on the discount and on how much the blank child must re-read.** That gap is what decides the
  three models below. Portal's cached rates, measured with `bench/cacheprobe.py`:
  - deepseek-v4.1-flash: about 22× cheaper than full input;
  - qwen4-35b-a3b: about 5×;
  - glm-5.3-flash: about 4.5×;
  - kimi-k3: about 2.7×;
  - **glm-5.3 (non-flash): about 1×.** On that route a fork cannot save money at all.
- **Compaction.** A fork starts at the parent's size. With default settings it compacts where the parent does, so a
  parent near its trigger produces a child that compacts within a turn or two. That costs one summarisation call over
  the whole prefix and then loses the cache. Hence the cap: min(128K, trigger/2).

## 4. The A/B benchmark (`bench/`, in the gist)

**Setup:**
- **Models:** 3, through Nous Portal: deepseek/deepseek-v4.1-flash, z-ai/glm-5.3-flash, qwen/qwen4-35b-a3b. All three
  are on the harness-hub leaderboard and all three report cache reads.
- **Runs:** 162 valid: 3 models × 9 tasks × {fork, blank} × 3 attempts.
- **Isolation:** each run gets its own `HERMES_HOME` and runs the branch's code with a `custom` provider pointed at a
  local metering proxy (`bench/meter.py`).
- **Cost:** the proxy records the dollar cost Portal reports for every request, split into parent, forked child and
  blank child.

**Tasks** (`bench/tasks.py`, ground truth in `bench/truth.py`):
- **6 code-question fan-out tasks** on real library source (h11, markdown-it-py, click).
  - The parent reads 3 files or a directory, which leaves it at about 20–65K tokens of context.
  - It must delegate two questions in one call; the two subagents run in parallel.
  - Answers are graded exactly against an AST query of the source. A format rule stated at the start of the session
    applies.
- **3 coding tasks.** The parent reads the code, hands the implementation to one subagent, then checks it. Grading
  runs a hidden check script and verifies four session rules stated at the start: a docstring prefix, type hints,
  edits only to the target file, and the new name in `__all__`. A blank child only follows those rules if the
  parent's briefing carries them.
- **Only difference between the arms:** one sentence, "Set fork: true on every task" vs "Set fork: false on every task
  (each subagent starts blank, so brief it fully in context)".
- **Pairing:** each fork run is compared with the blank run of the same model, task and attempt. Intervals are 95%
  bootstrap confidence intervals.

**Results** (`analysis.txt`):

| model | fork cost vs blank | accuracy (fork / blank) |
|---|---|---|
| deepseek-v4.1-flash | **0.72×** [0.61–0.83] | 27/27 vs 26/27 |
| qwen4-35b-a3b | 1.04× [0.78–1.38] | 27/27 vs 27/27 |
| glm-5.3-flash | **1.32×** [1.09–1.57] (coding tasks 1.64× [1.22–2.11]) | 27/27 vs 26/27 |
| all | 1.03× [0.89–1.18] | 81/81 vs 79/81 (+1.9 pt [0, +4.9]) |

**Other measures:**
- Forks wrote 33% fewer output tokens (5.4K vs 8.1K per run), because the parent wrote no briefing.
- Forked children made fewer calls (7.2 vs 10.6), because they did not re-read files.
- Wall time was the same (+2 s [−45, +52]).
- The two blank failures were both on one markdown-it question: one listed made-up function names, one broke the
  "never list inner functions" format rule.

**Protocol notes** (so the numbers can be audited):
- **Grouping by the instruction given (intention-to-treat):** in 4 deepseek runs the model did not set `fork` even
  though told to. Those children ran blank and are still counted in the fork group.
- **Superseded runs:** 12 fork runs started before the single-`goal` fix (`_model_tasks`). They were set aside, all of
  them whatever their outcome, and rerun. See `results_prefix_fork_superseded.jsonl`.
- **Infra exclusions:** 9 runs failed on gateway start or proxy connection before any delegation. They were excluded
  and rerun; see `results_infra_excluded.jsonl`. The first matrix also died mid-run when its supervising session
  was interrupted.
- **Caveats:** the tasks force a delegation, so they measure "given a delegation, fork or blank". They do not measure
  whether having fork available changes how often a model delegates. The task set is small: 9 tasks across 3
  libraries.

**Live check (`bench/glm_run.sh`):** on z-ai/glm-5.3 through Portal, a forked child's first call was 96% cache reads
(11,072 of 11,525 tokens). A blank child's was 8–9%. The cache hit is real; on that route it simply isn't cheaper.

## 5. Real workloads: the leaderboard traces (`traces/`, in the gist)

Data: harness-hub leaderboard v0.1.16, bucket `harness-hub/harness-leaderboard`, `results/trials.csv.gz`. The
harnesses compared all ran the same 6 open models on Terminal-Bench 2.1 and DeepSWE v1.1.
- **Hermes per trial** (`leaderboard_harness_summary.txt`): $0.345, 11.05M input tokens, **95.0% of it already
  cached**, 81K output tokens (the most of any harness), 91 calls. Cost goes to the parent loop, not to cold
  prefills.
- **Delegation usage** (`trace_delegation_usage.txt`):
  - In a stratified sample of 869 Hermes trajectories, `delegate_task` appeared in **4 trials (0.46%)**: 6 calls out
    of about 92K tool calls, mostly to look at images.
  - DeepSeek Harness, the design this copied, used its `subagent` tool in 3 of 178 sampled trials.
- **Ceiling:** even if forking made every delegation free, Hermes's leaderboard cost would fall by well under 1%, and
  pass rate cannot move.

## 6. If you try this again

Revisit only if at least one of these holds, and measure with `bench/` first:
- **The route has a large cache discount**, roughly 10× or more (deepseek-class), and the workload delegates often.
  If shipped, fork should be off by default and turned on per route by that discount. That is backed by one model
  here.
- **A different workload:** many parallel children doing exploration or verification off a parent under about 100K
  tokens, where blank children would re-read a lot. Our code-question tasks are this shape; even so, only deepseek
  came out ahead.
- **Different pricing:** a provider prices cached input at about 0 (some self-hosted SGLang/vLLM setups), so only the
  child's own tokens count.

Don't re-derive these, they were measured:
- Byte-exact prefix pinning works: 96% cache read on the first call.
- Keeping refused tools listed (instead of removing them) is required for the cache hit.
- Closing the in-flight tool round is required for correctness, not just style.
- The compaction risk is real above about half the child's compaction trigger.

### Reproducing

**1. Leaderboard traces (`traces/`, in the gist):**
```bash
export HLB_DIR=./hlb && mkdir -p $HLB_DIR
hf buckets cp hf://buckets/harness-hub/harness-leaderboard/results/trials.csv.gz $HLB_DIR/
python traces/summ.py                       # per-harness cost / cache / pass table
python traces/fetch.py 15                   # sample trajectories (HARNESSES=..., SEED=..., INDEX_SUFFIX=...)
python traces/deleg.py $HLB_DIR/trials_index.csv   # delegation usage
```

**2. Fork vs blank benchmark (`bench/`, in the gist).** It needs NOUS_API_KEY in `~/.hermes/.env` and a Hermes test-env python
with h11, markdown-it-py and click installed. `HERMES_TREE` is this branch's checkout.
```bash
cd bench
python meter.py 8765 meter.jsonl &          # metering proxy to Nous Portal
python matrix.py 5 1,2,3                    # 162 runs, 5 in parallel; skips runs already in results.jsonl
python analyze.py                           # tables + paired fork-vs-blank CIs
```

**3. Unit tests:**
```bash
scripts/run_tests.sh tests/agent/subagents/test_delegate_fork.py
```
