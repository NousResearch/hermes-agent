// Fluency in a mixed, busy workspace, against a quiet baseline measured the same way on the same
// host in the same run.
//
// Two real chats (A, B) on the default agent plus a second agent (profile). Chat A holds a
// tool-heavy turn: four terminal tool calls, then a long streamed code block. Each mode runs one
// action sequence:
//   type a draft into A → switch to chat B → back to A → switch to the other agent (profile)
//   → back to A by its sidebar row → reopen the pending review (⌘G's path, until the
//   uncommitted file in --review-cwd is listed).
// `busy` runs it while A's code block is still streaming (proved per action against the model's
// own completion time for that turn, matched by turn id in --provider-log) and two mounted
// right-pane agent terminals receive output every 50 ms (proved by reading each terminal's own
// buffer). `quiet` runs the same sequence on an identical, finished chat with silent terminals.
// Recorded per mode: keystroke → paint latency, per-action time, frame-interval distribution, and
// what survived: the exact draft text, the active chat, and A's scroll pin when the user came back.
//
// Spend-free against a desktop-rig leg, whose fake model replays `[replay:tool-heavy]`, with a
// second profile in the leg home (`<leg home>/.hermes/profiles/<name>/config.yaml`):
//
//   node scripts/perf/run.mjs busy-workspace --port <leg cdp> --dev-port <leg vite> \
//     --provider-log <rig run>/requests.jsonl --review-cwd <git repo with an uncommitted change> \
//     --profile <second agent> [--pending-file pending-change.ts]
//
// Fails when the draft, the active chat or the scroll pin did not survive, when there is no
// transcript viewport to check the pin on, or when `busy` did not actually carry its load (the
// stream ended before the actions, or a terminal never received output). Timing tails are
// report-only: a busy tail far above the quiet tail is a finding to reproduce before any fix.
// Nothing from the transcript leaves the page; checks are classified in-page.

import { requireDriver, SELECTORS, sleep } from '../lib/cdp.mjs'
import { assertComposerHolds, waitForComposerReady } from '../lib/composer-ready.mjs'
import { waitIdle } from '../lib/idle.mjs'
import { handBack, ownerWire, settleOwnedTurn } from '../lib/owned-turn.mjs'
import { frameHistogram, percentile } from '../lib/stats.mjs'
import { completionAt, newRunId } from '../lib/turn-log.mjs'

import { newChat } from './first-progress.mjs'

const DRAFT = 'keep this exact draft while the code streams: 42 apples, 7 pears.'
const TOOL_HEAVY_PROMPT = 'busy workspace stream [replay:tool-heavy]'
const STREAM_END = 'LONG-CODE-END'
const TOOL_COMMAND = 'echo tool-heavy step'

const round1 = n => (n === null || n === undefined ? null : Math.round(n * 10) / 10)

async function focusComposerEnd(cdp) {
  return cdp.eval(`(() => {
    const el = document.querySelector(${JSON.stringify(SELECTORS.composer)})
    if (!el) return false
    el.focus()
    const range = document.createRange()
    range.selectNodeContents(el)
    range.collapse(false)
    const sel = window.getSelection()
    sel.removeAllRanges()
    sel.addRange(range)
    return true
  })()`)
}

// Typed only once the composer can take it (a fresh home's Discovery splash is closed first), and
// submitted only once the composer holds it; called after newChat() since the Welcome page has none.
export async function send(cdp, text, { readyTimeoutMs = 30000 } = {}) {
  await waitForComposerReady(cdp, { timeoutMs: readyTimeoutMs })
  await focusComposerEnd(cdp)
  await cdp.send('Input.insertText', { text })
  await assertComposerHolds(cdp, text)
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 })
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 })
}

async function waitFor(cdp, expr, timeoutMs, label) {
  const deadline = Date.now() + timeoutMs

  while (Date.now() < deadline) {
    if (await cdp.eval(expr)) {
      return
    }

    await sleep(100)
  }

  throw new Error(`timed out after ${timeoutMs}ms waiting for ${label}`)
}

const threadHas = text => `(document.querySelector(${JSON.stringify(SELECTORS.threadContent)})?.innerText || '').includes(${JSON.stringify(text)})`
// An answer check reads assistant messages only: the user's own echo (title + random token) must never
// stand in for the model's reply.
const assistantSays = text => `[...document.querySelectorAll(${JSON.stringify(`${SELECTORS.threadContent} ${SELECTORS.assistantMessage}`)})].some(e => e.innerText.includes(${JSON.stringify(text)}))`

// The model's own completion time for this run's tool-heavy turn (epoch ms), matched by turn id;
// the latest line when a retried stream logged the turn again.
export const streamDoneAt = (providerLog, turn) => completionAt(providerLog, turn, 'long-code')

/** A mode's turn token (lib/turn-log.mjs): distinct across legs started in the same millisecond. */
export const busyToken = mode => newRunId(mode)

// Open chat B, then chat A with the tool-heavy turn; return their routes and titles.
async function seedChats(cdp, token, { readyTimeoutMs }) {
  // Rows and threads are found by these per-run needles, never by list position.
  const titleB = `busy B ${token}`
  const titleA = `turn:${token}`
  await newChat(cdp)
  await send(cdp, titleB, { readyTimeoutMs })
  await waitFor(cdp, assistantSays('done'), 30000, 'chat B answered')
  const hashB = await cdp.eval('location.hash')

  await newChat(cdp)
  // chat A is this run's long turn: bind its run from the app's own wire (lib/owned-turn.mjs)
  await cdp.eval(ownerWire(`[${titleA}]`))
  const sentAt = Date.now()
  await send(cdp, `[${titleA}] ${TOOL_HEAVY_PROMPT}`, { readyTimeoutMs })
  await waitFor(cdp, `location.hash !== ${JSON.stringify(hashB)} && location.hash.length > 3`, 30000, 'chat A routed')
  const hashA = await cdp.eval('location.hash')

  return { hashA, hashB, titleA, titleB, sentAt }
}

const INSTALL_RECORDERS = `(() => {
  const rec = window.__BUSY__ = { frames: [], keys: [], pending: null, last: null, running: true }
  const tick = now => {
    if (rec.last !== null) rec.frames.push(now - rec.last)
    rec.last = now
    if (rec.running) requestAnimationFrame(tick)
  }
  requestAnimationFrame(tick)
  rec.keyObserver = new MutationObserver(() => {
    if (rec.pending === null) return
    const start = rec.pending
    rec.pending = null
    requestAnimationFrame(() => rec.keys.push(performance.now() - start))
  })
  rec.watch = () => {
    const el = document.querySelector(${JSON.stringify(SELECTORS.composer)})
    rec.keyObserver.disconnect()
    if (el) rec.keyObserver.observe(el, { childList: true, subtree: true, characterData: true })
  }
  rec.watch()
  return true
})()`

// Background results: the right pane opens (so its terminals mount) and, when busy, every agent
// terminal receives a line every 50 ms.
const startBackground = (busy, reviewCwd) => `(() => {
  const pane = window.__PERF_DRIVE__.rightPaneSetup({ cwd: ${JSON.stringify(reviewCwd)}, open: true, terminals: 3 })
  window.__BUSY__.pane = pane
  if (!${busy}) return pane.procIds.length
  let n = 0
  window.__BUSY__.bg = setInterval(() => {
    n += 1
    window.__BUSY__.bgWrites = n
    for (const procId of pane.procIds) {
      window.__PERF_DRIVE__.rightPaneWrite(procId, 'background result ' + n + ' ' + 'x'.repeat(60) + '\\r\\n')
    }
  }, 50)
  // sample every 2 s too, far inside the ~17 s a 40-column pane takes to evict a write
  window.__BUSY__.sampler = setInterval(() => { ${SAMPLE_TERMINALS}.catch(() => {}) }, 2000)
  return pane.procIds.length
})()`

// Each agent terminal's own xterm buffer (a mounted writer): the background lines it holds now
// (lines) and every distinct write it has shown at any sample so far (seen). Scrollback is
// bounded (1,000 rows) and a narrow pane wraps each line, so old writes are evicted on a slow host;
// delivery is judged on seen, never on what is still held.
// Sequence numbers of the whole background writes in a terminal's text: wrapped rows are joined, so
// a write evicted mid-line never matches and a whole one always does. Self-contained: serialized
// into the page.
export function writesShown(text) {
  return [...String(text).replace(/\n/g, '').matchAll(/background result (\d+) ?x{60}/g)].map(m => Number(m[1]))
}

export const SAMPLE_TERMINALS = `(async () => {
  const pane = window.__BUSY__?.pane
  if (!pane) return null
  const seen = window.__BUSY__.seen = window.__BUSY__.seen || {}
  const ids = pane.terminalIds.slice(1)
  const texts = window.__PERF_DRIVE__.readTerminals(ids, { start: 0, count: 100000 }, pane.terminalIds.at(-1))
  const lines = ids.map((id, i) => {
    if (texts[i] === null) return -1
    const set = seen[id] = seen[id] || new Set()
    const found = (${writesShown.toString()})(texts[i])
    for (const n of found) set.add(n)
    return found.length
  })
  return { written: window.__BUSY__.bgWrites ?? 0, lines, seen: pane.terminalIds.slice(1).map(id => seen[id]?.size ?? -1) }
})()`
const TERMINAL_LINES = SAMPLE_TERMINALS

// Stops the background writer and the recorders; the pane stays up so its buffers can drain.
const STOP_RECORDERS = `(() => {
  const rec = window.__BUSY__
  if (!rec) return { frames: [], keys: [] }
  rec.running = false
  clearInterval(rec.bg)
  clearInterval(rec.sampler)
  rec.keyObserver.disconnect()
  return { frames: rec.frames, keys: rec.keys }
})()`

const RESET_PANE = `(() => { try { window.__PERF_DRIVE__.rightPaneReset() } catch {} return true })()`


const PINNED = `(() => {
  const v = document.querySelector(${JSON.stringify(SELECTORS.threadViewport)})
  return v ? v.scrollHeight - v.scrollTop - v.clientHeight < 48 : null
})()`

// Click the sidebar row whose title holds `title` and wait until that chat is shown.
async function switchTo(cdp, title, hash) {
  const started = Date.now()
  const clicked = await cdp.eval(`(() => {
    const row = [...document.querySelectorAll(${JSON.stringify(SELECTORS.rowButton)})].find(e => e.innerText.includes(${JSON.stringify(title)}))
    if (!row) return false
    row.scrollIntoView({ block: 'center' })
    row.click()
    return true
  })()`)

  if (!clicked) {
    throw new Error(`no sidebar row titled ${title}`)
  }

  await waitFor(cdp, `location.hash === ${JSON.stringify(hash)} && ${threadHas(title)}`, 15000, `switch to ${title}`)

  return { started, ended: Date.now() }
}

// Switch to another agent (profile) the way the sidebar does: its agent card's heading button.
async function switchProfile(cdp, profile) {
  const started = Date.now()
  const clicked = await cdp.eval(`(() => {
    const group = [...document.querySelectorAll('[data-slot="agent-group"]')]
      .find(g => g.dataset.agentProfile === ${JSON.stringify(profile)})
    const button = group?.querySelector('button')
    if (!button) return false
    button.scrollIntoView({ block: 'center' })
    button.click()
    return true
  })()`)

  if (!clicked) {
    throw new Error(`no agent card for profile ${profile} (add <leg home>/.hermes/profiles/${profile}/config.yaml)`)
  }

  await waitFor(
    cdp,
    `window.__PERF_DRIVE__.focusedAgentProfile() === ${JSON.stringify(profile)} && !!document.querySelector(${JSON.stringify(SELECTORS.composer)})`,
    15000,
    `switch to agent ${profile}`
  )

  return { started, ended: Date.now() }
}

// Reopen the pending review the way ⌘G does (openReviewFor(null)) for the chat's repo, and time
// it until the pending file is listed again. The page polls per frame, so the time is paint-true.
export async function reopenReview(cdp, reviewCwd, pendingFile) {
  const started = Date.now()
  const result = await cdp.eval(`(async () => {
    const drive = window.__PERF_DRIVE__
    drive.setCwd(${JSON.stringify(reviewCwd)})
    drive.reviewClose()
    await new Promise(resolve => setTimeout(resolve, 300))
    const listed = () => (document.querySelector('[data-slot="review-pane"]')?.innerText || '').includes(${JSON.stringify(pendingFile)})
    const started = performance.now()
    drive.reviewOpenFor(null)
    while (performance.now() - started < 10000) {
      await new Promise(resolve => requestAnimationFrame(resolve))
      if (drive.reviewOpen() && listed()) return performance.now() - started
    }
    return null
  })()`)

  if (result === null) {
    throw new Error(`the reopened Review never listed ${pendingFile} (is --review-cwd a repo with that change?)`)
  }

  return { started, ended: Date.now(), ms: Math.round(result) }
}

// What the user left in chat A: the exact draft, chat A still active, and the transcript pin.
async function survivors(cdp, hashA) {
  return {
    draft: await cdp.eval(`(document.querySelector(${JSON.stringify(SELECTORS.composer)})?.innerText || '').replace(/\\n$/, '')`),
    activeIsA: (await cdp.eval('location.hash')) === hashA,
    pinned: await cdp.eval(PINNED)
  }
}

const COUNT_TOOL_ROWS = `(() => (document.querySelector(${JSON.stringify(SELECTORS.threadContent)})?.innerText || '').split(${JSON.stringify(TOOL_COMMAND)}).length - 1)()`

async function measure(cdp, mode, ctx) {
  const { cps, reviewCwd, pendingFile, profile, seeded, readyTimeoutMs } = ctx
  const busy = mode === 'busy'
  const { hashA, hashB, titleA, titleB } = seeded
  const spans = {}

  await cdp.eval(INSTALL_RECORDERS)
  const terminals = await cdp.eval(startBackground(busy, reviewCwd))
  await sleep(300)
  const pinnedBefore = await cdp.eval(PINNED)

  // Gate before the draft only: what lands of it under load is the measurement (draft_exact).
  await waitForComposerReady(cdp, { timeoutMs: readyTimeoutMs })
  await focusComposerEnd(cdp)
  const intervalMs = Math.max(1, Math.round(1000 / cps))
  const typeStart = Date.now()

  for (let i = 0; i < DRAFT.length; i++) {
    await cdp.eval('window.__BUSY__.pending = performance.now()')
    await cdp.send('Input.dispatchKeyEvent', { type: 'char', text: DRAFT[i], unmodifiedText: DRAFT[i] })
    const wait = typeStart + (i + 1) * intervalMs - Date.now()

    if (wait > 0) {
      await sleep(wait)
    }
  }

  spans.typing = { started: typeStart, ended: Date.now() }
  const terminalLinesWhileTyping = await cdp.eval(TERMINAL_LINES)
  await sleep(300)
  const probe = {}
  spans.switch_away = await switchTo(cdp, titleB, hashB)
  probe.switch_away = await cdp.eval(TERMINAL_LINES)
  spans.switch_back = await switchTo(cdp, titleA, hashA)
  probe.switch_back = await cdp.eval(TERMINAL_LINES)
  spans.profile_away = await switchProfile(cdp, profile)
  probe.profile_away = await cdp.eval(TERMINAL_LINES)
  spans.profile_back = await switchTo(cdp, titleA, hashA)
  probe.profile_back = await cdp.eval(TERMINAL_LINES)

  await sleep(600)
  const beforeReview = await survivors(cdp, hashA)
  spans.review_reopen = await reopenReview(cdp, reviewCwd, pendingFile)
  await sleep(300)
  const afterReview = await survivors(cdp, hashA)
  const terminalLinesAtEnd = await cdp.eval(TERMINAL_LINES)

  return {
    spans,
    beforeReview,
    afterReview,
    pinnedBefore,
    terminals,
    terminalLinesWhileTyping,
    terminalLinesAtEnd,
    probe,
    toolRows: await cdp.eval(COUNT_TOOL_ROWS)
  }
}

// A mode hands back an idle app on every exit path (lib/owned-turn.mjs): chat A's turn settles a few
// seconds after its last frame, and a failure anywhere (a mid-run action, the post-measurement
// provider-log read) would otherwise return with it live. If it outlives the wait, chat A's run (this
// run's own, bound by its admission and generation) is stopped while it is still provably that run; the
// original error escapes only once the app is idle, otherwise an explicit cleanup failure does.
async function runMode(cdp, mode, opts) {
  const run = { token: busyToken(mode) }

  try {
    return await measureMode(cdp, mode, opts, run)
  } catch (error) {
    throw handBack(error, await settleOwnedTurn(cdp, `[turn:${run.token}]`))
  }
}

async function measureMode(cdp, mode, opts, run) {
  const busy = mode === 'busy'
  const token = run.token
  const seeded = await seedChats(cdp, token, opts)

  if (busy) {
    await waitFor(cdp, threadHas('def step_3'), 60000, 'code block streaming after the tool calls')
  } else {
    await waitFor(cdp, threadHas(STREAM_END), 90000, 'chat A finished')
  }

  let measured

  try {
    measured = await measure(cdp, mode, { ...opts, seeded })
  } finally {
    const { frames, keys } = await cdp.eval(STOP_RECORDERS)
    // Background output still in flight when the writer stopped: what each terminal shows after
    // a quiet 1.5 s says whether lines were late (lag) or never arrived (loss).
    await sleep(1500)
    const drained = await cdp.eval(TERMINAL_LINES)
    await cdp.eval(RESET_PANE)
    measured = measured && { ...measured, frames, keys, drained }
  }

  await waitFor(cdp, threadHas(STREAM_END), 90000, 'chat A stream finished')
  // The provider logs the turn just after its last frame, which can trail the painted end.
  let doneAt = streamDoneAt(opts.providerLog, token)

  for (let i = 0; doneAt === null && i < 50; i++) {
    await sleep(100)
    doneAt = streamDoneAt(opts.providerLog, token)
  }
  if (!(await waitIdle(cdp, 30000))) {
    throw new Error(`${mode}: a chat was still mid-turn 30 s after chat A's stream ended`)
  }

  // An action overlapped the stream when the model was still writing A's code block when it ended.
  const overlap = Object.fromEntries(
    Object.entries(measured.spans).map(([name, span]) => [name, doneAt === null ? null : span.ended < doneAt])
  )

  const { frames, keys, spans } = measured

  return {
    keystroke_p50_ms: round1(percentile(keys, 0.5)),
    keystroke_p95_ms: round1(percentile(keys, 0.95)),
    keystroke_max_ms: round1(Math.max(...keys)),
    keys_painted: keys.length,
    frame_p50_ms: round1(percentile(frames, 0.5)),
    frame_p95_ms: round1(percentile(frames, 0.95)),
    frame_p99_ms: round1(percentile(frames, 0.99)),
    frames_over_50ms: frames.filter(f => f > 50).length,
    frame_histogram: frameHistogram(frames),
    switch_away_ms: spans.switch_away.ended - spans.switch_away.started,
    switch_back_ms: spans.switch_back.ended - spans.switch_back.started,
    profile_away_ms: spans.profile_away.ended - spans.profile_away.started,
    profile_back_ms: spans.profile_back.ended - spans.profile_back.started,
    review_reopen_ms: spans.review_reopen.ms,
    // Checked when the user came back to A (before Review) and again after Review reopened.
    draft_exact: [measured.beforeReview, measured.afterReview].map(r => r.draft === DRAFT),
    dropped_edits: Math.max(0, ...[measured.beforeReview, measured.afterReview].map(r => DRAFT.length - r.draft.length)),
    active_chat_is_a: [measured.beforeReview.activeIsA, measured.afterReview.activeIsA],
    pinned_before: measured.pinnedBefore,
    pinned_after: [measured.beforeReview.pinned, measured.afterReview.pinned],
    tool_rows_in_a: measured.toolRows,
    agent_terminals: measured.terminals,
    terminal_lines_while_typing: measured.terminalLinesWhileTyping,
    terminal_lines_at_end: measured.terminalLinesAtEnd,
    terminal_lines_per_action: measured.probe,
    terminal_lines_drained: measured.drained,
    stream_done_ms_after_typing_start: doneAt === null ? null : Math.round(doneAt - spans.typing.started),
    stream_overlapped: overlap
  }
}

export function brokenState(mode, m) {
  const out = []

  const when = ['back in A', 'after Review']

  m.draft_exact.forEach((ok, i) => ok || out.push(`${mode}: draft changed ${when[i]} (${m.dropped_edits} chars lost)`))
  m.active_chat_is_a.forEach((ok, i) => ok || out.push(`${mode}: wrong chat ${when[i]}`))

  if (m.pinned_before === null || m.pinned_after.includes(null)) out.push(`${mode}: no transcript viewport to check the scroll pin on`)
  else m.pinned_after.forEach((pin, i) => pin === m.pinned_before || out.push(`${mode}: transcript scroll pin lost ${when[i]}`))

  return out
}

export function missingLoad(m) {
  const out = []
  const live = read => read.lines.length >= 2 && read.lines.every(n => n > 0)

  if (m.agent_terminals < 2) out.push(`busy: only ${m.agent_terminals} agent terminal(s) set up`)
  if (!live(m.terminal_lines_while_typing) || !live(m.terminal_lines_at_end)) {
    out.push(`busy: an agent terminal never received output (${JSON.stringify(m.terminal_lines_at_end.lines)})`)
  }
  // Every write shown at some sample, not every write still held: scrollback evicts old rows.
  const { seen, written } = m.terminal_lines_drained
  if (!Array.isArray(seen) || seen.length < 2 || seen.some(n => n !== written)) {
    out.push(`busy: background output lost (${JSON.stringify(m.terminal_lines_drained)})`)
  }
  if (Object.values(m.stream_overlapped).some(v => v === null)) out.push('busy: no stream completion for this turn in --provider-log')
  else if (Object.values(m.stream_overlapped).some(v => !v)) {
    out.push(`busy: the code block finished before every action ended (${JSON.stringify(m.stream_overlapped)})`)
  }
  if (m.tool_rows_in_a < 1) out.push('busy: chat A shows no tool rows')

  return out
}

// The __PERF_DRIVE__ methods busy-workspace and the helpers it reaches (composer-ready, idle/cleanup, the
// right pane, terminal sampling, the profile switch, the review reopen) call.
export const BUSY_WORKSPACE_DRIVE = ['connected', 'sessionsLoading', 'workingSessions', 'rightPaneSetup', 'rightPaneWrite',
  'rightPaneReset', 'readTerminals', 'focusedAgentProfile', 'setCwd', 'reviewClose', 'reviewOpenFor', 'reviewOpen']

export default {
  name: 'busy-workspace',
  tier: 'backend',
  description: 'Type, switch chats and agents, reopen Review: busy (tool-heavy stream + terminal output) vs quiet.',
  async run(cdp, opts = {}) {
    const cps = Number(opts.cps ?? 15)
    const reviewCwd = opts['review-cwd']
    const pendingFile = String(opts['pending-file'] ?? 'pending-change.ts')
    const profile = opts.profile
    const providerLog = opts['provider-log']

    if (!reviewCwd || !profile || !providerLog) {
      throw new Error('busy-workspace needs --review-cwd <repo with an uncommitted --pending-file>, --profile <second agent> and --provider-log <rig requests.jsonl>')
    }

    // Everything the page side reads or drives goes through the bundled perf surface (dev and --prod alike);
    // a renderer without it (a normal production build, an older bundle) is refused before any prompt.
    await requireDriver(cdp, BUSY_WORKSPACE_DRIVE)
    await cdp.send('Runtime.enable')

    const readyTimeoutMs = Number(opts['ready-timeout-ms'] ?? 30000)
    const ctx = { cps, reviewCwd, pendingFile, profile, providerLog, readyTimeoutMs }
    const quiet = await runMode(cdp, 'quiet', ctx)
    const busy = await runMode(cdp, 'busy', ctx)
    const metrics = {}

    for (const key of ['keystroke_p95_ms', 'keystroke_max_ms', 'frame_p95_ms', 'frame_p99_ms', 'frames_over_50ms',
      'switch_away_ms', 'switch_back_ms', 'profile_away_ms', 'profile_back_ms', 'review_reopen_ms', 'dropped_edits']) {
      metrics[`quiet_${key}`] = quiet[key]
      metrics[`busy_${key}`] = busy[key]
    }

    // What the user had must survive the load exactly, and `busy` must really have been busy;
    // timing tails stay report-only because a shared host's load moves them (compare quiet vs
    // busy within one run, and repeat).
    const broken = [...brokenState('quiet', quiet), ...brokenState('busy', busy), ...missingLoad(busy)]

    if (broken.length) {
      throw new Error(`busy workspace run invalid: ${broken.join('; ')}`)
    }

    return { metrics, detail: { quiet, busy } }
  }
}
