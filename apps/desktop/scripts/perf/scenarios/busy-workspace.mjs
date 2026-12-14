// Fluency in a mixed, busy workspace, against a quiet baseline measured the same way on the same
// host in the same run.
//
// Two real chats (A, B) on the connected backend. Each mode runs one action sequence:
//   type a draft into A → switch to B → switch back to A → reopen the pending review (⌘G's path,
//   until the uncommitted file in --review-cwd is listed).
// `busy` runs it while A streams a long code block (a real backend stream) and two right-pane
// terminals receive background output every 50 ms; `quiet` runs it with A finished and the
// terminals silent. Recorded per mode: keystroke → paint latency, per-action time, frame-interval
// distribution, and what survived: the exact draft text, the active chat, and whether A's
// transcript was still pinned to the bottom when the user came back.
//
// Spend-free against a desktop-rig leg, whose fake model streams `[replay:long-code]` for ~20 s:
//
//   node scripts/perf/run.mjs busy-workspace --port <leg cdp> --dev-port <leg vite> \
//     --review-cwd <git repo with an uncommitted change> [--pending-file pending-change.ts]
//
// Fails when the draft, the active chat or the scroll pin did not survive. Timing tails are
// report-only: a busy tail far above the quiet tail is a finding to reproduce before any fix.

import { SELECTORS, sleep } from '../lib/cdp.mjs'
import { frameHistogram, percentile } from '../lib/stats.mjs'

const DRAFT = 'keep this exact draft while the code streams: 42 apples, 7 pears.'
const LONG_CODE_PROMPT = 'busy workspace stream [replay:long-code]'

const round1 = n => (n === null || n === undefined ? null : Math.round(n * 10) / 10)

async function newChat(cdp) {
  const ok = await cdp.eval(`(async () => {
    const before = window.__PERF_DRIVE__.freshDraftKey()
    const button = [...document.querySelectorAll('button[aria-label]')]
      .find(el => /^(new chat|new session)$/i.test((el.getAttribute('aria-label') || '').trim()))
    if (!button) return false
    button.click()
    const deadline = performance.now() + 5000
    while (performance.now() < deadline && window.__PERF_DRIVE__.freshDraftKey() === before) {
      await new Promise(resolve => requestAnimationFrame(resolve))
    }
    return window.__PERF_DRIVE__.freshDraftKey() !== before
  })()`)

  if (!ok) {
    throw new Error('could not open a new chat')
  }

  await sleep(400)
}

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

async function send(cdp, text) {
  await focusComposerEnd(cdp)
  await cdp.send('Input.insertText', { text })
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

// Open chat A (with `prompt`) and chat B, return their routes.
async function seedChats(cdp, token, prompt) {
  await newChat(cdp)
  await send(cdp, `busy B ${token}`)
  await waitFor(cdp, threadHas('done'), 30000, 'chat B answered')
  const hashB = await cdp.eval('location.hash')

  await newChat(cdp)
  await send(cdp, `${prompt} ${token}`)
  await waitFor(cdp, `location.hash !== ${JSON.stringify(hashB)} && location.hash.length > 3`, 30000, 'chat A routed')
  const hashA = await cdp.eval('location.hash')

  return { hashA, hashB }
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

// Background results: two agent terminals receiving output every 50 ms while the user works.
const startBackground = (busy, reviewCwd) => `(() => {
  const pane = window.__PERF_DRIVE__.rightPaneSetup({ cwd: ${JSON.stringify(reviewCwd)}, open: false, terminals: 3 })
  if (!${busy}) return true
  let n = 0
  window.__BUSY__.bg = setInterval(() => {
    n += 1
    window.__PERF_DRIVE__.rightPaneWrite(pane.procId, 'background result ' + n + ' ' + 'x'.repeat(60) + '\\r\\n')
  }, 50)
  return true
})()`

const STOP_RECORDERS = `(() => {
  const rec = window.__BUSY__
  rec.running = false
  clearInterval(rec.bg)
  rec.keyObserver.disconnect()
  try { window.__PERF_DRIVE__.rightPaneReset() } catch {}
  return { frames: rec.frames, keys: rec.keys }
})()`

const PINNED = `(() => {
  const v = document.querySelector(${JSON.stringify(SELECTORS.threadViewport)})
  return v ? v.scrollHeight - v.scrollTop - v.clientHeight < 48 : null
})()`

// Click the sidebar row whose title holds `title` (A's and B's titles both carry the run token).
async function switchTo(cdp, title, hash) {
  const started = Date.now()
  const clicked = await cdp.eval(`(() => {
    const row = [...document.querySelectorAll(${JSON.stringify(SELECTORS.rowButton)})].find(e => e.innerText.includes(${JSON.stringify(title)}))
    if (!row) return false
    row.click()
    return true
  })()`)

  if (!clicked) {
    throw new Error(`no sidebar row titled ${title}`)
  }

  await waitFor(cdp, `location.hash === ${JSON.stringify(hash)} && ${threadHas(title)}`, 15000, `switch to ${title}`)

  return Date.now() - started
}

// Reopen the pending review the way ⌘G does (openReviewFor(null)) for the chat's repo, and time
// it until the pending file is listed again. The page polls per frame, so the time is paint-true.
async function reopenReview(cdp, reviewCwd, pendingFile) {
  const result = await cdp.eval(`(async () => {
    const review = await import('/src/store/review.ts')
    const session = await import('/src/store/session.ts')
    session.setCurrentCwdTransient(${JSON.stringify(reviewCwd)})
    review.closeReview()
    await new Promise(resolve => setTimeout(resolve, 300))
    const listed = () => (document.querySelector('[data-slot="review-pane"]')?.innerText || '').includes(${JSON.stringify(pendingFile)})
    const started = performance.now()
    review.openReviewFor(null)
    while (performance.now() - started < 10000) {
      await new Promise(resolve => requestAnimationFrame(resolve))
      if (review.$reviewOpen.get() && listed()) return performance.now() - started
    }
    return null
  })()`)

  if (result === null) {
    throw new Error(`the reopened Review never listed ${pendingFile} (is --review-cwd a repo with that change?)`)
  }

  return Math.round(result)
}

async function runMode(cdp, mode, { cps, reviewCwd, pendingFile }) {
  const busy = mode === 'busy'
  const token = `${mode}${Date.now().toString(36)}`
  const promptA = busy ? LONG_CODE_PROMPT : `${mode} chat A`
  const { hashA, hashB } = await seedChats(cdp, token, promptA)

  if (busy) {
    await waitFor(cdp, threadHas('def step_3'), 30000, 'code block streaming')
  } else {
    await waitFor(cdp, threadHas('done'), 30000, 'chat A answered')
  }

  await cdp.eval(INSTALL_RECORDERS)
  await cdp.eval(startBackground(busy, reviewCwd))
  const pinnedBefore = await cdp.eval(PINNED)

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

  await sleep(300)
  const actions = {
    switch_away_ms: await switchTo(cdp, `busy B ${token}`, hashB),
    switch_back_ms: await switchTo(cdp, `${promptA} ${token}`, hashA)
  }

  await sleep(600)
  const pinnedAfter = await cdp.eval(PINNED)
  const draft = await cdp.eval(`(document.querySelector(${JSON.stringify(SELECTORS.composer)})?.innerText || '').replace(/\\n$/, '')`)
  actions.review_reopen_ms = await reopenReview(cdp, reviewCwd, pendingFile)
  const { frames, keys } = await cdp.eval(STOP_RECORDERS)
  const streamedWhileAway = busy ? await cdp.eval(threadHas('LONG-CODE-END')) : null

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
    ...actions,
    draft_exact: draft === DRAFT,
    dropped_edits: Math.max(0, DRAFT.length - draft.length),
    active_chat_is_a: (await cdp.eval('location.hash')) === hashA,
    pinned_before: pinnedBefore,
    pinned_after: pinnedAfter,
    stream_finished_meanwhile: streamedWhileAway
  }
}

export default {
  name: 'busy-workspace',
  tier: 'backend',
  description: 'Type, switch chats twice, reopen Review: busy (streaming + background output) vs quiet.',
  async run(cdp, opts = {}) {
    const cps = Number(opts.cps ?? 15)
    const reviewCwd = opts['review-cwd']
    const pendingFile = String(opts['pending-file'] ?? 'pending-change.ts')

    if (!reviewCwd) {
      throw new Error('--review-cwd <git repo with an uncommitted change to --pending-file> is required')
    }

    await cdp.send('Runtime.enable')

    const quiet = await runMode(cdp, 'quiet', { cps, reviewCwd, pendingFile })
    const busy = await runMode(cdp, 'busy', { cps, reviewCwd, pendingFile })
    const metrics = {}

    for (const key of ['keystroke_p95_ms', 'keystroke_max_ms', 'frame_p95_ms', 'frame_p99_ms', 'frames_over_50ms',
      'switch_away_ms', 'switch_back_ms', 'review_reopen_ms', 'dropped_edits']) {
      metrics[`quiet_${key}`] = quiet[key]
      metrics[`busy_${key}`] = busy[key]
    }

    // What the user had must survive the load exactly; timing tails stay report-only because a
    // shared host's load moves them (compare quiet vs busy within one run, and repeat).
    const broken = Object.entries({ quiet, busy }).flatMap(([mode, m]) => [
      ...(m.draft_exact ? [] : [`${mode}: draft changed (${m.dropped_edits} chars lost)`]),
      ...(m.active_chat_is_a ? [] : [`${mode}: came back to the wrong chat`]),
      ...(m.pinned_after === m.pinned_before ? [] : [`${mode}: transcript scroll pin lost`])
    ])

    if (broken.length) {
      throw new Error(`busy workspace lost user state: ${broken.join('; ')}`)
    }

    return { metrics, detail: { quiet, busy } }
  }
}
