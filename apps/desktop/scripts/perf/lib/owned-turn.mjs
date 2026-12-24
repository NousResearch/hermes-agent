// Handing the app back after a measured turn fails. A scenario that throws while a chat is mid-turn
// leaves the next scenario, or the harness's teardown, facing Electron's quit guard (lib/idle.mjs).
// Waiting is not enough: a turn can outlive any allowance (a long stream), so the scenario must be able
// to stop it - but only the work it started itself, never another chat's.
//
// Ownership comes from the app's own wire, not from text on screen: the prompt.submit request whose
// params.text carries the measured prompt's unique tag names the session it went to (params.session_id).
// The app's Stop acts on the chat in front, so the scenario presses it only when that chat is the owned
// session and it is the one working. Otherwise, or if Stop does not bring the app to idle in time, the
// failure is reported as a cleanup failure, never as the bare original error. Invariants: the app is
// handed back idle or the failure says it is not; only the owned session is ever stopped; the measured
// prompt is never submitted again.

import { SELECTORS } from './cdp.mjs'
import { waitIdle } from './idle.mjs'

// Records every prompt.submit carrying `tag`: how many and which session ids. Installed once per page
// (WebSocket.prototype.send, so a re-dialled socket is covered); one record per tag. Self-contained.
export const ownerWire = tag => `(() => {
  const proto = WebSocket.prototype
  if (!proto.__perfOwnerWrapped) {
    const send = proto.send
    proto.send = function (data) {
      try { window.__PERF_OWNERS__ && window.__PERF_OWNERS__.see(data) } catch {}
      return send.call(this, data)
    }
    proto.__perfOwnerWrapped = true
  }
  if (!window.__PERF_OWNERS__) {
    const tags = {}
    window.__PERF_OWNERS__ = {
      tags,
      see(data) {
        if (typeof data !== 'string') return
        for (const tag of Object.keys(tags)) {
          if (!data.includes(tag)) continue
          let frame = null
          try { frame = JSON.parse(data) } catch { return }
          const params = frame && frame.method === 'prompt.submit' ? frame.params : null
          if (!params || typeof params.text !== 'string' || !params.text.includes(tag)) continue
          const rec = tags[tag]
          rec.submits += 1
          if (typeof params.session_id === 'string' && params.session_id && !rec.sessions.includes(params.session_id)) rec.sessions.push(params.session_id)
        }
      }
    }
  }
  window.__PERF_OWNERS__.tags[${JSON.stringify(tag)}] = { submits: 0, sessions: [] }
  return true
})()`

export const readOwner = tag =>
  `(window.__PERF_OWNERS__ && window.__PERF_OWNERS__.tags[${JSON.stringify(tag)}]) || null`

/** The one session a tagged prompt was submitted to, or why there is none. */
export function ownedSession(record) {
  if (!record || record.submits === 0 || record.sessions.length === 0) {
    return { session: null, reason: 'no prompt.submit carrying this turn\'s tag was seen, so no work is known to be this run\'s' }
  }

  if (record.sessions.length > 1) {
    return { session: null, reason: `this turn's tag was submitted to ${record.sessions.length} sessions; which one is this run's is ambiguous` }
  }

  return { session: record.sessions[0], reason: null }
}

/**
 * After the grace wait found the app still mid-turn: stop the owned session, or say why not.
 * `active`/`busy` are the chat in front and its busy flag (the only chat the app's Stop acts on).
 */
export function cleanupAction({ session, reason, active, busy }) {
  if (!session) {
    return { stop: null, reason }
  }

  if (active !== session) {
    return { stop: null, reason: `the owned chat (${session}) is not the one in front (${active}), and Stop acts only on that one; nothing was stopped` }
  }

  if (!busy) {
    return { stop: null, reason: 'the owned chat is idle, so the work still live is not this run\'s; nothing was stopped' }
  }

  return { stop: session, reason: null }
}

const VIEW = `import('/src/store/session.ts').then(m => ({ active: m.$activeSessionId.get(), busy: m.$busy.get() === true }))`

// Focus the main composer only if the owned chat is (still) the one in front and working: the Escape
// that follows is the composer's Stop (haltRun), the same as the Stop button.
const focusForStop = session => `import('/src/store/session.ts').then(m => {
  if (m.$activeSessionId.get() !== ${JSON.stringify(session)} || m.$busy.get() !== true) return false
  const el = document.querySelector(${JSON.stringify(SELECTORS.composer)})
  if (!el) return false
  el.focus()
  return document.activeElement === el
})`

/**
 * Hand the app back idle after a failure in the turn tagged `tag`: wait `graceMs` for it to settle; if it
 * does not, stop the owned turn once (only if it is in front and working), then wait `stopWaitMs`.
 * Returns { idle, stopped, session, reason }; `idle: false` always carries the reason.
 * `focus` may bring the owned chat to the front first (a scenario that navigated away from it).
 */
export async function settleOwnedTurn(cdp, tag, { graceMs = 90000, stopWaitMs = 30000, focus } = {}) {
  if (await waitIdle(cdp, graceMs)) {
    return { idle: true, stopped: false, session: null, reason: null }
  }

  const owner = ownedSession(await cdp.eval(readOwner(tag)).catch(() => null))

  if (owner.session && focus) {
    await focus().catch(() => null)
  }

  const view = await cdp.eval(VIEW).catch(() => ({ active: null, busy: false }))
  const action = cleanupAction({ ...owner, ...view })

  if (!action.stop) {
    return { idle: false, stopped: false, session: owner.session, reason: action.reason }
  }

  if (!(await cdp.eval(focusForStop(action.stop)).catch(() => false))) {
    return { idle: false, stopped: false, session: action.stop, reason: 'the owned chat stopped being the one in front (or its composer could not take focus) before Stop; nothing was stopped' }
  }

  await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 })
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 })

  if (await waitIdle(cdp, stopWaitMs)) {
    return { idle: true, stopped: true, session: action.stop, reason: null }
  }

  const after = await cdp.eval(VIEW).catch(() => ({ active: null, busy: true }))

  return {
    idle: false,
    stopped: true,
    session: action.stop,
    reason: after.active === action.stop && !after.busy
      ? `the owned turn stopped, but other work (not this run's) is still live after ${stopWaitMs} ms; it was left running`
      : `the owned turn was stopped but still reads mid-turn after ${stopWaitMs} ms`
  }
}

/**
 * The error a failed scenario throws once cleanup has run: the original one if the app is idle again,
 * else a cleanup failure naming both (the caller must not treat the app as reusable).
 */
export function handBack(error, cleanup) {
  if (cleanup.idle) {
    error.cleanup = cleanup

    return error
  }

  const failure = new Error(`cleanup failed, the app is NOT idle: ${cleanup.reason}. Original failure: ${error?.message ?? error}`, { cause: error })
  failure.cleanup = cleanup

  return failure
}
