// Handing the app back after a measured turn fails. A scenario that throws while a chat is mid-turn
// leaves the next scenario, or the harness's teardown, facing Electron's quit guard (lib/idle.mjs).
// Waiting is not enough: a turn can outlive any allowance (a long stream), so the scenario must be able
// to stop it - but only the run it started itself: never another chat's, never a later run in the same
// chat (the user's follow-up), never the chat's queue.
//
// Ownership comes from the gateway's own identities on the app's wire, never from text on screen or
// from which chat is in front:
//   * the prompt.submit whose params.text carries the measured prompt's unique tag names the session
//     (params.session_id) and the submission (params.submission_id); its reply names the admission;
//   * the run is the message.start in that session for that admission (or submission): it carries the
//     run's execution_generation;
//   * that run ends with the message.complete / message.error of the same generation.
// Ownership expires when the run ends, when a later run starts in the session, or when the session gets
// other input (a submit, redirect or steer) after the measured prompt: from then on what runs may be the
// user's. With ownership current, the scenario sends session.interrupt fenced to the run's generation on
// the very socket that submitted the prompt, in the same renderer task as the check (no frame of the app
// can come between them), without hold_queue: the gateway stops the run only while that generation is
// the one running (stale_generation otherwise) and never holds the queue. Otherwise, or if the app does
// not reach idle in time, the failure is reported as a cleanup failure, never as the bare original error.
// Invariants: the app is handed back idle or the failure says it is not; only the measured run is ever
// stopped; the queue is never parked; the measured prompt is never submitted again.

import { waitIdle } from './idle.mjs'

// Per page, once (WebSocket.prototype.send, so a re-dialled socket is covered; each socket's replies and
// events are read from the first frame it sends). One record per tag. Self-contained.
export const ownerWire = tag => `(() => {
  const proto = WebSocket.prototype
  if (!window.__PERF_OWNERS__) {
    const O = window.__PERF_OWNERS__ = { tags: {}, sockets: {}, requests: {} }
    const parse = data => { if (typeof data !== 'string') return null; try { return JSON.parse(data) } catch { return null } }
    O.seeOut = (socket, data) => {
      const frame = parse(data)
      const params = frame && frame.params
      if (!frame || !frame.method || !params) return
      for (const [tag, rec] of Object.entries(O.tags)) {
        if (frame.method === 'prompt.submit' && typeof params.text === 'string' && params.text.includes(tag)) {
          rec.submits += 1
          if (typeof params.session_id === 'string' && params.session_id && !rec.sessions.includes(params.session_id)) rec.sessions.push(params.session_id)
          if (typeof params.submission_id === 'string' && params.submission_id) rec.submissions.push(params.submission_id)
          if (typeof params.profile === 'string') rec.profile = params.profile
          const { id, method, params: _p, ...envelope } = frame
          rec.envelope = envelope
          O.requests[String(id)] = tag
          O.sockets[tag] = socket
        } else if (rec.submits > 0 && rec.sessions.includes(params.session_id)
                   && ['prompt.submit', 'session.redirect', 'session.steer'].includes(frame.method)) {
          rec.laterInput.push(frame.method)
        }
      }
    }
    O.seeIn = data => {
      const frame = parse(data)
      if (!frame) return
      if (frame.id !== undefined && frame.id !== null && !frame.method) {
        const tag = O.requests[String(frame.id)]
        const result = frame.result && typeof frame.result === 'object' ? frame.result : {}
        if (tag && typeof result.admission_id === 'string') O.tags[tag].admissions.push(result.admission_id)
        for (const rec of Object.values(O.tags)) {
          if (rec.stop && rec.stop.id === frame.id) {
            rec.stop.reply = frame.error
              ? { refused: true, reason: String((frame.error.data && frame.error.data.reason) || frame.error.message || 'refused') }
              : { refused: false, state: result.execution_state ?? null, generation: result.execution_generation ?? null }
          }
        }
        return
      }
      const p = frame.params
      if (!p || typeof p.type !== 'string') return
      const payload = p.payload && typeof p.payload === 'object' ? p.payload : {}
      for (const rec of Object.values(O.tags)) {
        if (!rec.sessions.includes(p.session_id)) continue
        const mine = rec.runs.some(r => r.session === p.session_id && r.generation === p.execution_generation)
        if (p.type === 'message.start') {
          if (rec.admissions.includes(p.admission_id) || rec.submissions.includes(payload.user_submission_id)) {
            if (!mine) rec.runs.push({ session: p.session_id, generation: p.execution_generation ?? null })
          } else if (rec.runs.length && !mine) {
            rec.laterStarts.push(p.execution_generation ?? null)
          }
        } else if ((p.type === 'message.complete' || p.type === 'message.error') && mine) {
          rec.ended = true
        }
      }
    }
    const send = proto.send
    proto.send = function (data) {
      try {
        if (!this.__perfOwnerRead) { this.__perfOwnerRead = true; this.addEventListener('message', ev => { try { O.seeIn(ev.data) } catch {} }) }
        O.seeOut(this, data)
      } catch {}
      return send.call(this, data)
    }
  }
  window.__PERF_OWNERS__.tags[${JSON.stringify(tag)}] = {
    submits: 0, sessions: [], submissions: [], admissions: [], profile: null, envelope: null,
    runs: [], ended: false, laterStarts: [], laterInput: [], stop: null
  }
  return true
})()`

export const readOwner = tag =>
  `(() => { const r = window.__PERF_OWNERS__ && window.__PERF_OWNERS__.tags[${JSON.stringify(tag)}]; return r ? JSON.parse(JSON.stringify(r)) : null })()`

/**
 * The run a tagged prompt started, while it is still provably the measured run, or why there is none.
 * Pure and self-contained: it also runs inside the page (stopFrame), from the same source.
 */
export function ownedRun(record) {
  if (!record || record.submits === 0 || record.sessions.length === 0) {
    return { session: null, generation: null, reason: 'no prompt.submit carrying this turn\'s tag was seen, so no work is known to be this run\'s' }
  }

  if (record.sessions.length > 1 || record.submits > 1) {
    return { session: null, generation: null, reason: `this turn's tag reached prompt.submit ${record.submits} times in ${record.sessions.length} session(s); which run is this run's is ambiguous` }
  }

  const gens = [...new Set(record.runs.map(r => r.generation))]

  if (gens.length === 0) {
    return { session: null, generation: null, reason: 'no run of this turn\'s admission was seen starting (message.start), so what is running is not known to be this run\'s' }
  }

  if (gens.length > 1 || typeof gens[0] !== 'number') {
    return { session: null, generation: null, reason: `this turn's admission started ${gens.length} run(s) without one execution generation; which is this run's is ambiguous` }
  }

  const generation = gens[0]

  if (record.ended) {
    return { session: null, generation, reason: `this turn's run (generation ${generation}) already ended; whatever runs now is not this run's` }
  }

  if (record.laterStarts.length > 0) {
    return { session: null, generation, reason: `a later run (generation ${record.laterStarts.join(', ')}) started in the measured chat; it is not this run's` }
  }

  if (record.laterInput.length > 0) {
    return { session: null, generation, reason: `the measured chat got other input (${[...new Set(record.laterInput)].join(', ')}) after this turn's prompt; the run may carry it, so it is not provably this run's` }
  }

  return { session: record.sessions[0], generation, reason: null }
}

// In ONE renderer task: re-read the record, decide, and if the run is still provably ours send the fenced
// session.interrupt on the socket that submitted it (no hold_queue). Nothing of the app's can run between.
export const stopFrame = tag => `(() => {
  const O = window.__PERF_OWNERS__
  const rec = O && O.tags[${JSON.stringify(tag)}]
  const own = (${ownedRun.toString()})(rec)
  if (!own.session) return { sent: false, generation: own.generation, reason: own.reason }
  const socket = O.sockets[${JSON.stringify(tag)}]
  if (!socket || socket.readyState !== 1) return { sent: false, generation: own.generation, reason: 'the connection that submitted this turn is gone; nothing was stopped' }
  const id = 'perf-stop-' + Math.random().toString(36).slice(2)
  rec.stop = { id, session: own.session, generation: own.generation, reply: null }
  const params = { session_id: own.session, execution_generation: own.generation, ...(rec.profile ? { profile: rec.profile } : {}) }
  socket.send(JSON.stringify({ ...(rec.envelope || {}), id, method: 'session.interrupt', params }))
  return { sent: true, session: own.session, generation: own.generation, reason: null }
})()`

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))

async function stopReply(cdp, tag, ms) {
  const end = Date.now() + ms

  while (Date.now() < end) {
    const reply = (await cdp.eval(readOwner(tag)).catch(() => null))?.stop?.reply

    if (reply) {
      return reply
    }

    await sleep(100)
  }

  return null
}

/**
 * Hand the app back idle after a failure in the turn tagged `tag`: wait `graceMs` for it to settle; if it
 * does not, stop the measured run once (fenced to its generation), then wait `stopWaitMs`.
 * Returns { idle, stopped, session, generation, reason }; `idle: false` always carries the reason.
 */
export async function settleOwnedTurn(cdp, tag, { graceMs = 90000, stopWaitMs = 30000 } = {}) {
  if (await waitIdle(cdp, graceMs)) {
    return { idle: true, stopped: false, session: null, generation: null, reason: null }
  }

  const sent = await cdp.eval(stopFrame(tag)).catch(error => ({ sent: false, generation: null, reason: `the stop could not be sent (${error?.message ?? error})` }))

  if (!sent.sent) {
    return { idle: false, stopped: false, session: null, generation: sent.generation ?? null, reason: `${sent.reason}; nothing was stopped` }
  }

  const reply = await stopReply(cdp, tag, Math.min(stopWaitMs, 10000))
  const stopped = reply !== null && !reply.refused
  const base = { stopped, session: sent.session, generation: sent.generation }

  if (await waitIdle(cdp, stopWaitMs)) {
    return { idle: true, ...base, reason: null }
  }

  if (reply?.refused) {
    return { idle: false, ...base, reason: `the gateway refused the stop (${reply.reason}): generation ${sent.generation} was no longer the run in that chat; nothing was stopped and work is still live` }
  }

  const after = await cdp.eval(readOwner(tag)).catch(() => null)

  return {
    idle: false,
    ...base,
    reason: after?.ended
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
