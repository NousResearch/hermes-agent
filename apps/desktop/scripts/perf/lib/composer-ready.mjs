// Bounded readiness gate before a scenario types into the chat composer.
//
// A just-started renderer is not ready to type into the moment the perf driver appears: the
// gateway socket may still be dialling, the session list may still be loading, and on a fresh home
// the first-time (Discovery) splash mounts once that list settles, takes focus and makes the chat
// inert. Characters typed then land in the splash and the Enter submits nothing, so a timed turn
// waits out its whole timeout with no request ever reaching the model.
//
// The gate polls the page until the gateway is connected, the session list has settled, no splash
// is up, and the composer is present, outside any inert subtree, and actually holds focus, on two
// consecutive polls. A splash is closed with Escape (its own keyboard way out) and counted. If the
// page never gets there within `timeoutMs`, it throws with the last observed state.

import { SELECTORS, sleep } from './cdp.mjs'

const POLL_MS = 100

export const readinessProbe = composer => `(async () => {
  // the bundled perf surface (perf-probe.tsx): a production perf build has no /src/ modules to import
  const drive = window.__PERF_DRIVE__
  const sessionsSettled = typeof drive?.sessionsLoading === 'function' ? drive.sessionsLoading() === false : null
  const splash = document.querySelector('[data-slot="discovery-splash"]')
  const el = document.querySelector(${JSON.stringify(composer)})
  const inert = !!el && !!el.closest('[inert]')
  if (el && !inert && !splash && !el.contains(document.activeElement)) {
    el.focus()
    const range = document.createRange()
    range.selectNodeContents(el)
    range.collapse(false)
    const sel = window.getSelection()
    sel.removeAllRanges()
    sel.addRange(range)
  }
  const active = document.activeElement
  return {
    connected: window.__PERF_DRIVE__?.connected?.() === true,
    sessionsSettled,
    splash: splash ? splash.getAttribute('data-splash') || 'unknown' : null,
    composer: !!el,
    inert,
    focused: !!el && el.contains(active),
    activeElement: active ? active.getAttribute('data-slot') || active.tagName.toLowerCase() : null
  }
})()`

const ready = s => s.connected && s.sessionsSettled !== false && !s.splash && s.composer && !s.inert && s.focused

async function pressEscape(cdp) {
  for (const type of ['keyDown', 'keyUp']) {
    await cdp.send('Input.dispatchKeyEvent', { type, key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 })
  }
}

/**
 * Resolve once the composer can take typing; returns `{ waited_ms, splashes_closed }`.
 * Throws `composer not ready after <n> ms: <last state>` when the bound runs out.
 */
export async function waitForComposerReady(cdp, { timeoutMs = 30000, now = Date.now, pause = sleep } = {}) {
  const startedAt = now()
  const splashesClosed = []
  let state = null
  let readyPolls = 0

  while (now() - startedAt <= timeoutMs) {
    state = await cdp.eval(readinessProbe(SELECTORS.composer)).catch(error => ({ error: String(error?.message ?? error) }))

    if (state.splash) {
      splashesClosed.push(state.splash)
      await pressEscape(cdp)
      readyPolls = 0
    } else if (ready(state)) {
      readyPolls += 1

      if (readyPolls >= 2) {
        return { waited_ms: now() - startedAt, splashes_closed: splashesClosed }
      }
    } else {
      readyPolls = 0
    }

    await pause(POLL_MS)
  }

  throw new Error(
    `composer not ready after ${timeoutMs} ms: ${JSON.stringify({ ...state, splashes_closed: splashesClosed })}`
  )
}

/** After typing: the composer must hold the text, or the keys went somewhere else. */
export async function assertComposerHolds(cdp, text) {
  const tail = text.slice(-24)
  const state = await cdp.eval(`(() => {
    const el = document.querySelector(${JSON.stringify(SELECTORS.composer)})
    const active = document.activeElement
    return {
      holds: !!el && el.innerText.includes(${JSON.stringify(tail)}),
      composerLength: el ? el.innerText.length : -1,
      activeElement: active ? active.getAttribute('data-slot') || active.tagName.toLowerCase() : null,
      splash: document.querySelector('[data-slot="discovery-splash"]')?.getAttribute('data-splash') ?? null
    }
  })()`)

  if (!state.holds) {
    throw new Error(`typed text did not reach the composer: ${JSON.stringify(state)}`)
  }
}
