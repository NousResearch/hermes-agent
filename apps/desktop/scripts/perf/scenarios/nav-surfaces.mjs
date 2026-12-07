// The three desktop actions that feel laggy: mint a session tab, switch
// between populated chat tabs, and flip between those tabs and the terminal
// (the embedded TUI host). Report-only. No LLM credits.
//
//   node scripts/perf/run.mjs nav-surfaces --spawn --runs 20

import { resolve } from 'node:path'

import { DESKTOP_DIR } from '../lib/launch.mjs'
import { summarize } from '../lib/stats.mjs'

// The terminal panes open in the checkout itself, wherever it lives.
const REPO_ROOT = resolve(DESKTOP_DIR, '..', '..')

const measure = `
  async function measure(label, act) {
    const longtasks = []
    let observer = null
    try {
      observer = new PerformanceObserver(list => {
        for (const entry of list.getEntries()) longtasks.push(entry.duration)
      })
      observer.observe({ entryTypes: ['longtask'] })
    } catch {}
    const t0 = performance.now()
    const extra = await act()
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
    try { observer && observer.disconnect() } catch {}
    return {
      label,
      ms: Math.round((performance.now() - t0) * 10) / 10,
      longtaskMax: Math.round((longtasks.length ? Math.max(...longtasks) : 0) * 10) / 10,
      extra: extra || null
    }
  }
`

export default {
  name: 'nav-surfaces',
  tier: 'report',
  description: 'New session tab, chat-tab switch, and terminal/TUI reveal.',
  async run(cdp) {
    await cdp.send('Runtime.enable')

    const result = await cdp.eval(`
      (async () => {
        ${measure}
        const tree = () => window.__HERMES_LAYOUT_TREE__
        const tiles = () => window.__HERMES_SESSION_TILES__
        if (!tree() || !tiles() || !window.__PERF_DRIVE__) return { error: 'dev hooks missing' }
        const samples = []

        const clickNew = () => {
          const button = [...document.querySelectorAll('button[aria-label]')]
            .find(el => /^(new chat|new session|new session tab|new chat tab)$/i.test((el.getAttribute('aria-label') || '').trim()))
          if (!button) {
            return [...document.querySelectorAll('button[aria-label]')].map(el => el.getAttribute('aria-label')).slice(0, 30)
          }
          button.click()
          return null
        }

        const hook = tiles()
        const opened = []
        for (let n = 1; n <= 6; n++) {
          const sid = 'perf-nav-' + n
          const rid = 'perf-nav-rt-' + n
          const messages = []
          for (let turn = 0; turn < 24; turn++) {
            messages.push({
              id: sid + '-u' + turn, role: 'user', timestamp: Date.now(),
              parts: [{ type: 'text', text: 'Question ' + turn + ' about module ' + n }]
            })
            messages.push({
              id: sid + '-a' + turn, role: 'assistant', timestamp: Date.now(), pending: false,
              parts: [{ type: 'text', text: 'Answer ' + turn + ' for module ' + n + '. The handler flushes once. function flush' + turn + '() { return ' + turn + ' }' }]
            })
          }
          hook.open(sid, 'center')
          hook.patch(sid, { runtimeId: rid })
          hook.update(rid, () => ({
            storedSessionId: sid, messages, branch: '', cwd: '', model: '', provider: '',
            reasoningEffort: '', serviceTier: '', fast: false, yolo: false, personality: '',
            busy: false, awaitingResponse: false, streamId: null, sawAssistantPayload: true,
            pendingBranchGroup: null, interrupted: false, interimBoundaryPending: false,
            needsInput: false, turnStartedAt: null, usage: null
          }))
          opened.push({ sid, rid })
        }

        for (let round = 0; round < 4; round++) {
          for (const { sid } of opened) {
            samples.push(await measure('tab-switch', async () => {
              tree().reveal('session-tile:' + sid)
              return sid
            }))
          }
        }

        // New chat replaces the open transcript with a draft. It does not mint a
        // session-tile, so the ready signal is the draft key the click rotates.
        {
          const beforeKey = window.__PERF_DRIVE__.freshDraftKey()
          samples.push(await measure('new-session-tab', async () => {
            const labels = clickNew()
            if (labels) return { missingButton: labels }
            const deadline = performance.now() + 3000
            while (performance.now() < deadline && window.__PERF_DRIVE__.freshDraftKey() === beforeKey) {
              await new Promise(resolve => requestAnimationFrame(resolve))
            }
            return window.__PERF_DRIVE__.freshDraftKey() === beforeKey ? { timeout: true } : { draft: true }
          }))
        }

        // Seeded closed: opening it in setup ran the takeover measure before the clock started.
        const pane = window.__PERF_DRIVE__.rightPaneSetup({ cwd: ${JSON.stringify(REPO_ROOT)}, open: false, terminals: 2 })
        if (pane.terminalIds && pane.terminalIds[0]) window.__PERF_DRIVE__.rightPaneSelect(pane.terminalIds[0])
        for (let round = 0; round < 6; round++) {
          // The first reveal boots xterm and the shell; later ones show the kept-alive terminal.
          samples.push(await measure(round === 0 ? 'terminal-open' : 'terminal-reveal', async () => {
            window.focus()
            const focused = document.hasFocus()
            const fontReady = typeof document.fonts?.check === 'function' ? document.fonts.check("400 11px 'JetBrains Mono'") : null
            window.__TERMINAL_BOOT__ = { reveal: performance.now() }
            tree().reveal('terminal')
            const deadline = performance.now() + 4000
            // A warm terminal stays mounted with its box while hidden (visibility and
            // opacity): wait for the overlay to be revealed, not just for a box.
            const shown = () => {
              const overlay = document.querySelector('[data-persistent-terminal]')
              const xterm = overlay?.querySelector('.xterm')
              if (!overlay || !xterm || xterm.clientWidth <= 0) return false
              const style = getComputedStyle(overlay)
              return style.visibility === 'visible' && Number(style.opacity) > 0
            }
            while (performance.now() < deadline && !shown()) {
              await new Promise(resolve => requestAnimationFrame(resolve))
            }
            if (!shown()) return { timeout: true }
            const boot = window.__TERMINAL_BOOT__ || {}
            const at = boot.reveal || 0
            const span = name => (boot[name] ? Math.round((boot[name] - at) * 10) / 10 : null)
            return {
              xterm: Boolean(document.querySelector('.xterm')),
              focused,
              fontReady,
              mounted: span('mounted'),
              session: span('session'),
              font: span('font'),
              fontDone: span('fontDone'),
              open: span('open'),
              opened: span('opened'),
              instance: span('instance'),
              hook: span('hook'),
              workspace: span('workspace'),
              shell: span('shell')
            }
          }))
          // The PTY starts on a later frame than the reveal, so the open sample
          // stops before it. Time a successful start on its own from the same
          // reveal mark (persistent.tsx's \`shell\` mark is a re-render, not this).
          if (round === 0) {
            const boot = window.__TERMINAL_BOOT__ || {}
            const deadline = performance.now() + 4000
            while (performance.now() < deadline && boot.ptyStarted === undefined) {
              await new Promise(resolve => requestAnimationFrame(resolve))
            }
            samples.push(boot.ptyStarted === undefined
              ? { label: 'terminal-shell', ms: 0, extra: { timeout: true } }
              : { label: 'terminal-shell', ms: Math.round((boot.ptyStarted - boot.reveal) * 10) / 10, extra: null })
          }
          samples.push(await measure('chat-return', async () => {
            tree().reveal('session-tile:' + opened[round % opened.length].sid)
            return null
          }))
        }

        for (const { sid, rid } of opened) {
          try { hook.update(rid, prev => ({ ...prev, busy: false, streamId: null })) } catch {}
          try { hook.close(sid) } catch {}
        }
        try { window.__PERF_DRIVE__.rightPaneReset() } catch {}

        const pick = label => samples.filter(sample => sample.label === label).map(sample => sample.ms)
        return { samples, summary: {
          newSession: summarizeLike(pick('new-session-tab')),
          tabSwitch: summarizeLike(pick('tab-switch')),
          terminalOpen: summarizeLike(pick('terminal-open')),
          terminal: summarizeLike(pick('terminal-reveal')),
          chatReturn: summarizeLike(pick('chat-return'))
        } }

        function summarizeLike(values) {
          if (!values.length) return { n: 0, p50: 0, p95: 0, p99: 0, max: 0 }
          const sorted = [...values].sort((a, b) => a - b)
          const at = p => sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))]
          return { n: values.length, p50: at(0.5), p95: at(0.95), p99: at(0.99), max: sorted[sorted.length - 1] }
        }
      })()
    `)

    if (!result || result.error) {
      throw new Error(`nav-surfaces failed: ${result?.error || 'no result'}`)
    }

    // A missing button or a timeout is no latency sample. Fail the run rather
    // than report a partial (or empty, so 0 ms) metric.
    const invalid = result.samples.filter(
      sample => sample.extra && (sample.extra.timeout || sample.extra.missingButton)
    )

    if (invalid.length) {
      throw new Error(
        `nav-surfaces: ${invalid.length} invalid sample(s): ${JSON.stringify(invalid.map(({ label, extra }) => ({ label, extra })))}`
      )
    }

    const pick = label => result.samples.filter(sample => sample.label === label).map(sample => sample.ms)
    const tab = summarize(pick('tab-switch'))
    const created = summarize(pick('new-session-tab'))
    const firstOpen = summarize(pick('terminal-open'))
    const shellStart = summarize(pick('terminal-shell'))
    const terminal = summarize(pick('terminal-reveal'))
    const back = summarize(pick('chat-return'))
    const longtaskMax = Math.max(0, ...result.samples.map(sample => sample.longtaskMax || 0))

    return {
      metrics: {
        new_session_tab_p95_ms: created.p95,
        tab_switch_p50_ms: tab.p50,
        tab_switch_p95_ms: tab.p95,
        tab_switch_max_ms: tab.max,
        terminal_open_ms: firstOpen.max,
        terminal_shell_start_ms: shellStart.max,
        terminal_reveal_p95_ms: terminal.p95,
        terminal_reveal_max_ms: terminal.max,
        chat_return_p95_ms: back.p95,
        chat_return_max_ms: back.max,
        longtask_max_ms: Math.round(longtaskMax * 10) / 10
      },
      detail: result
    }
  }
}
