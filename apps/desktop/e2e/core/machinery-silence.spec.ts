/**
 * C2 core: a background process that finishes in an ordinary chat wakes the agent, and a bare
 * `[SILENT]` answer to that wake never paints as the bot's message, live or after a reload.
 *
 * Report: in an ordinary (non-Bot-Chat) Desktop session every `notify` background-process
 * wake-up answered `[SILENT]` printed the marker as the reply text. The gateway drops the final
 * send of a bare marker on a machinery turn (`silence_allowed`), but the viewer's
 * `message.delta` stream had already carried it (the client keeps streamed text when
 * `message.complete` is ""), and every history read returned the stored row (#167482).
 *
 * Real Electron app + real `hermes serve`; only the LLM is scripted (provider.ts). The wake's
 * prompt carries the process's command, so its marker keys the wake's own script. An in-page
 * sampler, installed before every document load, records every frame of the thread above the
 * control turn, so a marker that paints and is later replaced still fails, through the reload
 * too. Control: a typed turn answered `[SILENT]` still gets a visible reply (the gateway's
 * unexpected-silence notice), so a turn that needed an answer is never swallowed.
 */

import { expect, type Page, test } from '@playwright/test'

import {
  coreAppEnv,
  createCoreSandbox,
  currentSessionId,
  launchCoreApp,
  persistedTranscript,
  recordWebSockets,
  renderedTranscript,
  send,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

const U = (n: number) => `U${n}-${nonce}`
const A = (n: number) => `A${n}-${nonce}`

const SILENT = '[SILENT]'

// Review off keeps the background memory fork from adding model calls the script does not key.
const config = `memory:
  nudge_interval: 0
`

/** Records every frame in which `needle` is visible in the thread above `stopAt` (the control turn). */
async function installMarkerSampler(page: Page, needle: string, stopAt: string): Promise<void> {
  const script = ({ n, stop }: { n: string; stop: string }) => {
    const w = window as any
    if (w.__markerSeen) {
      return // already observing this document
    }

    w.__markerSeen = []
    const check = () => {
      const viewport = document.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement | null
      const text = viewport?.innerText ?? ''
      const end = text.indexOf(stop)
      const above = end === -1 ? text : text.slice(0, end)

      if (above.includes(n)) {
        w.__markerSeen.push(above.replace(/\s+/g, ' ').slice(-200))
      }
    }

    const start = () =>
      new MutationObserver(check).observe(document.documentElement, {
        subtree: true,
        childList: true,
        characterData: true
      })

    if (document.documentElement) {
      start()
    } else {
      document.addEventListener('DOMContentLoaded', start)
    }
  }

  await page.addInitScript(script, { n: needle, stop: stopAt })
  await page.evaluate(script, { n: needle, stop: stopAt })
}

async function markerSightings(page: Page): Promise<string[]> {
  return page.evaluate(() => (window as any).__markerSeen ?? [])
}

test('a bare [SILENT] answer to a background-process wake never shows in an ordinary chat', async () => {
  const sandbox = createCoreSandbox('machinery-silence')
  const provider = await startScriptedProvider()

  try {
    writeProviderHome(sandbox.hermesHome, provider.url, config)
    // Turn 1: start a background process with notify, then answer.
    provider.script(U(1), [
      {
        text: ['Starting it.'],
        toolCalls: [{ name: 'terminal', args: { command: `sleep 2; echo ${U(2)} done`, background: true, notify: true } }]
      },
      { text: [`${A(1)} `, 'started.'] }
    ])
    // The wake: its prompt carries the command, so U(2) keys it. Streamed in two pieces, as a model does.
    provider.script(U(2), [{ text: ['[SIL', 'ENT]'] }])
    // Control: a typed turn answered with the bare marker.
    provider.script(U(3), [{ text: [SILENT] }])

    const { app, page } = await launchCoreApp(coreAppEnv(sandbox))

    try {
      const ws = recordWebSockets(page)
      await waitForInteractive(app, page)
      await installMarkerSampler(page, SILENT, U(3))

      await send(page, `${U(1)} run the watcher in the background`, 'Enter', ws)
      const completeIndex = (marker: string) =>
        ws.events.findIndex(e => e.type === 'message.complete' && String(e.payload?.text ?? '').includes(marker))
      await expect
        .poll(() => completeIndex(A(1)), { timeout: 120_000, message: `message.complete for ${A(1)}` })
        .toBeGreaterThan(-1)

      // The process exits, the wake runs, and the scripted model answers [SILENT].
      await expect
        .poll(() => provider.completions.some(c => c.marker === U(2) && c.finished), {
          timeout: 120_000,
          message: 'the process-complete wake reached the model'
        })
        .toBe(true)
      const wakeCompleteIndex = () => ws.events.findIndex((e, i) => e.type === 'message.complete' && i > completeIndex(A(1)))
      await expect.poll(wakeCompleteIndex, { timeout: 60_000, message: 'the wake turn completed' }).toBeGreaterThan(-1)
      await expect(page.locator('[data-slot="composer-root"] button[aria-label="Stop"]')).toHaveCount(0, {
        timeout: 30_000
      })
      // Bounded observation window: a completion that hydrates stored history paints after the frame.
      await page.waitForTimeout(4_000)

      const wake = ws.events[wakeCompleteIndex()]

      const deltas = ws.events
        .slice(completeIndex(A(1)) + 1, wakeCompleteIndex())
        .filter(e => e.type === 'message.delta')
        .map(e => String(e.payload?.text ?? ''))
        .join('')

      expect(String(wake?.payload?.text ?? ''), 'the wake delivered no marker').not.toContain(SILENT)
      expect(deltas, 'no streamed delta carried the marker').not.toContain('[SIL')

      // The stored row keeps what the model said; only the display is silent.
      const sessionId = await currentSessionId(page)
      const stored = await persistedTranscript(page, sessionId)
      expect(
        stored.filter(m => m.role === 'assistant' && m.content === SILENT),
        'the wake verdict row is stored, typed hidden for display'
      ).toEqual([{ role: 'assistant', content: SILENT, displayKind: 'hidden' }])

      // History re-read on reload: the row stays hidden (the sampler is reinstalled on the new document).
      const liveSightings = await markerSightings(page)
      await page.reload()
      await waitForInteractive(app, page)
      await expect
        .poll(async () => (await renderedTranscript(page)).fullText.includes(A(1)), {
          timeout: 60_000,
          message: 'the chat re-hydrated after reload'
        })
        .toBe(true)

      // Control: a typed turn answered with the bare marker still gets a visible reply live.
      const beforeControl = ws.events.length
      await send(page, `${U(3)} reply with the silence marker`, 'Enter', ws)
      await expect
        .poll(() => ws.events.slice(beforeControl).some(e => e.type === 'message.complete'), {
          timeout: 120_000,
          message: 'the typed turn completed'
        })
        .toBe(true)
      const control = ws.events.slice(beforeControl).find(e => e.type === 'message.complete')
      const controlText = String(control?.payload?.text ?? '').trim()
      expect(controlText, 'a typed turn answered [SILENT] still shows a reply').not.toBe('')
      expect(controlText, 'and that reply is not the bare marker').not.toBe(SILENT)

      expect(
        [...liveSightings, ...(await markerSightings(page))],
        'the wake marker never painted, live or after reload'
      ).toEqual([])
    } finally {
      await app.close().catch(() => {})
    }
  } finally {
    await provider.close()
    sandbox.cleanup()
  }
})
