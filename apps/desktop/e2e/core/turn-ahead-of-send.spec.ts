import { type ElectronApplication, expect, type Page, test, type WebSocketRoute } from '@playwright/test'

import {
  coreAppEnv,
  createCoreSandbox,
  currentSessionId,
  launchCoreApp,
  recordWebSockets,
  renderedTranscript,
  send,
  waitForInteractive,
  writeProviderHome,
  type WsRecorder
} from './harness'
import { gate, startScriptedProvider } from './provider'

const U = (n: number) => `U${n}-ahead`
const A = (n: number) => `A${n}-ahead`

async function shownOrder(page: Page) {
  const { bubbles } = await renderedTranscript(page)

  return bubbles
    .flatMap(bubble => bubble.text.match(/\b[UA]\d+-ahead\b/g) ?? [])
    .map(marker => marker.replace('-ahead', ''))
    .join(' ')
}

function parse(raw: Buffer | string) {
  try {
    return JSON.parse(String(raw))
  } catch {
    return null
  }
}

async function routeLaterSockets(app: ElectronApplication, rec: WsRecorder) {
  let server: undefined | WebSocketRoute
  let sessionId = ''
  let holding = false
  let peerAdmitted = false
  const heldEvents: (() => void)[] = []
  let heldSubmit: (() => void) | undefined

  await app.context().routeWebSocket(/\/api\/ws/, client => {
    const upstream = client.connectToServer()

    client.onMessage(raw => {
      const msg = parse(raw)

      if (typeof msg?.method === 'string') {
        rec.sent.push({ socket: 0, method: msg.method, params: msg.params })
      }

      if (msg?.method === 'prompt.submit') {
        server = upstream
        sessionId = msg.params.session_id

        if (holding) {
          heldSubmit = () => upstream.send(raw)

          return
        }
      }

      upstream.send(raw)
    })
    upstream.onMessage(raw => {
      const msg = parse(raw)

      if (msg?.id === 'peer-submit') {
        peerAdmitted = Boolean(msg.result?.admission_id)

        return
      }

      if (msg?.method === 'event' && msg.params) {
        rec.events.push({
          socket: 0,
          type: String(msg.params.type ?? ''),
          sessionId: String(msg.params.session_id ?? ''),
          seq: null,
          payload: msg.params.payload
        })

        if (holding) {
          heldEvents.push(() => client.send(raw))

          return
        }
      }

      client.send(raw)
    })
  })

  return {
    hold: () => (holding = true),
    submitHiddenAsPeer: (text: string) =>
      server!.send(
        JSON.stringify({
          jsonrpc: '2.0',
          id: 'peer-submit',
          method: 'prompt.submit',
          params: { session_id: sessionId, text, submission_id: 'peer-hidden-send', display_kind: 'hidden' }
        })
      ),
    peerAdmitted: () => peerAdmitted,
    submitHeld: () => Boolean(heldSubmit),
    release: () => {
      holding = false
      heldEvents.splice(0).forEach(deliver => deliver())
      heldSubmit?.()
      heldSubmit = undefined
    }
  }
}

async function settled(page: Page, ws: WsRecorder, marker: string) {
  await expect
    .poll(() => ws.events.some(e => e.type === 'message.complete' && String(e.payload?.text ?? '').includes(marker)), {
      message: `message.complete for ${marker}`
    })
    .toBe(true)
  await expect(page.locator('[data-slot="composer-root"] button[aria-label="Stop"]')).toHaveCount(0)
}

test('a hidden turn that starts ahead of a send, and a correction typed into it, stay above that send', async () => {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('turn-ahead')
  writeProviderHome(sandbox.hermesHome, provider.url)
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))
  const ws1 = recordWebSockets(page)
  const peerTurn = gate()
  const corrected = gate()

  try {
    await waitForInteractive(app, page)
    provider.script(U(1), [{ text: [`${A(1)} opened`] }])
    await send(page, `${U(1)} start the chat`, 'Enter', ws1)
    await settled(page, ws1, A(1))

    const ws: WsRecorder = { events: [], sent: [], sockets: [] }
    const wire = await routeLaterSockets(app, ws)
    const opened = app.waitForEvent('window')
    await page.evaluate(id => (window as any).hermesDesktop.openSessionWindow(id), await currentSessionId(page))
    const page2 = await opened
    await waitForInteractive(app, page2)
    await expect.poll(() => shownOrder(page2)).toBe('U1 A1')

    provider.script(U(2), [{ text: [`${A(2)} from window two`] }])
    await send(page2, `${U(2)} window two turn`, 'Enter', ws)
    await settled(page2, ws, A(2))

    provider.script(U(3), [{ text: [`${A(3)} `, 'peer reply'], holdAfterFirstChunk: peerTurn }])
    provider.script(U(4), [{ text: [`${A(4)} answered`] }])
    provider.script(U(5), [{ text: [`${A(5)} `, 'corrected reply'], holdAfterFirstChunk: corrected }])

    wire.hold()
    wire.submitHiddenAsPeer(`${U(3)} hidden peer turn`)
    await expect.poll(wire.peerAdmitted, { message: 'peer turn admitted' }).toBe(true)
    await provider.streamStarted(U(3))
    await send(page2, `${U(4)} sent from behind`, 'Enter', ws)
    await expect.poll(wire.submitHeld, { message: 'window two sent' }).toBe(true)
    wire.release()

    await expect.poll(() => shownOrder(page2)).toContain('A3')
    expect(await shownOrder(page2)).toBe('U1 A1 U2 A2 A3 U4')

    await send(page2, `${U(5)} change course`, 'Enter', ws)
    await expect.poll(() => shownOrder(page2)).toContain('A5')
    expect(ws.sent.map(frame => frame.method)).toContain('session.redirect')
    expect(await shownOrder(page2)).toMatch(/^U1 A1 U2 A2 (A3 )?U5 A5 U4$/)

    peerTurn.open()
    corrected.open()
    await settled(page2, ws, A(4))
    await expect.poll(() => shownOrder(page2)).toMatch(/^U1 A1 U2 A2 (A3 )?U5 A5 U4 A4$/)
  } finally {
    peerTurn.open()
    corrected.open()
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
})
