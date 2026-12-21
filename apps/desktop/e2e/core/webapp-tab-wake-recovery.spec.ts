/**
 * Real-build Webapp E2E for tab-wake liveness probe coalescing, retained wake
 * nudges during reconnect, and parallel post-reconnect config/session refreshes.
 *
 * Uses the real built Webapp renderer (`pnpm run build:webapp`), the real profile
 * gateway (`hermes webapp`), and a real Chromium tab.
 */

import * as fs from 'node:fs'
import * as path from 'node:path'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'

import {
  composer,
  createCoreSandbox,
  DESKTOP_ROOT,
  freePort,
  recordWebSockets,
  sandboxProcesses,
  send,
  startTcpProxy,
  webappLaunchLink,
  writeProviderHome
} from './harness'
import { gate, startScriptedProvider } from './provider'

const nonce = Math.random().toString(36).slice(2, 8).replace(/[^a-z0-9]/g, 'x').padEnd(4, 'q')
const U = (n: number) => `U${n}-wake${nonce}`
const A = (n: number) => `A${n}-wake${nonce}`

async function waitForWebappReady(page: Page): Promise<void> {
  await expect(composer(page)).toBeVisible({ timeout: 180_000 })
  await page.waitForFunction(
    () => {
      let node: Element | null = document.elementFromPoint(window.innerWidth / 2, window.innerHeight / 2)

      if (!node) {
        return false
      }

      while (node) {
        const cs = window.getComputedStyle(node)

        if (cs.position === 'fixed') {
          const r = node.getBoundingClientRect()

          if (r.left <= 1 && r.top <= 1 && r.right >= window.innerWidth - 1 && r.bottom >= window.innerHeight - 1) {
            return false
          }
        }

        node = node.parentElement
      }

      return true
    },
    undefined,
    { polling: 250, timeout: 120_000 }
  )
}

test('paired visibilitychange + focus fires one gateway.ping on the real Webapp socket', async () => {
  test.skip(process.platform !== 'linux', 'runs with the core Webapp lane on Linux')
  expect(
    fs.existsSync(path.join(DESKTOP_ROOT, 'dist-webapp', 'index.html')),
    'the Webapp renderer is built (pnpm run build:webapp)'
  ).toBe(true)

  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('webapp-wake-ping')
  writeProviderHome(sandbox.hermesHome, provider.url)
  const port = await freePort()
  fs.appendFileSync(path.join(sandbox.hermesHome, 'config.yaml'), `\nwebapp:\n  enabled: true\n  port: ${port}\n`)
  let browser: Browser | null = null

  try {
    const link = webappLaunchLink(sandbox)
    browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
    const page: Page = await (await browser.newContext({ viewport: { width: 1280, height: 860 } })).newPage()
    const ws = recordWebSockets(page)

    await page.goto(link)
    await waitForWebappReady(page)
    await expect
      .poll(() => ws.sockets.some(socket => socket.url.startsWith(`ws://127.0.0.1:${port}/api/ws?native_dial=browser`)))
      .toBe(true)

    const pingsBefore = ws.sent.filter(frame => frame.method === 'gateway.ping').length
    await page.evaluate(() => {
      document.dispatchEvent(new Event('visibilitychange'))
      window.dispatchEvent(new Event('focus'))
    })
    await expect
      .poll(() => ws.sent.filter(frame => frame.method === 'gateway.ping').length, { timeout: 15_000 })
      .toBeGreaterThanOrEqual(pingsBefore + 1)
    await page.waitForTimeout(300)
    expect(ws.sent.filter(frame => frame.method === 'gateway.ping').length - pingsBefore).toBe(1)
  } finally {
    await browser?.close().catch(() => undefined)

    for (const proc of sandboxProcesses(sandbox)) {
      try {
        process.kill(proc.pid, 'SIGKILL')
      } catch {
        /* already gone */
      }
    }

    await provider.close()
    sandbox.cleanup()
  }
})

test('Webapp reconnect retains a wake nudge without superseding the active mint and refreshes config + sessions in parallel', async () => {
  test.skip(process.platform !== 'linux', 'runs with the core Webapp lane on Linux')
  expect(
    fs.existsSync(path.join(DESKTOP_ROOT, 'dist-webapp', 'index.html')),
    'the Webapp renderer is built (pnpm run build:webapp)'
  ).toBe(true)

  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('webapp-wake-reconnect')
  writeProviderHome(sandbox.hermesHome, provider.url)
  const port = await freePort()
  fs.appendFileSync(path.join(sandbox.hermesHome, 'config.yaml'), `\nwebapp:\n  enabled: true\n  port: ${port}\n`)
  const proxy = await startTcpProxy(port)
  let browser: Browser | null = null

  try {
    const rawLink = new URL(webappLaunchLink(sandbox))
    rawLink.port = String(proxy.port)
    const link = rawLink.toString()
    const origin = `http://127.0.0.1:${proxy.port}`

    browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
    const page: Page = await (await browser.newContext({ viewport: { width: 1280, height: 860 } })).newPage()
    const ws = recordWebSockets(page)

    await page.goto(link)
    await waitForWebappReady(page)
    await expect
      .poll(() =>
        ws.sockets.some(socket => socket.url.startsWith(`ws://127.0.0.1:${proxy.port}/api/ws?native_dial=browser`))
      )
      .toBe(true)

    const holdMint = gate()
    const mintIntercepted = gate()
    let reconnectTicketRequests = 0

    await page.route(`${origin}/api/webapp/socket-ticket*`, async route => {
      reconnectTicketRequests += 1

      if (reconnectTicketRequests === 1) {
        mintIntercepted.open()
        await holdMint.opened
        await route.fulfill({
          body: JSON.stringify({ detail: 'simulated background wake failure' }),
          contentType: 'application/json',
          status: 503
        })

        return
      }

      await route.continue()
    })

    const holdConfig = gate()
    const configIntercepted = gate()
    let trackingPostReconnectRefreshes = false
    let trackingAfterConfigReleased = false
    let sessionsStartedBeforeConfigSettled = 0
    let sessionsStartedAfterConfigReleased = 0

    await page.route(`${origin}/api/config*`, async route => {
      const url = new URL(route.request().url())

      if (url.pathname === '/api/config' && !trackingAfterConfigReleased) {
        configIntercepted.open()
        await holdConfig.opened
      }

      await route.continue()
    })

    page.on('request', request => {
      const pathname = new URL(request.url()).pathname

      if (pathname !== '/api/sessions' && pathname !== '/api/profiles/sessions/sidebar') {
        return
      }

      if (trackingAfterConfigReleased) {
        sessionsStartedAfterConfigReleased += 1
      } else if (trackingPostReconnectRefreshes) {
        sessionsStartedBeforeConfigSettled += 1
      }
    })

    const socketsBeforeDrop = ws.sockets.length
    expect(proxy.dropAll()).toBeGreaterThanOrEqual(1)

    await mintIntercepted.opened
    expect(reconnectTicketRequests).toBe(1)

    await page.evaluate(() => {
      document.dispatchEvent(new Event('visibilitychange'))
      window.dispatchEvent(new Event('focus'))
    })
    await page.waitForTimeout(200)
    expect(reconnectTicketRequests).toBe(1)

    trackingPostReconnectRefreshes = true
    holdMint.open()

    await expect.poll(() => reconnectTicketRequests, { timeout: 15_000 }).toBeGreaterThanOrEqual(2)
    await expect.poll(() => ws.sockets.length, { timeout: 15_000 }).toBeGreaterThan(socketsBeforeDrop)

    await configIntercepted.opened
    await expect
      .poll(() => sessionsStartedBeforeConfigSettled, {
        message: 'refreshSessions started concurrently while /api/config was still pending',
        timeout: 4_000
      })
      .toBeGreaterThanOrEqual(1)
    await page.waitForTimeout(300)

    trackingAfterConfigReleased = true

    const configDone = page.waitForResponse(
      response => new URL(response.url()).pathname === '/api/config' && response.status() === 200,
      { timeout: 15_000 }
    )

    holdConfig.open()
    await configDone
    await page.waitForTimeout(300)
    expect(sessionsStartedAfterConfigReleased).toBe(0)

    await page.unrouteAll({ behavior: 'ignoreErrors' })

    provider.script(U(1), [{ text: [`${A(1)} `, 'recovered ', 'after ', 'wake'] }])
    await send(page, `${U(1)} verify wake recovery`, 'Enter', ws)
    await expect(page.getByText(A(1)).first()).toBeVisible({ timeout: 60_000 })
  } finally {
    await browser?.close().catch(() => undefined)
    await proxy.close().catch(() => undefined)

    for (const proc of sandboxProcesses(sandbox)) {
      try {
        process.kill(proc.pid, 'SIGKILL')
      } catch {
        /* already gone */
      }
    }

    await provider.close()
    sandbox.cleanup()
  }
})
