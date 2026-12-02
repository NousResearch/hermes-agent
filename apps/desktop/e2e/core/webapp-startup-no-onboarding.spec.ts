import * as fs from 'node:fs'
import * as path from 'node:path'

import { type Browser, chromium, expect, test } from '@playwright/test'

import {
  composer,
  createCoreSandbox,
  DESKTOP_ROOT,
  freePort,
  recordWebSockets,
  sandboxProcesses,
  webappLaunchLink,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'

test('Webapp startup skips onboarding.state, omits desktop_local, and clears the connecting overlay after WS open', async () => {
  expect(
    fs.existsSync(path.join(DESKTOP_ROOT, 'dist-webapp', 'index.html')),
    'the Webapp renderer is built (pnpm run build:webapp)'
  ).toBe(true)

  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('webapp-no-onb')
  writeProviderHome(sandbox.hermesHome, provider.url)
  const port = await freePort()
  fs.appendFileSync(path.join(sandbox.hermesHome, 'config.yaml'), `\nwebapp:\n  enabled: true\n  port: ${port}\n`)
  let browser: Browser | null = null

  try {
    const link = webappLaunchLink(sandbox)
    browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })

    const context = await browser.newContext({
      reducedMotion: 'reduce',
      viewport: { width: 1280, height: 860 }
    })

    const page = await context.newPage()
    const ws = recordWebSockets(page)

    await page.goto(link)
    await expect(composer(page)).toBeVisible({ timeout: 180_000 })

    await expect
      .poll(() => ws.sockets.some(socket => socket.url.startsWith(`ws://127.0.0.1:${port}/api/ws?native_dial=browser`)))
      .toBe(true)
    await expect
      .poll(() =>
        ws.sent.some(frame => frame.method === 'client.capabilities' && frame.params?.server_requests === true)
      )
      .toBe(true)

    expect(ws.sent.filter(frame => frame.method === 'onboarding.state')).toEqual([])
    expect(ws.sent.filter(frame => frame.method === 'client.capabilities' && frame.params?.desktop_local)).toEqual([])

    const connectingOverlay = page.locator('[data-glass-opaque]')
    await expect(connectingOverlay).toHaveCount(0, { timeout: 15_000 })

    const status = await page.evaluate(async () => {
      const desktop = (window as unknown as { hermesDesktop: { api: (req: { path: string }) => Promise<unknown> } })
        .hermesDesktop

      return desktop.api({ path: '/api/status' })
    })

    expect(status).toBeTruthy()

    const sentBeforeReload = ws.sent.length
    await page.reload()
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect(connectingOverlay).toHaveCount(0, { timeout: 15_000 })
    await expect
      .poll(() =>
        ws.sent
          .slice(sentBeforeReload)
          .some(frame => frame.method === 'client.capabilities' && frame.params?.server_requests === true)
      )
      .toBe(true)

    expect(ws.sent.filter(frame => frame.method === 'onboarding.state')).toEqual([])
    expect(ws.sent.filter(frame => frame.method === 'client.capabilities' && frame.params?.desktop_local)).toEqual([])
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
