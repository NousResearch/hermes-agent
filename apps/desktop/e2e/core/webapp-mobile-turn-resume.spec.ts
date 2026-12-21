/**
 * 390px mobile Webapp continuity: an active streaming turn survives BOTH
 *  1) backgrounding / OS tab suspension (visibility hidden + dropped WebSocket) and foreground wake, and
 *  2) closing the mobile tab mid-reply and reopening the same chat URL in a brand-new tab behind cookie auth.
 *
 * Uses the real built Webapp renderer (`pnpm run build:webapp`), a real cookie-gated profile gateway behind
 * a local TCP proxy, and real Chromium at 390x844 touch geometry. Only the model is scripted.
 */

import { spawnSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'

import {
  composer,
  coreAppEnv,
  type CoreSandbox,
  createCoreSandbox,
  currentSessionId,
  DESKTOP_ROOT,
  freePort,
  hermesCli,
  recordWebSockets,
  renderedTranscript,
  REPO_ROOT,
  sandboxProcesses,
  send,
  startTcpProxy,
  writeProviderHome
} from './harness'
import { gate, startScriptedProvider } from './provider'

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

const U = (n: number) => `U${n}-mobresume${nonce}`
const A = (n: number) => `A${n}-mobresume${nonce}`

const PYTHON = process.env.HERMES_E2E_PYTHON || 'python3'

function signInGateYaml(port: number, publicUrl: string, user: string, passwordHash: string, secret: string): string {
  return (
    `\nwebapp:\n  enabled: true\n  port: ${port}\n  public_url: ${publicUrl}\n` +
    `dashboard:\n  basic_auth:\n    username: ${user}\n    password_hash: '${passwordHash}'\n    secret: '${secret}'\n`
  )
}

function python(sandbox: CoreSandbox, code: string, ...args: string[]): string {
  const result = spawnSync(PYTHON, ['-c', code, ...args], {
    cwd: REPO_ROOT,
    env: coreAppEnv(sandbox),
    encoding: 'utf8'
  })

  expect(result.status, result.stderr).toBe(0)

  return result.stdout.trim()
}

function threadViewport(page: Page) {
  return page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()
}

async function setPageVisibility(page: Page, state: 'hidden' | 'visible'): Promise<void> {
  await page.evaluate(nextState => {
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => nextState })
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => nextState === 'hidden' })
    document.dispatchEvent(new Event('visibilitychange'))

    if (nextState === 'visible') {
      window.dispatchEvent(new Event('focus'))
    } else {
      window.dispatchEvent(new Event('blur'))
    }
  }, state)
}

async function markerBubbleCount(page: Page, marker: string): Promise<number> {
  const { bubbles } = await renderedTranscript(page)

  return bubbles.filter(bubble => bubble.text.includes(marker)).length
}

test('390px mobile Webapp resumes an active turn across background suspension and tab close-and-reopen', async () => {
  test.skip(process.platform !== 'linux', 'runs with the other Webapp journeys (Linux CI)')
  test.setTimeout(300_000)
  expect(
    fs.existsSync(path.join(DESKTOP_ROOT, 'dist-webapp', 'index.html')),
    'the Webapp renderer is built (pnpm run build:webapp)'
  ).toBe(true)

  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('webapp-mobile-resume')
  writeProviderHome(sandbox.hermesHome, provider.url)
  const port = await freePort()
  const proxy = await startTcpProxy(port)
  const origin = `http://127.0.0.1:${proxy.port}`
  const password = python(sandbox, 'import secrets; print("throwaway-" + secrets.token_urlsafe(12))')
  const hash = python(
    sandbox,
    'import sys; from plugins.dashboard_auth.basic import hash_password; print(hash_password(sys.argv[1]))',
    password
  )
  const secret = python(sandbox, 'import secrets; print(secrets.token_hex(32))')
  fs.appendFileSync(
    path.join(sandbox.hermesHome, 'config.yaml'),
    signInGateYaml(port, `http://hermes-webapp.test:${proxy.port}`, 'owner', hash, secret)
  )

  const holdBg = gate()
  const holdReopen = gate()
  let browser: Browser | null = null

  try {
    const started = hermesCli(sandbox, ['webapp', '--no-open', '--skip-build'])
    expect(started.code, started.output).toBe(0)

    browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
    const context = await browser.newContext({
      hasTouch: true,
      viewport: { width: 390, height: 844 }
    })

    const page = await context.newPage()
    const ws = recordWebSockets(page)

    const login = await page.request.post(`${origin}/auth/password-login`, {
      data: { password, provider: 'basic', username: 'owner' },
      headers: { Origin: origin }
    })
    expect(login.status()).toBe(200)

    for (const assetPath of ['/', '/index.html', '/notification-worker.js']) {
      const response = await page.request.get(`${origin}${assetPath}`)
      expect(response.status(), assetPath).toBe(200)
      expect(response.headers()['cache-control'] ?? '', `${assetPath} Cache-Control`).toContain('no-store')
    }

    await page.goto(`${origin}/`)
    await expect(composer(page)).toBeVisible({ timeout: 180_000 })
    await expect
      .poll(() => ws.sockets.some(socket => socket.url.startsWith(`ws://127.0.0.1:${proxy.port}/api/ws`)))
      .toBe(true)

    // Phase 1: Start an active turn, background the 390px tab + drop its socket, let the turn finish
    // while suspended, then return to foreground and verify the complete reply recovers cleanly.
    provider.script(U(1), [{ holdAfterFirstChunk: holdBg, text: [`${A(1)} `, 'resumed ', 'after ', 'background'] }])
    await send(page, `${U(1)} survive background switch`, 'Enter', ws)
    await provider.streamStarted(U(1))
    await expect(threadViewport(page)).toContainText(A(1), { timeout: 60_000 })
    await expect.poll(() => currentSessionId(page)).not.toBe('')
    const sessionId = await currentSessionId(page)

    // Keep the tab offline while backgrounded so it genuinely misses the tail frames and must recover.
    let suspended = true
    await page.route(`${origin}/api/webapp/socket-ticket*`, async route => {
      if (suspended) {
        await route.fulfill({
          body: JSON.stringify({ detail: 'tab suspended in background' }),
          contentType: 'application/json',
          status: 503
        })

        return
      }

      await route.continue()
    })

    const socketsBeforeBg = ws.sockets.length
    await setPageVisibility(page, 'hidden')
    expect(proxy.dropAll()).toBeGreaterThanOrEqual(1)

    holdBg.open()
    await expect
      .poll(() => provider.completions.some(c => c.marker === U(1) && c.finished), { timeout: 60_000 })
      .toBe(true)

    suspended = false
    await page.unroute(`${origin}/api/webapp/socket-ticket*`)
    await setPageVisibility(page, 'visible')

    await expect.poll(() => ws.sockets.length, { timeout: 30_000 }).toBeGreaterThan(socketsBeforeBg)
    await expect(threadViewport(page)).toContainText('resumed after background', { timeout: 60_000 })
    expect(await markerBubbleCount(page, U(1))).toBe(1)
    expect(await markerBubbleCount(page, A(1))).toBe(1)

    // Phase 2: Start a second streaming turn, close the tab mid-reply, and reopen the same chat URL
    // in a brand-new 390px tab using the existing sign-in cookie.
    provider.script(U(2), [{ holdAfterFirstChunk: holdReopen, text: [`${A(2)} `, 'finished ', 'after ', 'reopen'] }])
    await send(page, `${U(2)} survive tab close and reopen`, 'Enter', ws)
    await provider.streamStarted(U(2))
    await expect(threadViewport(page)).toContainText(A(2), { timeout: 60_000 })

    const chatUrl = `${origin}/#/${encodeURIComponent(sessionId)}`
    await page.close()

    const reopened = await context.newPage()
    const reopenedWs = recordWebSockets(reopened)
    await reopened.goto(chatUrl)
    await expect(composer(reopened)).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => currentSessionId(reopened)).toBe(sessionId)
    await expect(threadViewport(reopened)).toContainText(A(1), { timeout: 60_000 })
    await expect(threadViewport(reopened)).toContainText(U(2), { timeout: 60_000 })
    // The reopened tab re-attached to the live running turn while it is still streaming on the gateway.
    await expect(reopened.getByRole('button', { name: /Stop/i }).first()).toBeVisible({ timeout: 30_000 })

    holdReopen.open()
    await expect(threadViewport(reopened)).toContainText(`${A(2)} finished after reopen`, { timeout: 60_000 })
    await expect
      .poll(() =>
        reopenedWs.events.some(event => event.type === 'message.complete' && String(event.payload?.text ?? '').includes(A(2)))
      )
      .toBe(true)

    expect(await markerBubbleCount(reopened, U(1))).toBe(1)
    expect(await markerBubbleCount(reopened, A(1))).toBe(1)
    expect(await markerBubbleCount(reopened, U(2))).toBe(1)
    expect(await markerBubbleCount(reopened, A(2))).toBe(1)

    // Follow-up turn on the reopened tab confirms the session stays interactive.
    provider.script(U(3), [{ text: [`${A(3)} `, 'interactive ', 'after ', 'reopen'] }])
    await send(reopened, `${U(3)} follow up`, 'Enter', reopenedWs)
    await expect(threadViewport(reopened)).toContainText('interactive after reopen', { timeout: 60_000 })
  } finally {
    holdBg.open()
    holdReopen.open()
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
