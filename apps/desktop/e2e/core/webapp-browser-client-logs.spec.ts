/**
 * Real-build Webapp proof of redacted browser client-log capture for Send Diagnostics
 * and the boot-failure recovery log view (HADESK-158):
 *  - `console.warn`, `console.error`, `unhandledrejection`, and `[boot]` timings are
 *    captured into `window.hermesDesktop.getRecentLogs()` with secrets, tokens, tickets,
 *    headers, and `/api/` query strings redacted before storage, while `revealLogs()`
 *    remains safely disabled (`ok: false`);
 *  - clicking Send Diagnostics -> Upload attaches the captured log as
 *    `extra_files['browser-client.log']` on `diagnostics.share_nous` (and sends nothing
 *    before explicit user consent);
 *  - on a boot failure, BootFailureOverlay exposes "Show recent logs" and renders the
 *    redacted browser logs on separate lines.
 */

import * as fs from 'node:fs'
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { composer, recordWebSockets, send, webappLaunchLink, withWebapp } from './harness'

async function startFailingProvider(): Promise<{ close: () => Promise<void>; url: string }> {
  const server = http.createServer((req, res) => {
    if (req.method === 'GET' && req.url?.startsWith('/v1/models')) {
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ data: [{ id: 'mock-model', object: 'model' }], object: 'list' }))

      return
    }

    res.writeHead(400, { 'Content-Type': 'application/json' })
    res.end(
      JSON.stringify({
        error: { message: 'simulated non-retryable provider error', type: 'invalid_request_error' }
      })
    )
  })

  await new Promise<void>((resolve, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', () => resolve())
  })

  const { port } = server.address() as AddressInfo

  return {
    close: () =>
      new Promise<void>(done => {
        server.closeAllConnections?.()
        server.close(() => done())
      }),
    url: `http://127.0.0.1:${port}`
  }
}

test('Webapp captures redacted browser client logs for getRecentLogs and Send Diagnostics while keeping revealLogs disabled', async () => {
  await withWebapp('browser-client-logs-diag', async (sandbox, provider, browser) => {
    const failingProvider = await startFailingProvider()
    const configPath = path.join(sandbox.hermesHome, 'config.yaml')
    fs.writeFileSync(configPath, fs.readFileSync(configPath, 'utf8').replace(provider.url, failingProvider.url))

    const link = webappLaunchLink(sandbox)
    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })

    try {
      const page = await context.newPage()
      const ws = recordWebSockets(page)

      const capturedUploads: Array<Record<string, unknown>> = []

      await page.routeWebSocket(/\/api\/ws/, route => {
        const server = route.connectToServer()

        route.onMessage(raw => {
          if (typeof raw === 'string') {
            try {
              const frame = JSON.parse(raw) as { id?: string; method?: string; params?: Record<string, unknown> }

              if (frame.method === 'diagnostics.share_nous' && frame.id) {
                capturedUploads.push(frame.params ?? {})
                route.send(
                  JSON.stringify({
                    id: frame.id,
                    result: {
                      expires_at: '2026-12-20T00:00:00Z',
                      ok: true,
                      upload_id: 'e2e-diag-1',
                      view_url: 'https://diagnostics.invalid/view/e2e-diag-1'
                    }
                  })
                )

                return
              }
            } catch {
              // Forward non-JSON frames untouched.
            }
          }

          server.send(raw)
        })

        server.onMessage(raw => {
          route.send(raw)
        })
      })

      await page.goto(link)
      await expect(composer(page)).toBeVisible({ timeout: 60_000 })

      const secrets = {
        apiTicket: 'e2e_api_ticket_secret_9876543210',
        bearer: 'e2e_bearer_secret_9876543210',
        hdr: 'e2e_hdr_session_secret_9876543210',
        rej: 'e2e_rej_secret_9876543210',
        sk: 'sk-proj-e2eSecretKeyValue1234567890'
      }

      const bridgeSnapshot = await page.evaluate(async s => {
        console.warn(`ws warn Authorization: Bearer ${s.bearer} X-Hermes-Session-Token: ${s.hdr}`)
        console.error(`fetch failed GET /api/ws?ticket=${s.apiTicket}&profile=work key=${s.sk}`)

        const rejectionEvent = new Event('unhandledrejection')
        Object.defineProperty(rejectionEvent, 'reason', {
          value: new Error(`promise failed ws_ticket=${s.rej}`)
        })
        window.dispatchEvent(rejectionEvent)

        const desktop = (
          window as Window & {
            hermesDesktop?: {
              getRecentLogs: () => Promise<{ lines: string[]; path: string }>
              revealLogs: () => Promise<{ error?: string; ok: boolean; path: string }>
            }
          }
        ).hermesDesktop!
        const recent = await desktop.getRecentLogs()
        const reveal = await desktop.revealLogs()

        return { recent, reveal }
      }, secrets)

      expect(bridgeSnapshot.reveal.ok).toBe(false)
      expect(bridgeSnapshot.recent.path).toBe('')
      const localJoined = bridgeSnapshot.recent.lines.join('\n')
      expect(localJoined).toContain('[browser warn]')
      expect(localJoined).toContain('[browser error]')
      expect(localJoined).toContain('[browser rejection]')
      expect(localJoined).toContain('/api/ws?[REDACTED]')

      for (const secret of Object.values(secrets)) {
        expect(localJoined).not.toContain(secret)
      }

      // Trigger a real non-retryable failed-turn error card with the Send Diagnostics button.
      await send(page, 'U1-diagfail trigger error card', 'Enter', ws)

      const detailsToggle = page.locator('.aui-error-card-toggle').first()
      await expect(detailsToggle).toBeVisible({ timeout: 30_000 })
      // Wait for the turn's Stop control to settle before opening details, and re-open if a
      // post-turn transcript reconciliation remounts the error card between clicks.
      await expect(page.getByRole('button', { name: /^stop$/i })).toHaveCount(0, { timeout: 30_000 })

      const sendDiagnosticsBtn = page.getByRole('button', { name: /send diagnostics/i })
      const uploadBtn = page.getByRole('button', { name: /^upload$/i })

      await expect(async () => {
        if ((await detailsToggle.getAttribute('aria-expanded')) !== 'true') {
          await detailsToggle.click({ timeout: 5_000 })
        }

        await expect(sendDiagnosticsBtn).toBeVisible({ timeout: 5_000 })
        await sendDiagnosticsBtn.click({ timeout: 5_000 })
        await expect(uploadBtn).toBeVisible({ timeout: 5_000 })
      }).toPass({ timeout: 30_000 })

      // Consent gate: nothing is uploaded before clicking Upload.
      expect(capturedUploads).toHaveLength(0)

      await uploadBtn.click()
      await expect(page.getByText('https://diagnostics.invalid/view/e2e-diag-1')).toBeVisible({ timeout: 30_000 })

      expect(capturedUploads).toHaveLength(1)
      const extraFiles = capturedUploads[0]?.extra_files as Record<string, string> | undefined
      expect(extraFiles).toBeDefined()
      const browserLog = extraFiles?.['browser-client.log'] ?? ''
      expect(browserLog).toContain('[browser warn]')
      expect(browserLog).toContain('[browser error]')
      expect(browserLog).toContain('[browser rejection]')
      expect(browserLog).toContain('/api/ws?[REDACTED]')

      for (const secret of Object.values(secrets)) {
        expect(browserLog).not.toContain(secret)
      }
    } finally {
      await context.close()
      await failingProvider.close()
    }
  })
})

test('Webapp boot failure overlay reveals redacted captured browser logs on separate lines', async () => {
  await withWebapp('browser-client-logs-bootfail', async (sandbox, _provider, browser) => {
    const link = webappLaunchLink(sandbox)
    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })

    try {
      const page = await context.newPage()

      await page.route('**/api/webapp/socket-ticket*', async route => {
        if (route.request().method() !== 'POST') {
          await route.continue()

          return
        }

        await route.fulfill({ body: 'Bad Gateway', contentType: 'text/plain', status: 502 })
      })

      await page.goto(link)
      const dialog = page.getByRole('dialog', { name: /Hermes couldn't start/i })
      await expect(dialog).toBeVisible({ timeout: 60_000 })

      const showLogsBtn = dialog.getByRole('button', { name: /show recent logs/i })
      await expect(showLogsBtn).toBeVisible()
      await showLogsBtn.click()

      const logText = await dialog.locator('[data-selectable-text="true"]').last().innerText()
      expect(logText).toContain('\n')
      expect(logText).toMatch(/\[boot\]|\[browser (?:warn|error)\]/)
      expect(logText).not.toMatch(/ticket=[A-Za-z0-9_-]{12,}/)
    } finally {
      await context.close()
    }
  })
})
