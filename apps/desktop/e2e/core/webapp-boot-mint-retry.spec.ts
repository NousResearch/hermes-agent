/**
 * Real-build Webapp proof of ticket-mint boot retries and recovery overlay actions:
 *  - transient 502 responses on `POST /api/webapp/socket-ticket?socket=gateway` recover
 *    automatically without surfacing the boot-failure overlay;
 *  - 401 fails fast without looping;
 *  - exhausted 502 retries surface only Webapp-valid recovery actions (no Gateway settings or
 *    Use local gateway), and Retry restarts boot in place without reloading the document.
 */

import { expect, test } from '@playwright/test'

import { composer, recordWebSockets, webappLaunchLink, withWebapp } from './harness'

test('Webapp retries transient 502 ticket-mint failures and reaches ready without showing the failure overlay', async () => {
  await withWebapp('webapp-mint-502', async (sandbox, _provider, browser) => {
    const link = webappLaunchLink(sandbox)
    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })
    const page = await context.newPage()
    const ws = recordWebSockets(page)

    await page.addInitScript(() => {
      const win = window as Window & { __sawBootFailureDialog?: boolean }
      win.__sawBootFailureDialog = false

      const check = () => {
        for (const dialog of document.querySelectorAll('[role="dialog"]')) {
          if (/Hermes couldn't start/i.test(dialog.textContent || '')) {
            win.__sawBootFailureDialog = true
          }
        }
      }

      const observer = new MutationObserver(check)
      document.addEventListener(
        'DOMContentLoaded',
        () => {
          check()
          observer.observe(document.documentElement, { childList: true, subtree: true })
        },
        { once: true }
      )
    })

    let mintCalls = 0

    await page.route('**/api/webapp/socket-ticket*', async route => {
      if (route.request().method() !== 'POST') {
        await route.continue()

        return
      }

      mintCalls += 1

      if (mintCalls <= 2) {
        await route.fulfill({ body: 'Bad Gateway', contentType: 'text/plain', status: 502 })

        return
      }

      await route.continue()
    })

    await page.goto(link)
    await expect
      .poll(() => ws.sockets.some(socket => socket.url.includes('/api/ws?native_dial=browser') && !socket.closed), {
        timeout: 60_000
      })
      .toBe(true)
    await expect(composer(page)).toBeVisible({ timeout: 60_000 })

    expect(mintCalls).toBe(3)
    expect(
      await page.evaluate(() => (window as Window & { __sawBootFailureDialog?: boolean }).__sawBootFailureDialog)
    ).toBe(false)

    const status = await page.evaluate(async () => {
      const desktop = (window as Window & { hermesDesktop?: { api: (req: { path: string }) => Promise<unknown> } })
        .hermesDesktop

      return desktop ? desktop.api({ path: '/api/status' }) : null
    })

    expect(status).toBeTruthy()
  })
})

test('Webapp fails fast on 401 ticket-mint rejection without looping', async () => {
  await withWebapp('webapp-mint-401', async (sandbox, _provider, browser) => {
    const link = webappLaunchLink(sandbox)
    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })
    const page = await context.newPage()

    let mintCalls = 0

    await page.route('**/api/webapp/socket-ticket*', async route => {
      if (route.request().method() !== 'POST') {
        await route.continue()

        return
      }

      mintCalls += 1
      await route.fulfill({ body: 'Unauthorized', contentType: 'text/plain', status: 401 })
    })

    await page.goto(link)
    await expect(page.getByRole('heading', { name: 'Sign in to Hermes' })).toBeVisible({ timeout: 30_000 })
    await page.waitForTimeout(2_500)
    expect(mintCalls).toBe(1)
  })
})

test('Webapp recovery overlay hides native-only actions after retry exhaustion and retries boot in place', async () => {
  await withWebapp('webapp-mint-exhaust', async (sandbox, _provider, browser) => {
    const link = webappLaunchLink(sandbox)
    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })
    const page = await context.newPage()
    const ws = recordWebSockets(page)

    let mintCalls = 0
    let failMints = true

    await page.route('**/api/webapp/socket-ticket*', async route => {
      if (route.request().method() !== 'POST') {
        await route.continue()

        return
      }

      mintCalls += 1

      if (failMints) {
        await route.fulfill({ body: 'Bad Gateway', contentType: 'text/plain', status: 502 })

        return
      }

      await route.continue()
    })

    await page.goto(link)

    const dialog = page.getByRole('dialog', { name: /Hermes couldn't start/i })
    await expect(dialog).toBeVisible({ timeout: 60_000 })
    expect(mintCalls).toBe(6)
    await expect(dialog.getByRole('button', { name: /retry/i })).toBeVisible()
    await expect(dialog.getByRole('button', { name: /gateway settings/i })).toHaveCount(0)
    await expect(dialog.getByRole('button', { name: /use local gateway/i })).toHaveCount(0)

    await page.evaluate(() => {
      ;(window as Window & { __sameDocumentSentinel?: string }).__sameDocumentSentinel = 'alive'
    })

    failMints = false
    await dialog.getByRole('button', { name: /retry/i }).click()

    await expect
      .poll(() => ws.sockets.some(socket => socket.url.includes('/api/ws?native_dial=browser') && !socket.closed), {
        timeout: 60_000
      })
      .toBe(true)
    await expect(composer(page)).toBeVisible({ timeout: 60_000 })
    expect(mintCalls).toBe(7)
    expect(
      await page.evaluate(() => (window as Window & { __sameDocumentSentinel?: string }).__sameDocumentSentinel)
    ).toBe('alive')
  })
})
