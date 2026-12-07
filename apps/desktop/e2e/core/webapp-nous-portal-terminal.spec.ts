import { expect, type Page, test } from '@playwright/test'

import { composer, webappLaunchLink, withWebapp } from './harness'

async function postSocketTicket(page: Page, socket: string): Promise<number> {
  return page.evaluate(async name => {
    const base = (window as unknown as { __HERMES_BASE_PATH__?: string }).__HERMES_BASE_PATH__ ?? ''
    const key = `hermes.webapp.session.v1:${JSON.stringify([window.location.origin, base])}`
    const token = window.sessionStorage.getItem(key) ?? ''
    const res = await fetch(`${base}/api/webapp/socket-ticket?socket=${encodeURIComponent(name)}`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
      method: 'POST'
    })

    return res.status
  }, socket)
}

test('Nous Portal (HERMES_HOSTING=nous_cloud) disables host-terminal backend and hides every terminal UI surface', async () => {
  await withWebapp('nous-portal-no-terminal', async (sandbox, _provider, browser) => {
    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })

    try {
      const page = await context.newPage()
      const hostTerminalSockets: string[] = []
      page.on('websocket', sock => {
        if (sock.url().includes('/api/host-terminal')) {
          hostTerminalSockets.push(sock.url())
        }
      })

      await page.goto(webappLaunchLink(sandbox, undefined, { HERMES_HOSTING: 'nous_cloud' }))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      const hostTerminalFlag = await page.evaluate(
        () => (window as unknown as { __HERMES_HOST_TERMINAL__?: boolean }).__HERMES_HOST_TERMINAL__
      )
      expect(hostTerminalFlag).toBe(false)

      // Backend refuses host-terminal tickets while continuing to mint gateway tickets.
      expect(await postSocketTicket(page, 'host-terminal')).toBe(404)
      expect(await postSocketTicket(page, 'gateway')).toBe(200)

      // Statusbar terminal button is absent.
      await expect(page.locator('button[title="Show terminal"], button[title="Hide terminal"]')).toHaveCount(0)

      // Ctrl+Backquote does not mount or reveal a terminal.
      await page.mouse.click(640, 200)
      await page.keyboard.press('Control+Backquote')
      await page.waitForTimeout(300)
      await expect(page.locator('[data-persistent-terminal]')).toHaveCount(0)
      await expect(page.locator('[data-terminal]')).toHaveCount(0)

      // Command Palette (Ctrl+K) omits "Toggle terminal".
      await page.keyboard.press('Control+k')
      const paletteInput = page.locator('input[placeholder*="command" i], [cmdk-input]').first()
      await expect(paletteInput).toBeVisible({ timeout: 5_000 })
      await paletteInput.fill('Toggle terminal')
      await page.waitForTimeout(200)
      await expect(page.getByText('Toggle terminal', { exact: true })).toHaveCount(0)
      await page.keyboard.press('Escape')

      // Open the redesigned right panel (Ctrl+J) and verify "+" menu omits Terminal while keeping Files.
      await page.mouse.click(640, 200)
      await page.keyboard.press('Control+j')
      const addToolBtn = page.getByRole('button', { name: 'Open in this panel' }).first()
      await expect(addToolBtn).toBeVisible({ timeout: 5_000 })
      await addToolBtn.click()
      await expect(page.getByRole('menuitem', { name: 'Files' })).toBeVisible({ timeout: 5_000 })
      await expect(page.getByRole('menuitem', { name: 'Terminal' })).toHaveCount(0)
      await page.keyboard.press('Escape')

      // Direct bridge call fails locally without dialing /api/host-terminal.
      const bridgeError = await page.evaluate(async () => {
        const win = window as unknown as {
          hermesDesktop?: { terminal: { start: (opts: { cols: number; rows: number }) => Promise<unknown> } }
        }

        try {
          await win.hermesDesktop?.terminal.start({ cols: 80, rows: 24 })

          return null
        } catch (error) {
          return error instanceof Error ? error.message : String(error)
        }
      })
      expect(bridgeError).toContain('Host terminal is disabled on Nous Portal')
      expect(hostTerminalSockets).toEqual([])
    } finally {
      await context.close()
    }
  })
})

test('Self-hosted Webapp (without HERMES_HOSTING=nous_cloud) keeps host-terminal ticket and Ctrl+Backquote working', async () => {
  await withWebapp('self-hosted-terminal-control', async (sandbox, _provider, browser) => {
    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })

    try {
      const page = await context.newPage()
      const hostTerminalSockets: string[] = []
      page.on('websocket', sock => {
        if (sock.url().includes('/api/host-terminal')) {
          hostTerminalSockets.push(sock.url())
        }
      })

      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      const hostTerminalFlag = await page.evaluate(
        () => (window as unknown as { __HERMES_HOST_TERMINAL__?: boolean }).__HERMES_HOST_TERMINAL__
      )
      expect(hostTerminalFlag).toBeUndefined()
      expect(await postSocketTicket(page, 'host-terminal')).toBe(200)

      await page.mouse.click(640, 200)
      await page.keyboard.press('Control+Backquote')

      await expect(page.locator('[data-persistent-terminal]')).toHaveCSS('visibility', 'visible', { timeout: 15_000 })
      await expect.poll(() => hostTerminalSockets.length, { timeout: 15_000 }).toBeGreaterThan(0)
    } finally {
      await context.close()
    }
  })
})
