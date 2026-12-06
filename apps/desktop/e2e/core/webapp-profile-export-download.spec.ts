import * as fs from 'node:fs'
import * as path from 'node:path'
import * as zlib from 'node:zlib'

import { expect, test } from '@playwright/test'

import { webappLaunchLink, withWebapp, writeProviderHome } from './harness'

const SYNTHETIC_SECRET = 'sk-proj-synthetic-e2e-secret-do-not-export-1234567890'
const ANALYST_SOUL = 'Focused analyst profile for browser archive export.\n'

function parseTarGzMembers(gzBytes: Buffer): Map<string, Buffer> {
  const tar = zlib.gunzipSync(gzBytes)
  const members = new Map<string, Buffer>()
  let offset = 0

  while (offset + 512 <= tar.length) {
    const header = tar.subarray(offset, offset + 512)

    if (header.every(byte => byte === 0)) {
      break
    }

    const rawName = header.subarray(0, 100).toString('utf8').replace(/\0.*$/, '')
    const rawPrefix = header.subarray(345, 500).toString('utf8').replace(/\0.*$/, '')
    const name = rawPrefix ? `${rawPrefix}/${rawName}` : rawName
    const sizeText = header.subarray(124, 136).toString('ascii').replace(/\0.*$/, '').trim()
    const size = sizeText ? Number.parseInt(sizeText, 8) : 0
    const typeFlag = header[156]
    const bodyStart = offset + 512

    if (typeFlag === 0 || typeFlag === 48) {
      members.set(name, Buffer.from(tar.subarray(bodyStart, bodyStart + size)))
    }

    offset = bodyStart + Math.ceil(size / 512) * 512
  }

  return members
}

test('browser Webapp exports a profile as a scrubbed tar.gz download and falls back cleanly on older gateways', async () => {
  await withWebapp('profile-export-download', async (sandbox, provider, browser) => {
    const analystHome = path.join(sandbox.hermesHome, 'profiles', 'analyst')
    writeProviderHome(analystHome, provider.url)
    fs.writeFileSync(path.join(sandbox.hermesHome, 'SOUL.md'), 'General helper.\n')
    fs.writeFileSync(path.join(analystHome, 'SOUL.md'), ANALYST_SOUL)
    fs.writeFileSync(path.join(analystHome, '.env'), `OPENAI_API_KEY=${SYNTHETIC_SECRET}\n`)

    const context = await browser.newContext({
      acceptDownloads: true,
      reducedMotion: 'reduce',
      viewport: { width: 1280, height: 860 }
    })

    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))

      const nav = page.getByRole('navigation', { name: 'Hermes', exact: true })
      const agentsButton = nav.getByRole('button', { name: 'Agents', exact: true })
      await expect(agentsButton).toBeVisible({ timeout: 120_000 })
      await agentsButton.click()

      const analystRow = page.getByRole('button', { name: /^analyst ·/ })
      await expect(analystRow).toBeVisible({ timeout: 30_000 })
      await analystRow.click()
      await expect(page.getByRole('heading', { name: 'analyst', exact: true })).toBeVisible()

      const actionsButton = page.getByRole('button', { name: 'Agent actions', exact: true })
      await actionsButton.click()
      const exportItem = page.getByRole('menuitem', { name: /^Export (?:agent|profile)/ })
      await expect(exportItem).toBeVisible()

      const [download] = await Promise.all([page.waitForEvent('download', { timeout: 30_000 }), exportItem.click()])
      expect(download.suggestedFilename()).toBe('analyst.tar.gz')

      const downloadedPath = path.join(sandbox.root, 'downloaded-analyst.tar.gz')
      await download.saveAs(downloadedPath)
      const gzBytes = fs.readFileSync(downloadedPath)
      expect(gzBytes.length).toBeGreaterThan(0)

      const members = parseTarGzMembers(gzBytes)
      expect(members.get('analyst/SOUL.md')?.toString('utf8')).toBe(ANALYST_SOUL)
      expect(members.has('analyst/.env')).toBe(false)
      expect(gzBytes.includes(Buffer.from(SYNTHETIC_SECRET))).toBe(false)

      const overlayRaw = members.get('analyst/desktop.json')?.toString('utf8')
      expect(overlayRaw).toBeDefined()
      const overlay = JSON.parse(overlayRaw!) as { version?: number }
      expect(overlay.version).toBe(1)

      for (const content of members.values()) {
        expect(content.includes(Buffer.from(SYNTHETIC_SECRET))).toBe(false)
      }

      const notifications = page.locator(
        '[role="region"][aria-label="Notifications"] [role="alert"], [role="region"][aria-label="Notifications"] [role="status"]'
      )
      await expect(notifications.filter({ hasText: 'analyst.tar.gz' })).toBeVisible({ timeout: 15_000 })

      // Simulate an older gateway that predates POST /api/profiles/{name}/export/download.
      let unexpectedDownloads = 0
      page.on('download', () => {
        unexpectedDownloads += 1
      })
      await page.route('**/api/profiles/*/export/download', route =>
        route.fulfill({
          body: JSON.stringify({ detail: 'Method Not Allowed' }),
          contentType: 'application/json',
          status: 405
        })
      )

      await actionsButton.click()
      await expect(exportItem).toBeVisible()
      await exportItem.click()

      await expect(notifications.filter({ hasText: 'hermes profile export analyst' })).toBeVisible({
        timeout: 15_000
      })
      expect(unexpectedDownloads).toBe(0)
    } finally {
      await context.close()
    }
  })
})
