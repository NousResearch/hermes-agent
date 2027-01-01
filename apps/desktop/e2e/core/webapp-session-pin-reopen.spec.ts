import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'

import { expect, type Page, test } from '@playwright/test'

import { composer, send, storedSessionForMarker, webappLaunchLink, withWebapp } from './harness'

const pinnedRow = (page: Page) => page.locator('[data-slot="pinned-section"] .portal-session-row')

test('reopening with a pre-flag sidebar snapshot keeps a chat unpinned by another client', async () => {
  await withWebapp('session-pin-reopen', async (sandbox, provider, browser) => {
    const original = await browser.newContext()
    const page = await original.newPage()
    const marker = 'U1-pins'
    provider.script(marker, [{ text: ['Travel notes saved'] }])
    const sidebar = page.waitForResponse(
      response => new URL(response.url()).pathname === '/api/profiles/sessions/sidebar'
    )
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible()
    const { pathname, search } = new URL((await sidebar).url())
    await send(page, `${marker} Save my travel notes`)
    await expect(page.locator('[data-slot="aui_thread-viewport"]')).toContainText('Travel notes saved')
    const id = storedSessionForMarker(sandbox, 'default', marker)
    if (!id) {
      throw new Error('Missing persisted chat')
    }

    const db = new DatabaseSync(join(sandbox.hermesHome, 'state.db'), { readOnly: true })
    const pinned = () => db.prepare('SELECT pinned FROM sessions WHERE id = ?').get(id)?.pinned
    // The gateway caches sidebar reads independently of the SQLite commit.
    // Reopen only once the next client can actually see the other client's edit.
    const sidebarPin = (client: Page) =>
      client.evaluate(
        async ({ id, path }) => {
          const { recents } = await (window as any).hermesDesktop.api({ path })

          return recents.sessions.find((row: { id: string }) => row.id === id)?.pinned
        },
        { id, path: pathname + search }
      )

    try {
      await page.locator('.portal-session-row[aria-current="page"]').click({ button: 'right' })
      await page.getByRole('menuitem', { name: 'Pin', exact: true }).click()
      await expect(pinnedRow(page)).toBeVisible()
      await expect.poll(pinned).toBe(1)
      await expect.poll(() => sidebarPin(page)).toBe(true)
      // Model an older snapshot, keeping the actual session, scoped pins and all other metadata.
      const cached = async () => {
        const saved = await original.storageState()
        const storage = saved.origins.flatMap(origin => origin.localStorage)
        const pins = storage.find(entry => entry.name.startsWith('hermes.desktop.pinnedSessions.remote.'))
        if (!pins || !JSON.parse(pins.value).includes(id)) {
          return null
        }

        let found = false
        for (const entry of storage) {
          if (!entry.name.startsWith('hermes.desktop.sidebar.snapshot.v1.') || entry.name.endsWith('.index')) {
            continue
          }

          const snapshot = JSON.parse(entry.value)
          for (const row of snapshot.rows) {
            if (row.id === id) {
              delete row.pinned
              found = true
            }
          }
          entry.value = JSON.stringify(snapshot)
        }

        return found ? saved : null
      }
      await expect.poll(async () => Boolean(await cached())).toBe(true)
      await page.close()
      const saved = await cached()
      if (!saved) {
        throw new Error('Expected both the stored pin and the sidebar row')
      }

      const other = await browser.newPage()
      await other.goto(webappLaunchLink(sandbox))
      await pinnedRow(other).click({ button: 'right' })
      await other.getByRole('menuitem', { name: 'Unpin', exact: true }).click()
      await expect.poll(pinned).toBe(0)
      await expect.poll(() => sidebarPin(other)).toBe(false)
      await other.close()

      const reopened = await browser.newPage({ storageState: saved })
      const writes: boolean[] = []
      reopened.on('request', request => {
        if (request.method() === 'PATCH' && new URL(request.url()).pathname === `/api/sessions/${id}`) {
          const { pinned } = request.postDataJSON()

          if (typeof pinned === 'boolean') {
            writes.push(pinned)
          }
        }
      })
      const live = reopened.waitForResponse(response => new URL(response.url()).pathname === pathname)
      await reopened.goto(webappLaunchLink(sandbox))
      const { recents } = await (await live).json()
      expect(recents.sessions.find((row: { id: string }) => row.id === id)?.pinned).toBe(false)
      await expect(composer(reopened)).toBeVisible()
      expect(writes).toEqual([])
      await expect(
        reopened.locator('.portal-agent-sessions .portal-session-row').filter({ hasText: marker })
      ).toBeVisible()
      await expect(pinnedRow(reopened)).toHaveCount(0)
      expect(writes).toEqual([])
      expect(pinned()).toBe(0)
    } finally {
      db.close()
      await original.close()
    }
  })
})
