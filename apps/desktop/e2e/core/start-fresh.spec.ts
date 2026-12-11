import { spawnSync } from 'node:child_process'
import * as path from 'node:path'
import { DatabaseSync } from 'node:sqlite'

import { expect, type Page, test } from '@playwright/test'

import {
  composer,
  coreAppEnv,
  createCoreSandbox,
  currentSessionId,
  launchCoreApp,
  recordWebSockets,
  send,
  stopSandboxGateway,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'

async function api(page: Page, pathname: string, method = 'GET', body?: unknown): Promise<any> {
  return page.evaluate(
    async ({ pathname, method, body }) => (window as any).hermesDesktop.api({ path: pathname, method, body }),
    { pathname, method, body }
  )
}

for (const pinned of [false, true]) {
  test(`start fresh retains the ${pinned ? 'pinned' : 'unpinned'} named place across reload and cold restart`, async () => {
    test.setTimeout(300_000)
    const provider = await startScriptedProvider()
    const box = createCoreSandbox(`start-fresh-${pinned}`)
    writeProviderHome(box.hermesHome, provider.url)
    const seeded = spawnSync(
      process.env.HERMES_E2E_PYTHON!,
      [
        '-c',
        "from pathlib import Path; from hermes_cli import projects_db; import os; c=projects_db.connect_closing(Path(os.environ['HERMES_HOME'])/'projects.db'); db=c.__enter__(); print(projects_db.create_project(db,name='Fresh project')); c.__exit__(None,None,None)"
      ],
      { cwd: path.resolve(process.cwd(), '../..'), env: coreAppEnv(box), encoding: 'utf8' }
    )
    expect(seeded.status, seeded.stderr).toBe(0)
    const project = seeded.stdout.trim()
    provider.script('U0-sibling', [{ text: ['Sibling reply.'] }])
    provider.script('U1-oldmarker', [{ text: ['Old reply.'] }])
    provider.script('U2-newmarker', [{ text: ['Fresh reply.'] }])
    let { app, page } = await launchCoreApp(coreAppEnv(box))
    const wire = recordWebSockets(page)
    try {
      await waitForInteractive(app, page)
      await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal')
      await send(page, 'U0-sibling')
      await expect(page.getByText('Sibling reply.', { exact: true })).toBeVisible()
      const siblingId = await currentSessionId(page)
      await send(page, '/title Sibling untouched')
      await expect.poll(async () => (await api(page, `/api/sessions/${siblingId}`)).title).toBe('Sibling untouched')
      const siblingBefore = await api(page, `/api/sessions/${siblingId}`)
      await send(page, '/new')
      await expect(page.getByText('U0-sibling', { exact: true })).toHaveCount(0)
      await send(page, 'U1-oldmarker')
      await expect(page.getByText('Old reply.', { exact: true })).toBeVisible()
      const owner = await currentSessionId(page)
      expect(owner).toBeTruthy()
      await send(page, '/title Fresh place')
      await expect.poll(async () => (await api(page, `/api/sessions/${owner}`)).title).toBe('Fresh place')
      const before = await api(page, `/api/sessions/${owner}`)
      await api(page, `/api/sessions/${owner}`, 'PATCH', {
        pinned,
        project_membership: { state: 'assigned', project_id: project },
        request_id: 'fixture-pin',
        expected_revision: before.runtime_revision
      })
      await page.reload()
      await waitForInteractive(app, page)
      await page.getByRole('button', { name: /^Fresh project \d+$/ }).click()
      const tabsBefore = await page.locator('[data-slot="pane-tab"]').count()
      await composer(page).fill('/clear-session')
      await page.getByRole('button', { name: 'Send', exact: true }).click()
      await expect(page.getByText('Started a fresh conversation here.', { exact: true })).toBeVisible()
      await expect(page.getByRole('dialog')).toHaveCount(0)
      await expect(page.getByText('U1-oldmarker', { exact: true })).toHaveCount(0)
      await expect(page.locator('[data-slot="pane-tab"]')).toHaveCount(tabsBefore)
      await expect(page.locator('[data-slot="pane-tab"]').filter({ hasText: 'Fresh place' })).toHaveCount(1)
      const list = async () => {
        const result = await api(page, '/api/profiles/sessions/sidebar?recents_profile=default')
        return JSON.stringify(result)
      }
      await expect.poll(list).toContain('Fresh place')
      await expect(
        page
          .locator('[data-slot="session-title"]')
          .filter({ hasText: /^Fresh place$/ })
          .first()
      ).toBeVisible()
      const db = new DatabaseSync(path.join(box.hermesHome, 'state.db'), { readOnly: true })
      const target = db.prepare('SELECT * FROM sessions WHERE title=?').get('Fresh place') as any
      expect(target.id).not.toBe(owner)
      expect(Boolean(target.pinned)).toBe(pinned)
      expect(target.model).toBe(before.model)
      expect(target.project_id).toBe(project)
      expect([owner, target.id]).toContain(await currentSessionId(page))
      const reset = wire.sent.find(frame => frame.method === 'session.mutate' && frame.params.payload?.preserve_place)
      expect(reset?.params.session_id).toBe(owner)
      expect(db.prepare('SELECT count(*) AS n FROM sessions').get()).toEqual({ n: 3 })
      expect(target.message_count).toBe(0)
      expect((db.prepare('SELECT count(*) AS n FROM messages WHERE session_id=?').get(owner) as any).n).toBeGreaterThan(
        0
      )
      db.close()
      await page.reload()
      await waitForInteractive(app, page)
      await expect.poll(list).toContain('Fresh place')
      await expect(
        page
          .locator('[data-slot="session-title"]')
          .filter({ hasText: /^Fresh place$/ })
          .first()
      ).toBeVisible()
      await expect(page.getByText('U1-oldmarker', { exact: true })).toHaveCount(0)
      await app.close()
      stopSandboxGateway(box)
      ;({ app, page } = await launchCoreApp(coreAppEnv(box)))
      await waitForInteractive(app, page)
      await expect.poll(list).toContain('Fresh place')
      await expect(
        page
          .locator('[data-slot="session-title"]')
          .filter({ hasText: /^Fresh place$/ })
          .first()
      ).toBeVisible()
      await expect(page.getByText('U1-oldmarker', { exact: true })).toHaveCount(0)
      expect(await api(page, `/api/sessions/${siblingId}`)).toEqual(siblingBefore)
      await send(page, 'U2-newmarker')
      await expect(page.getByText('Fresh reply.', { exact: true })).toBeVisible()
      const calls = provider.completions.filter(c => c.marker === 'U2-newmarker')
      expect(calls.length).toBeGreaterThan(0)
      expect(JSON.stringify(calls.map(c => c.body))).not.toContain('U1-oldmarker')
    } finally {
      await test.info().attach('session-events', {
        body: JSON.stringify(wire.events.filter(e => e.type === 'session.updated')),
        contentType: 'application/json'
      })
      await app.close().catch(() => undefined)
      await provider.close()
      box.cleanup()
    }
  })
}
