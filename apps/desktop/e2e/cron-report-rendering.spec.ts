import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

import { waitForChatReady } from '../../../tests-js/scripts/desktop-chat-smoke'
import { writeEnvFile, writeMockProviderConfig } from '../../../tests-js/scripts/mock-provider-config'
import { startMockServer } from '../../../tests-js/scripts/mock-server'

import { buildAppEnv, createSandbox, launchDesktop } from './fixtures'
import { expect, test } from './test'

test('scheduled report survives real backend history reopen and new arrival', async ({}, testInfo) => {
  test.setTimeout(240_000)
  const sandbox = createSandbox('cron-rendering')
  const mock = await startMockServer()
  const root = path.resolve(import.meta.dirname, '../../..')
  const python = process.env.HERMES_DESKTOP_PYTHON!
  const env = buildAppEnv(sandbox, { HERMES_DESKTOP_PYTHON: python })
  const evidence = process.env.HERMES_E2E_EVIDENCE || testInfo.outputPath('cron-rendering')
  const baseline = process.env.HERMES_E2E_BASELINE === '1'
  fs.mkdirSync(evidence, { recursive: true })
  writeMockProviderConfig(sandbox.hermesHome, mock.url, undefined, 'display:\n  timestamps: true\n')
  writeEnvFile(sandbox.hermesHome)
  const attachment = path.join(sandbox.hermesHome, 'sample-report.md')
  fs.writeFileSync(attachment, '# Sample report\n\n**Synthetic fixture only.**\n')
  const seed = spawnSync(
    python,
    [
      '-c',
      String.raw`
import os, sys
from pathlib import Path
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from cron.scheduler_delivery import _cron_mirror_message
from gateway.mirror import mirror_to_session
body = "## Daily priorities\n\n**Review the sample release** before the next check-in.\n\n- Confirm the test results.\n- Read the [source notes](https://example.com/source).\n\n| Area | Status |\n| --- | --- |\n| Documentation | Ready |\n| Tests | Review |\n\nMEDIA:" + sys.argv[1]
with open_persistence(profile_scope(home=Path(os.environ['HERMES_HOME']))) as store:
    store.sessions.create(NewSession('cron-rendering-sample', source='desktop', model='e2e-mock', cwd=os.environ['HOME'], profile_name='default'))
    store.sessions.set_title('cron-rendering-sample', 'Scheduled report sample')
assert mirror_to_session('desktop', 'sample', _cron_mirror_message({'name':'Daily sample report'}, body), source_label='cron', role='user', session_id='cron-rendering-sample')
`,
      attachment
    ],
    { cwd: root, env: { ...env, PYTHONPATH: root }, encoding: 'utf8' }
  )
  expect(seed.status, seed.stderr).toBe(0)
  let app: Awaited<ReturnType<typeof launchDesktop>>['app'] | undefined
  try {
    const launched = await launchDesktop(env)
    app = launched.app
    const page = launched.page
    await page.setViewportSize({ width: 1220, height: 900 })
    await waitForChatReady(page, 90_000)
    const welcome = page.getByRole('button', { name: /let.s go|continue to hermes|get started/i })
    if (await welcome.count()) {
      await welcome.first().click()
    }
    const row = page.locator('[data-slot="sidebar"] button').filter({ hasText: 'Scheduled report sample' }).first()
    await row.click({ timeout: 60_000 })
    const report = page.locator('[data-slot="aui_scheduled-report"]').first()
    if (baseline) {
      await expect(page.getByText('[Cron delivery: Daily sample report]', { exact: false }).first()).toBeVisible()
    } else {
      await expect(report.locator('[data-streamdown="strong"]')).toContainText('Review the sample release')
      await expect(report.getByText('sample-report.md', { exact: true })).toBeVisible()
      await expect(report.locator('table')).toBeVisible()
    }
    fs.writeFileSync(
      path.join(evidence, 'version.json'),
      JSON.stringify(await page.evaluate(() => (window as any).hermesDesktop.getVersion()), null, 2)
    )
    await page.screenshot({ path: path.join(evidence, 'report.png'), fullPage: true })
    await page.reload()
    await row.click({ timeout: 60_000 })
    if (!baseline) {
      await expect(report.locator('[data-streamdown="strong"]')).toContainText('Review the sample release')
      await expect(report.getByText('sample-report.md', { exact: true })).toBeVisible()
    }
    await page.screenshot({ path: path.join(evidence, 'reopened.png'), fullPage: true })
    const arrival = spawnSync(
      python,
      [
        '-c',
        String.raw`
from cron.scheduler_delivery import _cron_mirror_message
from gateway.mirror import mirror_to_session
assert mirror_to_session('desktop', 'sample', _cron_mirror_message({'name':'New scheduled delivery'}, '## Latest update\n\n**Fresh report arrived**'), source_label='cron', role='user', session_id='cron-rendering-sample')
`
      ],
      { cwd: root, env: { ...env, PYTHONPATH: root }, encoding: 'utf8' }
    )
    expect(arrival.status, arrival.stderr).toBe(0)
    if (!baseline) {
      await expect(
        page
          .locator('[data-slot="aui_scheduled-report"] [data-streamdown="strong"]')
          .filter({ hasText: 'Fresh report arrived' })
      ).toBeVisible({ timeout: 60_000 })
      await page.screenshot({ path: path.join(evidence, 'new-arrival.png'), fullPage: true })
      await report.getByRole('button', { name: 'Open preview', exact: true }).click()
      await expect(page.getByText('Synthetic fixture only.', { exact: true })).toBeVisible()
      await page.screenshot({ path: path.join(evidence, 'attachment-preview.png'), fullPage: true })
    }
  } finally {
    if (app) {
      await app.close().catch(() => undefined)
    }
    await mock.close()
    sandbox.cleanup()
  }
})
