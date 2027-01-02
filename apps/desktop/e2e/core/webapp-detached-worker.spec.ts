/** A CLI worker outlives its gateway. Only the model and the missing boot witness are fixtures. */
import { spawn } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'
import { DatabaseSync } from 'node:sqlite'

import { expect, test } from '@playwright/test'

import {
  backendProcesses,
  composer,
  coreAppEnv,
  type CoreSandbox,
  currentSessionId,
  recordWebSockets,
  REPO_ROOT,
  send,
  webappLaunchLink,
  withWebapp
} from './harness'
import { gate } from './provider'

function crashGateway(sandbox: CoreSandbox) {
  const gateways = backendProcesses(sandbox)
  expect(gateways).toHaveLength(1)
  process.kill(gateways[0].pid, 'SIGKILL')
}

const record = 'gateway.detached_worker.v1.*'
const hold = 'gateway.detached_worker_hold.v1.*'

function readHold(db: DatabaseSync) {
  return db.prepare(`SELECT json_extract(value, '$.target_session_id') AS id,
    json_extract(value, '$.first_detected_at') AS detected,
    json_extract(value, '$.check_deadline_at') AS deadline FROM state_meta WHERE key GLOB ?`).get(hold)
}

test('an unverified worker stays paused across reload and owner restart until it can reconnect', async () => {
  test.setTimeout(240_000)
  await withWebapp('worker-hold', async (sandbox, provider, browser) => {
    const config = path.join(sandbox.hermesHome, 'config.yaml')
    const original = fs.readFileSync(config, 'utf8')
    fs.appendFileSync(config, '\ngateway:\n  managed_workers: true\n  detached_workers: true\n')
    const release = gate()
    provider.script('U1-report', [{ text: ['Working ', 'on the report. Done.'], holdAfterFirstChunk: release }])
    webappLaunchLink(sandbox)
    const db = new DatabaseSync(path.join(sandbox.hermesHome, 'state.db'))
    try {
      // Only a CLI session using a custom endpoint opts in to managed turns.
      const cli = spawn(process.env.HERMES_E2E_PYTHON || 'python3', [
        '-m', 'hermes_cli.main', 'chat', '--in', sandbox.home, '--cli', '--source', 'cli', '--provider', 'custom',
        '--base-url', `${provider.url}/v1`, '--model', 'mock-model', '-Q', '-q', 'U1-report Prepare the report'
      ], { cwd: REPO_ROOT, env: coreAppEnv(sandbox, { OPENAI_API_KEY: 'core-e2e-key' }), stdio: 'ignore' })
      await Promise.race([
        provider.streamStarted('U1-report'),
        new Promise((_, reject) => cli.once('exit', code => reject(new Error(`CLI exited before streaming: ${code}`))))
      ])
      const boot = db.prepare("SELECT json_extract(value, '$.boot_id') AS id FROM state_meta WHERE key GLOB ?").get(record)
      expect(boot?.id, 'the sandbox has a detachable worker').toBeTruthy()
      crashGateway(sandbox)
      // Model an unreadable boot identity, without replacing the worker, its PID or its birth witness.
      expect(db.prepare("UPDATE state_meta SET value=json_set(value, '$.boot_id', NULL) WHERE key GLOB ?").run(record).changes).toBe(1)
      fs.writeFileSync(config, original)
      const page = await browser.newPage()
      const ws = recordWebSockets(page)
      await page.goto(webappLaunchLink(sandbox))
      const paused = readHold(db)!
      expect(Number(paused.deadline) - Number(paused.detected)).toBe(30)
      await expect(composer(page)).toBeVisible()
      await page.evaluate(id => { window.location.hash = `#/${id}` }, String(paused.id))
      await expect.poll(() => currentSessionId(page)).toBe(paused.id)
      const checking = page.getByRole('progressbar', { name: 'Checking the previous run' })
      await expect(checking).toBeVisible({ timeout: 15_000 })
      const beforeReload = Number(await checking.getAttribute('value'))
      await expect(page.getByRole('button', { name: /discard|retry|check again/i })).toHaveCount(0)
      await page.reload()
      await expect(checking).toBeVisible()
      expect(Number(await checking.getAttribute('value'))).toBeGreaterThanOrEqual(beforeReload)
      expect(readHold(db)).toEqual(paused)
      const check = page.getByRole('button', { name: 'Check again', exact: true })
      await expect(check).toBeVisible({ timeout: 35_000 })
      await expect(page.getByText('Turn lost during restart')).toHaveCount(0)
      await expect(page.getByRole('button', { name: /discard|retry/i })).toHaveCount(0)
      await check.click()
      await expect(page.getByText('Still paused. The previous run may still be working.')).toBeVisible()
      expect(readHold(db)).toEqual(paused)
      await page.getByRole('button', { name: 'Inspect progress' }).click()
      await expect(page.getByRole('dialog')).toContainText('Prepare the report')
      await page.keyboard.press('Escape')
      await page.getByRole('button', { name: 'Leave paused' }).click()
      await expect(page.getByRole('button', { name: /Chat paused.*Expand/ })).toBeVisible()
      await expect(check).toHaveCount(0)
      expect(readHold(db)).toEqual(paused)
      await page.close()
      crashGateway(sandbox)
      const reopened = await browser.newPage()
      const resumed = recordWebSockets(reopened)
      await reopened.goto(webappLaunchLink(sandbox))
      await expect(composer(reopened)).toBeVisible()
      // Boot may restore the last viewed chat. Leave it deliberately, rather than
      // racing that restore by typing into the first composer that paints.
      await reopened.evaluate(id => { window.location.hash = `#/${id}` }, String(paused.id))
      await expect(reopened.getByRole('button', { name: 'Check again' })).toBeVisible()
      await reopened.getByRole('button', { name: 'New chat', exact: true }).click()
      await expect.poll(() => currentSessionId(reopened)).not.toBe(paused.id)
      provider.script('U2-other', [{ text: ['This chat works.'] }])
      await send(reopened, 'U2-other Check another chat', 'Enter', resumed)
      await expect(reopened.getByText('This chat works.')).toBeVisible()
      expect(await currentSessionId(reopened)).not.toBe(paused.id)
      await reopened.evaluate(id => { window.location.hash = `#/${id}` }, String(paused.id))
      await expect(reopened.getByRole('button', { name: 'Check again' })).toBeVisible()
      expect(readHold(db)).toEqual(paused)
      db.prepare("UPDATE state_meta SET value=json_set(value, '$.boot_id', ?) WHERE key GLOB ?").run(boot!.id, hold)
      await reopened.getByRole('button', { name: 'Check again' }).click()
      await expect.poll(() => readHold(db)).toBeUndefined()
      await expect(reopened.getByRole('button', { name: 'Check again' })).toHaveCount(0)
      release.open()
      await expect(reopened.locator('[data-slot="aui_thread-viewport"]')).toContainText('on the report. Done.')
      expect(provider.completions.filter(c => c.marker === 'U1-report')).toHaveLength(1)
      expect([...ws.sent, ...resumed.sent].some(frame => frame.method === 'prompt.resolve_unknown')).toBe(false)
    } finally {
      release.open()
      db.close()
    }
  })
})
