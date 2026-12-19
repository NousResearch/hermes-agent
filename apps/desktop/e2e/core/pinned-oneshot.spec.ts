import { execFile } from 'node:child_process'
import { DatabaseSync } from 'node:sqlite'
import { promisify } from 'node:util'

import { expect, type Page, test } from '@playwright/test'

import {
  coreAppEnv,
  createCoreSandbox,
  currentSessionId,
  hermesCli,
  launchCoreApp,
  renderedTranscript,
  REPO_ROOT,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'
import { messageRows, sessionRows } from './remote-helpers'

const execFileAsync = promisify(execFile)

function row(page: Page, id: string, pinned = false) {
  // Portal keys are JSON tuples [connection, profile, id], not bare stored IDs.
  const scope = pinned ? page.getByRole('region', { name: 'Pinned' }) : page
  return scope.locator(`[data-session-key$=',"default",${JSON.stringify(id)}]']`).filter({ visible: true })
}

async function openHistory(page: Page, id: string, marker: string) {
  await row(page, id).click()
  await expect.poll(() => currentSessionId(page)).toBe(id)
  // The rendered bubble includes its display clock alongside the message.
  await expect.poll(async () => {
    const { bubbles } = await renderedTranscript(page)

    return bubbles.filter(b => b.role === 'user').map(b => b.text.replace(/\s+\d{1,2}:\d{2}(?:\s+[AP]M)?$/i, ''))
  }).toEqual([marker])
}

async function toggle(page: Page, id: string, name: 'Pin' | 'Unpin') {
  await row(page, id).click({ button: 'right' })
  await page.getByRole('menuitem', { name: name === 'Pin' ? /^Pin\b/ : /^Unpin\b/ }).click()
}

test('B9 pinned finite and human conversations reopen after cold launch', async () => {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('pinned-oneshot')
  const env = coreAppEnv(sandbox)
  let app: Awaited<ReturnType<typeof launchCoreApp>>['app'] | undefined

  function stored(id: string) {
    const db = new DatabaseSync(`${sandbox.hermesHome}/state.db`, { readOnly: true })
    try {
      return db.prepare('SELECT source, pinned FROM sessions WHERE id = ?').get(id)
    } finally {
      db.close()
    }
  }

  function cli(...args: string[]) {
    const result = hermesCli(sandbox, ['sessions', ...args])
    expect(result.code, result.output).toBe(0)
    return result.output
  }

  function pins() {
    const entries: { id: string }[] = JSON.parse(cli('pinned', '--json'))
    return entries.map(entry => entry.id).sort()
  }

  async function createChat(source: 'gui' | 'oneshot', marker: string) {
    provider.script(marker, [{ text: [`reply-${marker}`] }])
    const { stdout } = await execFileAsync(process.env.HERMES_E2E_PYTHON!, [
      '-m', 'hermes_cli.main', 'chat', '--source', source, '--in', sandbox.home,
      '-Q', '--format', 'stream-json', '-q', marker
    ], { cwd: REPO_ROOT, env })
    const results = stdout.trim().split('\n').map(line => JSON.parse(line)).filter(event => event.type === 'result')
    expect(results).toHaveLength(1)
    expect(results[0]).toMatchObject({ exit_code: 0, session_id: expect.stringMatching(/\S/) })
    const id: string = results[0].session_id
    expect(messageRows(sandbox, id).filter(m => m.role === 'user').map(m => m.content)).toEqual([marker])
    expect(stored(id)?.pinned).toBe(0)
    if (source === 'oneshot') {
      expect(stored(id)?.source).toBe('oneshot')
    } else {
      expect(['local', 'desktop']).toContain(stored(id)?.source)
    }
    return id
  }

  async function launch() {
    const next = await launchCoreApp(env)
    app = next.app
    await waitForInteractive(next.app, next.page)
    return next.page
  }

  try {
    writeProviderHome(sandbox.hermesHome, provider.url)
    const o = await createChat('oneshot', 'finite-marker')
    const u = await createChat('oneshot', 'ordinary-marker')
    const h = await createChat('gui', 'human-marker')
    expect(new Set([o, u, h]).size).toBe(3)
    expect(sessionRows(sandbox).map(r => r.id)).toEqual(expect.arrayContaining([o, u, h]))
    cli('pin', o)
    expect(stored(o)?.pinned).toBe(1)
    expect(pins()).toEqual([o])

    const first = await launch()
    await expect(row(first, h)).toHaveCount(1)
    await expect(row(first, h, true)).toHaveCount(0)
    await expect(row(first, u)).toHaveCount(0)
    await expect(row(first, o, true)).toHaveCount(1)
    await expect(row(first, o)).toHaveCount(1)
    await openHistory(first, o, 'finite-marker')
    await toggle(first, h, 'Pin')
    await expect.poll(() => stored(h)?.pinned).toBe(1)
    expect(pins()).toEqual([o, h].sort())
    cli('rename', o, 'Renamed finite chat')
    await openHistory(first, h, 'human-marker')
    await first.reload()
    await waitForInteractive(app!, first)
    await expect(row(first, o, true)).toContainText('Renamed finite chat')
    await expect(row(first, h, true)).toHaveCount(1)
    await app!.close()
    app = undefined

    const second = await launch()
    for (const id of [h, o]) {
      await expect(row(second, id, true)).toHaveCount(1)
      await expect(row(second, id)).toHaveCount(1)
    }
    await expect(row(second, o, true)).toContainText('Renamed finite chat')
    await expect(row(second, u)).toHaveCount(0)
    await openHistory(second, o, 'finite-marker')
    await openHistory(second, h, 'human-marker')
    await toggle(second, o, 'Unpin')
    await expect.poll(() => stored(o)?.pinned).toBe(0)
    expect(pins()).toEqual([h])
    await app!.close()
    app = undefined

    const final = await launch()
    await expect(row(final, h, true)).toHaveCount(1)
    await expect(row(final, o)).toHaveCount(0)
    await expect(row(final, u)).toHaveCount(0)
    await openHistory(final, h, 'human-marker')
    expect(pins()).toEqual([h])
  } finally {
    await app?.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
})
