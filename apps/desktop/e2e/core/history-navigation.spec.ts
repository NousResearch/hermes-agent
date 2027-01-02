/** Real SQLite -> serve -> Electron history navigation; the mock only replaces inference. */
import { execFileSync } from 'node:child_process'
import { mkdirSync } from 'node:fs'
import { join } from 'node:path'

import { expect, test } from '@playwright/test'

import {
  coreAppEnv,
  createCoreSandbox,
  launchCoreApp,
  REPO_ROOT,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'

const title = 'E2E bounded history navigation'

test('exact rail targets, sequential newer pages and explicit live-tail return', async ({}, testInfo) => {
  test.setTimeout(180_000)
  const python = process.env.HERMES_E2E_PYTHON
  if (!python) {
    throw new Error('Set HERMES_E2E_PYTHON to an isolated dependency-complete test interpreter')
  }
  const sandbox = createCoreSandbox('history-navigation')
  const mock = await startScriptedProvider()
  writeProviderHome(sandbox.hermesHome, mock.url)
  // Electron's module-import path lookup on Linux needs existing XDG dirs in the isolated fake HOME.
  const xdg = { XDG_CONFIG_HOME: join(sandbox.home, '.config'), XDG_CACHE_HOME: join(sandbox.home, '.cache') }
  for (const dir of Object.values(xdg)) {
    mkdirSync(dir, { recursive: true })
  }
  const env = coreAppEnv(sandbox, xdg)
  const anchorChecks: Array<{ key: string; offset: number; explicit: boolean; error: number }> = []
  let app: Awaited<ReturnType<typeof launchCoreApp>>['app'] | undefined
  try {
    execFileSync(
      python,
      [
        '-c',
        `
from pathlib import Path
from persistence_assembly import open_persistence, profile_scope
from persistence.conversation.sessions import NewSession
from persistence.conversation.messages import NewMessage
import sys
with open_persistence(profile_scope(home=Path(sys.argv[1]))) as db:
    sid = 'e2e-history-navigation'
    db.sessions.create(NewSession(session_id=sid, source='desktop', model='mock-model'))
    db.sessions.set_title(sid, sys.argv[2])
    rows = []
    for turn in range(40):
        rows.append({'role': 'user', 'content': f'NAV prompt {turn:02}', 'timestamp': turn + 1})
        rows.append({'role': 'assistant', 'content': ('### Navigation answer' + chr(10) * 2 + 'A durable paragraph for measuring the selected turn. ' * 30), 'timestamp': turn + 1})
        if turn == 20:
            for tool in range(250):
                rows.append({'role': 'assistant', 'content': f'Navigation tool step {tool}', 'timestamp': 21,
                    'tool_calls': [{'id': f'nav-{tool}', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}}]})
                rows.append({'role': 'tool', 'tool_name': 'terminal', 'tool_call_id': f'nav-{tool}', 'content': f'Navigation result {tool}', 'timestamp': 21})
    db.messages.append_batch(sid, [NewMessage.from_live(row) for row in rows])
    db.sessions.end(sid, 'completed')
`,
        sandbox.hermesHome,
        title
      ],
      { cwd: REPO_ROOT, env }
    )
    const launched = await launchCoreApp(env)
    app = launched.app
    const page = launched.page
    await waitForInteractive(app, page)
    await page.locator('[data-session-key]').filter({ hasText: title, visible: true }).first().click()
    const viewport = page.locator('[data-slot="aui_thread-viewport"]').first()
    await expect(viewport).toContainText('NAV prompt 39')
    const rail = page.locator('[data-slot="thread-timeline-ticks"]').first()
    await expect(rail).toBeVisible()
    await rail.evaluate(element => {
      element.scrollTop = 0
    })
    const expectPromptAtTop = async (turn: number, rowId: number) => {
      const name = `NAV prompt ${String(turn).padStart(2, '0')}`
      await rail.getByRole('button', { name, exact: true }).click()
      const target = viewport.locator(`[data-message-id="history-row-${rowId}"]`)
      await expect(target).toBeVisible()
      await expect
        .poll(() =>
          target.evaluate(element => {
            const viewport = element.closest('[data-slot="aui_thread-viewport"]')!
            const group = element.closest('[data-slot="aui_message-group"]')!
            const top = group.getBoundingClientRect().top - viewport.getBoundingClientRect().top
            // The first group cannot acquire an 8px margin by scrolling below zero.
            const destination = Math.max(
              0,
              Math.min(viewport.scrollHeight - viewport.clientHeight, viewport.scrollTop + top - 8)
            )
            return Math.abs(viewport.scrollTop - destination)
          })
        )
        .toBeLessThanOrEqual(2)
      await expect(rail.getByRole('button', { name, exact: true })).toHaveAttribute('aria-current', 'location')
    }
    const settleFrames = () =>
      page.evaluate(
        () => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
      )
    const pageWithAnchor = async (button: ReturnType<typeof viewport.getByRole>) => {
      // Start a real wheel gesture away from either paging edge. This releases
      // the previous reading hold, as manual scrolling does, before Playwright
      // positions the page control. Programmatic scrolling alone is not intent.
      await viewport.hover()
      const delta = await viewport.evaluate(element =>
        element.scrollHeight - element.clientHeight - element.scrollTop <= 48 ? -1 : 1
      )
      await page.mouse.wheel(0, delta)
      await settleFrames()
      await button.scrollIntoViewIfNeeded()
      await settleFrames()
      await expect(button).toBeInViewport()
      // Capture only visible groups, without forcing skipped descendants.
      const anchor = await viewport.evaluate(element => {
        const bounds = element.getBoundingClientRect()
        const candidates: Array<{ key: string; offset: number; explicit: boolean }> = []
        const identity = (node: HTMLElement) =>
          node.dataset.historyAnchor
            ? { key: node.dataset.historyAnchor, explicit: true }
            : { key: node.dataset.messageId ?? '', explicit: false }
        const marks = [...element.querySelectorAll<HTMLElement>('[data-history-anchor], [data-message-id]')]
        const keyCounts = new Map<string, number>()
        for (const mark of marks) {
          const key = identity(mark)
          const name = String(key.explicit) + ':' + key.key
          keyCounts.set(name, (keyCounts.get(name) ?? 0) + 1)
        }
        for (const group of element.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')) {
          const outer = group.getBoundingClientRect()
          if (outer.bottom <= bounds.top || outer.top >= bounds.bottom) {
            continue
          }
          for (const node of group.querySelectorAll<HTMLElement>('[data-history-anchor], [data-message-id]')) {
            const key = identity(node)
            if (!key.key || keyCounts.get(String(key.explicit) + ':' + key.key) !== 1) {
              continue
            }
            const box = node.getBoundingClientRect()
            if (box.height > 0 && box.bottom > bounds.top && box.top < bounds.bottom) {
              candidates.push({ ...key, offset: box.top - bounds.top })
            }
          }
        }
        return (
          candidates.sort(
            (a, b) => Number(b.explicit) - Number(a.explicit) || Math.abs(a.offset) - Math.abs(b.offset)
          )[0] ?? null
        )
      })
      expect(anchor, 'page changes must preserve a concrete visible text part').not.toBeNull()
      if (!anchor) {
        throw new Error('No visible history text before paging')
      }
      const before = await viewport.textContent()
      await button.click()
      await expect.poll(() => viewport.textContent()).not.toBe(before)
      const error = () =>
        viewport.evaluate((element, saved) => {
          const node = [...element.querySelectorAll<HTMLElement>('[data-history-anchor], [data-message-id]')].find(
            node => (saved.explicit ? node.dataset.historyAnchor : node.dataset.messageId) === saved.key
          )
          if (!node || !node.getBoundingClientRect().height) {
            return Number.MAX_SAFE_INTEGER
          }
          return Math.abs(node.getBoundingClientRect().top - element.getBoundingClientRect().top - saved.offset)
        }, anchor)
      await expect.poll(error).toBeLessThanOrEqual(2)
      await settleFrames()
      expect(await error()).toBeLessThanOrEqual(2)
      anchorChecks.push({ ...anchor, error: await error() })
      expect(await viewport.locator('[data-message-id^="history-"]').count()).toBeGreaterThan(0)
      expect(await viewport.locator('[data-message-id]').count()).toBeLessThanOrEqual(360)
    }
    await expectPromptAtTop(0, 1)
    await expectPromptAtTop(10, 21)
    await expectPromptAtTop(0, 1)
    await page.screenshot({ path: testInfo.outputPath('exact-history-target.png') })
    const later = viewport.getByRole('button', { name: 'Show newer messages' })
    for (let pageNumber = 0; pageNumber < 4; pageNumber += 1) {
      await pageWithAnchor(later)
      if (pageNumber === 2) {
        await viewport.evaluate(element => {
          element.scrollTop = 0
        })
        await expect(rail.getByRole('button', { name: 'NAV prompt 20', exact: true })).toHaveAttribute(
          'aria-current',
          'location'
        )
      }
    }
    await expect(viewport).toContainText('NAV prompt 39')
    await expect(later).toHaveCount(0)
    await expect(viewport.getByRole('button', { name: 'Show earlier messages' })).toBeVisible()
    // Return through adjacent pages, not by jumping to another prompt or live.
    for (let pageNumber = 0; pageNumber < 2; pageNumber += 1) {
      await pageWithAnchor(viewport.getByRole('button', { name: 'Show earlier messages' }))
    }
    await expect(viewport).toContainText('NAV prompt 00')
    await expect(viewport.getByRole('button', { name: 'Show earlier messages' })).toHaveCount(0)
    await expect(later).toBeVisible()
    await page.getByRole('button', { name: 'Jump to latest', exact: true }).click()
    await expect(viewport.locator('[data-message-id^="history-"]')).toHaveCount(0)
    await expect(viewport).toContainText('NAV prompt 39')
    await page.screenshot({ path: testInfo.outputPath('returned-live-tail.png') })
  } finally {
    await testInfo.attach('history-anchor-checks.json', {
      body: JSON.stringify(anchorChecks, null, 2),
      contentType: 'application/json'
    })
    await app?.close().catch(() => undefined)
    await mock.close()
    sandbox.cleanup()
  }
})
