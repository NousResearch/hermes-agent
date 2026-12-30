/** Legacy in_place: false must still compact, keep one live session and reopen it directly. */
import fs from 'node:fs'
import path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import {
  coreAppEnv,
  createCoreSandbox,
  currentSessionId,
  launchCoreApp,
  recordWebSockets,
  send,
  storedSessionForMarker,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'
import { messageRows, sessionRows } from './remote-helpers'

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

const U = (n: number) => `U${n}-${nonce}`
const A = (n: number) => `A${n}-${nonce}`

/** Bulky assistant prose: compaction only shrinks the transcript (and commits) when the replaced turns outweigh the summary wrapper. */
const bulk = (tag: string) => Array.from({ length: 1500 }, (_, i) => `${tag}w${i}${'abcdefghij'[i % 10]}`).join(' ')

function viewport(page: Page) {
  return page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()
}

// A provisional draft's `data-provisional` row sits INSIDE its `data-session-key`
// item (#167522 wrapped it for the row menu), so match it as a descendant.
const PROVISIONAL = '[data-provisional="true"]'
const ROW = `[data-session-key]:not(:has(${PROVISIONAL}))`

/** Visible stored sidebar SESSION rows (the Portal agent cards tag each chat with `data-session-key`, excluding provisional unsent-draft placeholders from #165763). */
function sessionRowsInSidebar(page: Page) {
  return page
    .locator(ROW)
    .filter({ visible: true })
    .filter({ hasText: new RegExp(`-${nonce}\\b|Untitled`) })
}

/** In-page MutationObserver: the most session rows ever rendered at once, and their texts. */
async function installRowCountSampler(page: Page) {
  await page.evaluate(
    ({ row, nonce }) => {
      const re = new RegExp(`-${nonce}\\b|Untitled`)

      const rec = { max: 0, atMax: [] as string[], samples: 0 }

      ;(window as unknown as { __rotationRows: typeof rec }).__rotationRows = rec

      const sample = () => {
        rec.samples++

        const texts = [...document.querySelectorAll<HTMLElement>(row)]
          .filter(el => el.offsetParent !== null)
          .map(el => el.innerText.replace(/\s+/g, ' ').trim())
          .filter(text => re.test(text))

        if (texts.length > rec.max) {
          rec.max = texts.length
          rec.atMax = texts.map(text => text.slice(0, 60))
        }
      }

      new MutationObserver(sample).observe(document.body, {
        attributes: true,
        characterData: true,
        childList: true,
        subtree: true
      })
      sample()
    },
    { row: ROW, nonce }
  )
}

async function readRowCountSampler(page: Page): Promise<{ max: number; atMax: string[]; samples: number }> {
  return page.evaluate(
    () => (window as unknown as { __rotationRows: { max: number; atMax: string[]; samples: number } }).__rotationRows
  )
}

async function settled(page: Page) {
  await expect
    .poll(() => page.locator('[data-slot="composer-root"] button[aria-label="Stop"]').count(), {
      timeout: 60_000,
      message: 'turn settled'
    })
    .toBe(0)
}

test('lineage: real in-place compression is one sidebar row per conversation (#121148)', async () => {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('rotation')
  writeProviderHome(
    sandbox.hermesHome,
    provider.url,
    'compression:\n  in_place: false\n  protect_first_n: 1\n  protect_last_n: 1\n  threshold_tokens: 24000\n'
  )
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))
  const ws = recordWebSockets(page)

  const turn = async (n: number, words: string) => {
    provider.script(U(n), [{ text: [`${A(n)} `, `${bulk(`a${n}`)} `, 'done'] }])
    await send(page, `${U(n)} ${words}`, 'Enter', ws)
    await expect(viewport(page)).toContainText(A(n), { timeout: 60_000 })
    await settled(page)
  }

  try {
    await waitForInteractive(app, page)
    // The Portal shell groups chats by machine and agent natively; there is no classic
    // `data-sessions-mode` project switch to set. The lineage row count is what this spec pins.

    let rootId = ''
    let last = 0

    await test.step('auto-compaction keeps the live conversation (state.db)', async () => {
      await turn(1, 'first question')
      rootId = storedSessionForMarker(sandbox, 'default', U(1)) ?? ''
      expect(rootId, 'U1 persisted').not.toBe('')
      await expect(sessionRowsInSidebar(page)).toHaveCount(1)
      await installRowCountSampler(page)

      const committed = () =>
        fs
          .readFileSync(path.join(sandbox.hermesHome, 'logs', 'agent.log'), 'utf8')
          .split('\n')
          .some(
            l => l.includes(rootId) && l.includes('"commit_status":"committed"') && l.includes('in_place_committed')
          )

      for (last = 2; last <= 9; last++) {
        await turn(last, `question number ${last}`)
        if (committed()) {
          break
        }
      }
      expect(committed(), 'an actual in-place compaction committed').toBe(true)
      const rows = sessionRows(sandbox)
      expect(rows.find(r => r.id === rootId)?.end_reason).toBeNull()
      expect(rows.some(r => r.parent_session_id === rootId)).toBe(false)
    })

    let seen = { max: 0, atMax: [] as string[], samples: 0 }

    await test.step('observe the live sidebar around the compaction (#121148 window)', async () => {
      // Bounded observation window (not synchronization): the compacting turn,
      // 3 s idle, the follow-up turn (which normally compacts again), 3 s idle.
      await page.waitForTimeout(3_000)
      await turn(last + 1, 'after the compaction')
      await page.waitForTimeout(3_000)
      seen = await readRowCountSampler(page)
      expect(seen.samples, 'row sampler observed the sidebar').toBeGreaterThan(0)
    })

    await test.step('after reload the lineage is one row: opening the same conversation', async () => {
      const tip = rootId
      expect(
        messageRows(sandbox, tip).some(m => m.role === 'user' && m.content.includes(U(last + 1))),
        'follow-up persisted on the tip'
      ).toBe(true)

      await page.reload()
      await waitForInteractive(app, page)
      await expect
        .poll(async () => (await sessionRowsInSidebar(page).allInnerTexts()).map(t => t.replace(/\s+/g, ' ').trim()), {
          timeout: 30_000,
          message: 'one conversation → one sidebar row after compaction + reload'
        })
        .toHaveLength(1)

      await page.evaluate(() => {
        window.location.hash = '#/'
      })
      await expect.poll(() => currentSessionId(page)).toBe('')
      // Wait for `#/` to mount its provisional draft row so it cannot shift the
      // stored row mid-click or emit a late route update after `__routes` starts.
      await expect(page.locator(`[data-session-key] ${PROVISIONAL}[aria-current="page"]`)).toBeVisible()
      await page.evaluate(() => {
        const w = window as unknown as { __routes: string[] }
        w.__routes = []

        const record = () => {
          const id = decodeURIComponent(location.hash.replace(/^#\/?/, '').split('?')[0] ?? '')

          if (w.__routes.at(-1) !== id) {
            w.__routes.push(id)
          }
        }

        for (const method of ['pushState', 'replaceState'] as const) {
          const original = history[method].bind(history)

          history[method] = (...args: Parameters<History['pushState']>) => {
            original(...args)
            record()
          }
        }

        window.addEventListener('hashchange', record)
      })
      await sessionRowsInSidebar(page).first().click()
      await expect
        .poll(() => page.evaluate(() => (window as unknown as { __routes: string[] }).__routes.filter(Boolean)), {
          timeout: 30_000,
          message: 'the sidebar row IS the live tip: clicking it routes straight to the tip id'
        })
        .toEqual([tip])
      await expect(viewport(page)).toContainText(A(last + 1), { timeout: 60_000 })
      await expect(sessionRowsInSidebar(page)).toHaveCount(1)
    })

    expect(seen.max, `live sidebar rows: ${JSON.stringify(seen.atMax)}`).toBe(1)
  } finally {
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
})
