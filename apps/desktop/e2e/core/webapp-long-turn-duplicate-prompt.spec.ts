import * as path from 'node:path'
import { DatabaseSync } from 'node:sqlite'

import { expect, type Locator, type Page, test } from '@playwright/test'

import {
  composer,
  type CoreSandbox,
  currentSessionId,
  recordWebSockets,
  renderedTranscript,
  send,
  webappLaunchLink,
  withWebapp
} from './harness'
import { gate } from './provider'

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

const U = (n: number) => `U${n}-longturn${nonce}`
const A = (n: number) => `A${n}-longturn${nonce}`

const TOOL_ROUNDS = 5
const CALLS_PER_ROUND = 25
const MIN_TURN_ROWS = 1 + TOOL_ROUNDS + TOOL_ROUNDS * CALLS_PER_ROUND

const todos = (tag: string, count: number) =>
  Array.from({ length: count }, (_, i) => ({
    name: 'todo_list',
    args: { todos: [{ id: `${tag}-${i}`, content: `${tag} item ${i}`, status: 'pending' }] }
  }))

function sessionRowCount(sandbox: CoreSandbox, sessionId: string): number {
  const db = new DatabaseSync(path.join(sandbox.hermesHome, 'state.db'), { readOnly: true })

  try {
    const row = db.prepare('SELECT count(*) AS n FROM messages WHERE session_id = ?').get(sessionId) as
      | { n: number }
      | undefined

    return Number(row?.n ?? 0)
  } catch {
    return 0
  } finally {
    db.close()
  }
}

async function userBubbleCount(page: Page, marker: string): Promise<number> {
  const { bubbles } = await renderedTranscript(page)

  return bubbles.filter(bubble => bubble.role === 'user' && bubble.text.includes(marker)).length
}

async function readJournalHasPrompt(page: Page, sessionId: string, marker: string): Promise<boolean> {
  return page.evaluate(
    ({ sid, needle }) => {
      for (const [key, raw] of Object.entries(window.localStorage)) {
        if (!key.includes('inflightTurnJournal') || !key.endsWith(sid) || !raw) {
          continue
        }

        try {
          const parsed = JSON.parse(raw) as { messages?: { role?: string; parts?: { text?: string }[] }[] }

          if (
            Array.isArray(parsed?.messages) &&
            parsed.messages.some(
              msg => msg.role === 'user' && (msg.parts ?? []).some(part => String(part.text ?? '').includes(needle))
            )
          ) {
            return true
          }
        } catch {
          // Ignore unreadable entries.
        }
      }

      return false
    },
    { sid: sessionId, needle: marker }
  )
}

/**
 * The reopened latest page holds only the running turn's `todo_list` calls, which render no row of
 * their own; since 532a8133ae01 a chat run is one row per call instead of a "Used ..." summary, so
 * the painted page reads as its "Show earlier messages" pager plus the turn's live activity row.
 */
async function expectRunningTurnPainted(page: Page, viewport: Locator): Promise<void> {
  await expect(viewport.getByRole('button', { name: 'Show earlier messages' })).toBeVisible({ timeout: 30_000 })
  await expect(viewport.locator('[data-slot="aui_turn-activity"][data-state="active"]')).toBeVisible({
    timeout: 30_000
  })
}

async function backfillToPrompt(page: Page, sessionId: string, marker: string): Promise<void> {
  const showEarlier = page.getByRole('button', { name: 'Show earlier messages' })
  const viewport = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()
  const encodedId = encodeURIComponent(sessionId)

  for (let attempt = 0; attempt < 8; attempt += 1) {
    if ((await userBubbleCount(page, marker)) > 0) {
      break
    }

    await viewport.evaluate(node => {
      node.scrollTop = 0
    })

    if (await showEarlier.isVisible().catch(() => false)) {
      const olderResponse = page
        .waitForResponse(
          response =>
            response.status() === 200 &&
            response.url().includes(`/api/sessions/${encodedId}/messages?`) &&
            response.url().includes('before_cursor='),
          { timeout: 1_500 }
        )
        .catch(() => null)

      await showEarlier.click()
      await olderResponse
    } else {
      await page.waitForTimeout(250)
    }
  }

  await expect.poll(() => userBubbleCount(page, marker), { timeout: 15_000 }).toBeGreaterThanOrEqual(1)
}

test('a single running turn exceeding one page never duplicates its user prompt on reopen, reload, or backfill', async () => {
  test.setTimeout(480_000)
  const warmHold = gate()
  const coldHold = gate()

  await withWebapp('webapp-long-turn-dup', async (sandbox, provider, browser) => {
    try {
      const context = await browser.newContext({ viewport: { width: 1280, height: 900 } })
      const page = await context.newPage()
      const ws = recordWebSockets(page)
      const viewport = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()

      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 180_000 })

      await test.step('warm switch away/back and backfill on a >120-row running turn draw the prompt once', async () => {
        provider.script(U(1), [
          ...Array.from({ length: TOOL_ROUNDS }, (_, k) => ({
            text: [''],
            toolCalls: todos(`warm-r${k}`, CALLS_PER_ROUND)
          })),
          { text: [`${A(1)} `, 'warm ', 'turn ', 'complete'], holdAfterFirstChunk: warmHold }
        ])

        await send(page, `${U(1)} audit warm release pipeline`, 'Enter', ws)
        await provider.streamStarted(U(1), TOOL_ROUNDS)
        const sessionId = await currentSessionId(page)

        await expect.poll(() => sessionRowCount(sandbox, sessionId), { timeout: 60_000 }).toBeGreaterThanOrEqual(
          MIN_TURN_ROWS
        )
        await expect(viewport).toContainText(A(1), { timeout: 30_000 })

        await page.evaluate(() => {
          window.location.hash = '#/'
        })
        await expect(viewport).not.toContainText(U(1))

        const encodedId = encodeURIComponent(sessionId)
        const latestPagePromise = page.waitForResponse(
          response =>
            response.status() === 200 &&
            response.url().includes(`/api/sessions/${encodedId}/messages?`) &&
            response.url().includes('order=latest'),
          { timeout: 30_000 }
        )

        await page.evaluate(id => {
          window.location.hash = `#/${encodeURIComponent(id)}`
        }, sessionId)

        const latestResp = await latestPagePromise
        const latestBody = (await latestResp.json()) as {
          messages?: { role?: string }[]
          pagination?: { has_more?: boolean }
        }

        expect(latestBody.pagination?.has_more).toBe(true)
        expect((latestBody.messages ?? []).some(row => row.role === 'user')).toBe(false)

        await expectRunningTurnPainted(page, viewport)
        await expect(page.locator('[data-slot="composer-root"]').getByRole('button', { name: 'Stop' })).toBeVisible({
          timeout: 30_000
        })
        expect(await userBubbleCount(page, U(1))).toBe(0)
        await backfillToPrompt(page, sessionId, U(1))
        expect(await userBubbleCount(page, U(1))).toBe(1)

        const { bubbles } = await renderedTranscript(page)

        expect(bubbles.findIndex(bubble => bubble.role === 'user' && bubble.text.includes(U(1)))).toBe(0)

        warmHold.open()
        await expect(viewport).toContainText('warm turn complete', { timeout: 60_000 })
        expect(await userBubbleCount(page, U(1))).toBe(1)
      })

      await test.step('cold reload with in-flight journal and backfill on a >120-row running turn draw the prompt once', async () => {
        await page.evaluate(() => {
          window.location.hash = '#/'
        })
        await expect(composer(page)).toBeVisible({ timeout: 30_000 })

        provider.script(U(2), [
          ...Array.from({ length: TOOL_ROUNDS }, (_, k) => ({
            text: [''],
            toolCalls: todos(`cold-r${k}`, CALLS_PER_ROUND)
          })),
          { text: [`${A(2)} `, 'cold ', 'turn ', 'complete'], holdAfterFirstChunk: coldHold }
        ])

        await send(page, `${U(2)} audit cold release pipeline`, 'Enter', ws)
        await provider.streamStarted(U(2), TOOL_ROUNDS)
        const sessionId = await currentSessionId(page)

        await expect.poll(() => sessionRowCount(sandbox, sessionId), { timeout: 60_000 }).toBeGreaterThanOrEqual(
          MIN_TURN_ROWS
        )
        await expect(viewport).toContainText(A(2), { timeout: 30_000 })
        await expect.poll(() => readJournalHasPrompt(page, sessionId, U(2)), { timeout: 30_000 }).toBe(true)

        const encodedId = encodeURIComponent(sessionId)
        const latestPagePromise = page.waitForResponse(
          response =>
            response.status() === 200 &&
            response.url().includes(`/api/sessions/${encodedId}/messages?`) &&
            response.url().includes('order=latest'),
          { timeout: 60_000 }
        )

        await page.reload()
        await expect(composer(page)).toBeVisible({ timeout: 180_000 })

        const latestResp = await latestPagePromise
        const latestBody = (await latestResp.json()) as {
          messages?: { role?: string }[]
          pagination?: { has_more?: boolean }
        }

        expect(latestBody.pagination?.has_more).toBe(true)
        expect((latestBody.messages ?? []).some(row => row.role === 'user')).toBe(false)

        await expectRunningTurnPainted(page, viewport)
        await expect(page.locator('[data-slot="composer-root"]').getByRole('button', { name: 'Stop' })).toBeVisible({
          timeout: 30_000
        })
        expect(await userBubbleCount(page, U(2))).toBe(0)
        await backfillToPrompt(page, sessionId, U(2))
        expect(await userBubbleCount(page, U(2))).toBe(1)

        const { bubbles } = await renderedTranscript(page)

        expect(bubbles.findIndex(bubble => bubble.role === 'user' && bubble.text.includes(U(2)))).toBe(0)

        coldHold.open()
        await expect(viewport).toContainText('cold turn complete', { timeout: 60_000 })
        expect(await userBubbleCount(page, U(2))).toBe(1)
      })
    } finally {
      warmHold.open()
      coldHold.open()
    }
  })
})
