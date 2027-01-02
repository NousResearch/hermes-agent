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
  withWebapp,
  type WsRecorder
} from './harness'
import { installDuplicateSampler } from './oracle'
import { gate, type ScriptedProvider } from './provider'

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
 * their own, so the painted page reads as the turn's live activity row.
 */
async function expectRunningTurnPainted(page: Page, viewport: Locator): Promise<void> {
  await expect(viewport.locator('[data-slot="aui_turn-activity"][data-state="active"]')).toBeVisible({
    timeout: 30_000
  })
  await expect(page.locator('[data-slot="composer-root"]').getByRole('button', { name: 'Stop' })).toBeVisible({
    timeout: 30_000
  })
}

/** Run `open` and require that the newest page it reads starts inside the turn, past its prompt. */
async function opensMidTurn(page: Page, sessionId: string, open: () => Promise<unknown>): Promise<void> {
  const latestPagePromise = page.waitForResponse(
    response =>
      response.status() === 200 &&
      response.url().includes(`/api/sessions/${encodeURIComponent(sessionId)}/messages?`) &&
      response.url().includes('order=latest'),
    { timeout: 60_000 }
  )

  await open()

  const latestBody = (await (await latestPagePromise).json()) as {
    messages?: { role?: string }[]
    pagination?: { has_more?: boolean }
  }

  expect(latestBody.pagination?.has_more).toBe(true)
  expect((latestBody.messages ?? []).some(row => row.role === 'user')).toBe(false)
}

async function expectPromptOnceAtTop(page: Page, marker: string): Promise<void> {
  await expect.poll(() => userBubbleCount(page, marker), { timeout: 30_000 }).toBeGreaterThanOrEqual(1)
  expect(await userBubbleCount(page, marker)).toBe(1)

  const { bubbles } = await renderedTranscript(page)

  expect(bubbles.findIndex(bubble => bubble.role === 'user' && bubble.text.includes(marker))).toBe(0)
}

const isOlderPage = (url: URL) => url.pathname.endsWith('/messages') && url.searchParams.has('before_cursor')

/** No frame this document painted showed the prompt twice. Read it before leaving the document. */
async function expectNeverDoubled(page: Page, marker: string): Promise<void> {
  const seen = await page.evaluate(() => {
    const sampler = (
      window as Window & { __coreSampler?: { samples: number; violations: { marker: string; text: string }[] } }
    ).__coreSampler

    return sampler ? { samples: sampler.samples, violations: sampler.violations } : null
  })

  expect(seen?.samples ?? 0, 'the duplicate sampler never ran').toBeGreaterThan(0)
  expect(seen?.violations.filter(violation => violation.marker === marker)).toEqual([])
}

/** Every older page fails, so the chat's own read of the prompt (#175109) brings nothing and the button has to. */
async function promptComesBackByButton(
  page: Page,
  viewport: Locator,
  sessionId: string,
  marker: string,
  open: () => Promise<unknown>
): Promise<void> {
  let refused = 0

  await page.route(isOlderPage, route => {
    refused += 1

    return route.abort()
  })
  await opensMidTurn(page, sessionId, open)
  await expectRunningTurnPainted(page, viewport)
  await expect(viewport.getByRole('button', { name: 'Show earlier messages' })).toBeVisible({ timeout: 30_000 })
  await expect.poll(() => refused, { timeout: 30_000 }).toBeGreaterThan(0)
  expect(await userBubbleCount(page, marker)).toBe(0)

  await page.unroute(isOlderPage)
  await backfillToPrompt(page, sessionId, marker)
  await expectPromptOnceAtTop(page, marker)
  await expectNeverDoubled(page, marker)
}

/** Nobody presses anything: the chat reads the older page itself. */
async function promptComesBackByItself(
  page: Page,
  viewport: Locator,
  sessionId: string,
  marker: string,
  open: () => Promise<unknown>
): Promise<void> {
  const olderPage = page.waitForResponse(
    response => response.status() === 200 && isOlderPage(new URL(response.url())),
    { timeout: 90_000 }
  )

  await opensMidTurn(page, sessionId, open)
  await olderPage
  await expectPromptOnceAtTop(page, marker)
  await expectRunningTurnPainted(page, viewport)
  await expectNeverDoubled(page, marker)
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

interface LongTurn {
  n: number
  tag: string
  hold: ReturnType<typeof gate>
}

/** A new chat whose one turn outgrows a page and is still running. Returns its session id. */
async function startLongTurn(
  {
    page,
    provider,
    sandbox,
    viewport,
    ws
  }: {
    page: Page
    provider: ScriptedProvider
    sandbox: CoreSandbox
    viewport: Locator
    ws: WsRecorder
  },
  { hold, n, tag }: LongTurn
): Promise<string> {
  await page.evaluate(() => {
    window.location.hash = '#/'
  })
  await expect(composer(page)).toBeVisible({ timeout: 30_000 })

  provider.script(U(n), [
    ...Array.from({ length: TOOL_ROUNDS }, (_, k) => ({
      text: [''],
      toolCalls: todos(`${tag}-r${k}`, CALLS_PER_ROUND)
    })),
    { text: [`${A(n)} `, `${tag} `, 'turn ', 'complete'], holdAfterFirstChunk: hold }
  ])

  await send(page, `${U(n)} audit ${tag} release pipeline`, 'Enter', ws)
  await provider.streamStarted(U(n), TOOL_ROUNDS)
  const sessionId = await currentSessionId(page)

  await expect
    .poll(() => sessionRowCount(sandbox, sessionId), { timeout: 60_000 })
    .toBeGreaterThanOrEqual(MIN_TURN_ROWS)
  await expect(viewport).toContainText(A(n), { timeout: 30_000 })

  return sessionId
}

async function finishLongTurn(page: Page, viewport: Locator, { hold, n, tag }: LongTurn): Promise<void> {
  hold.open()
  await expect(viewport).toContainText(`${tag} turn complete`, { timeout: 60_000 })
  expect(await userBubbleCount(page, U(n))).toBe(1)
  await expectNeverDoubled(page, U(n))
}

test('a single running turn exceeding one page never duplicates its user prompt on reopen, reload, or backfill', async () => {
  test.setTimeout(480_000)
  const pressed: LongTurn = { n: 1, tag: 'pressed', hold: gate() }
  const untouched: LongTurn = { n: 2, tag: 'untouched', hold: gate() }
  const cold: LongTurn = { n: 3, tag: 'cold', hold: gate() }

  await withWebapp('webapp-long-turn-dup', async (sandbox, provider, browser) => {
    try {
      const context = await browser.newContext({ viewport: { width: 1280, height: 900 } })
      const page = await context.newPage()
      const ws = recordWebSockets(page)
      const viewport = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()
      const chat = { page, provider, sandbox, viewport, ws }

      const switchAwayAndBack = async (sessionId: string, marker: string) => {
        await page.evaluate(() => {
          window.location.hash = '#/'
        })
        await expect(viewport).not.toContainText(marker)
        await page.evaluate(id => {
          window.location.hash = `#/${encodeURIComponent(id)}`
        }, sessionId)
      }

      const reload = async () => {
        await page.reload({ waitUntil: 'domcontentloaded' })
        await installDuplicateSampler(page)
        await expect(composer(page)).toBeVisible({ timeout: 180_000 })
      }

      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 180_000 })
      await installDuplicateSampler(page)

      // A chat each: a prompt one of them brought back stays in memory and would answer for the other.
      await test.step('switch away and back: the button draws the prompt once', async () => {
        const sessionId = await startLongTurn(chat, pressed)
        const open = () => switchAwayAndBack(sessionId, U(pressed.n))

        await promptComesBackByButton(page, viewport, sessionId, U(pressed.n), open)
        await finishLongTurn(page, viewport, pressed)
      })

      await test.step('switch away and back: the chat draws the prompt once by itself', async () => {
        const sessionId = await startLongTurn(chat, untouched)
        const open = () => switchAwayAndBack(sessionId, U(untouched.n))

        await promptComesBackByItself(page, viewport, sessionId, U(untouched.n), open)
        await finishLongTurn(page, viewport, untouched)
      })

      await test.step('reload with an in-flight journal: the prompt is drawn once either way', async () => {
        const sessionId = await startLongTurn(chat, cold)
        const marker = U(cold.n)

        await expect.poll(() => readJournalHasPrompt(page, sessionId, marker), { timeout: 30_000 }).toBe(true)
        await promptComesBackByButton(page, viewport, sessionId, marker, reload)
        await promptComesBackByItself(page, viewport, sessionId, marker, reload)
        await finishLongTurn(page, viewport, cold)
      })
    } finally {
      for (const { hold } of [pressed, untouched, cold]) {
        hold.open()
      }
    }
  })
})
