/**
 * Pinned and Group chats cannot squeeze the Agents list in the redesigned sidebar.
 *
 * The sidebar shares one column between three lists. Pinned is capped at 45% of it and Group chats at
 * 12rem, while Agents (the working list) only had a 6rem floor, so a user with many pinned chats and a
 * few group chats was left an Agents viewport under one chat row (the "Show more" fold, no room to
 * scroll). Agents now keeps two-fifths of the column, and Pinned stops at 30% under an open Group
 * chats section, so each of the three keeps a usable share and the two upper lists scroll inside theirs.
 *
 * Real Webapp, real gateway, real Chromium layout: only the model is faked and the chats are seeded
 * into the sandbox's state.db (the same way `webapp-mobile-compact-chats-sidebar.spec.ts` does).
 */
import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { composer, coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp, writeProviderHome } from './harness'

const AGENT_NAMES = ['analyst', 'writer', 'reviewer', 'programmer', 'designer', 'tutor', 'planner', 'scout', 'editor']
const WINDOW_HEIGHTS = [600, 720, 860, 1000]
/** The Agents share the stylesheet promises, and the older absolute floor (6rem at the 16px root). */
const AGENTS_SHARE = 0.4
const AGENTS_FLOOR_PX = 96
/** One pinned-chat row (2.25rem): a list shows at least this much, caption aside, on a column that fits it. */
const ONE_ROW_PX = 36
/** A column below this cannot fit a caption and a row for each list beside the Agents share. */
const ROOMY_COLUMN_PX = 380

interface Geometry {
  /** Bottom of the Agents section past the bottom of the column: any positive value is overflow. */
  agentsOverflow: number
  agentsSection: number
  agentsViewport: number
  column: number
  groupsContent: number
  groupsSection: number
  groupsViewport: number
  pinnedContent: number
  pinnedSection: number
  pinnedViewport: number
}

function seedPinnedChats(sandbox: Parameters<typeof coreAppEnv>[0], pinned: number): void {
  const script = `
import os, sqlite3
from pathlib import Path
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope

home = Path(os.environ["HERMES_HOME"])
rows = [(f"pin-chat-{i:03d}", f"Pinned chat {i:03d}") for i in range(int(os.environ["SEED_PINNED"]))]
token = set_hermes_home_override(home)
try:
    with open_persistence(profile_scope(home=home)) as db:
        for sid_str, title in rows:
            sid = SessionId(sid_str)
            db.sessions.create(NewSession(session_id=sid, source="desktop", model="mock-model"))
            db.sessions.set_title(sid, title)
            db.messages.append_batch(sid, [
                NewMessage.from_live({"role": "user", "content": f"Synthetic user message for {title}"}),
                NewMessage.from_live({"role": "assistant", "content": f"Synthetic assistant reply for {title}"}),
            ])
    conn = sqlite3.connect(str(home / "state.db"))
    try:
        for sid_str, _title in rows:
            conn.execute("UPDATE sessions SET pinned = 1 WHERE id = ?", (sid_str,))
        conn.commit()
    finally:
        conn.close()
finally:
    reset_hermes_home_override(token)
`
  execFileSync(process.env.HERMES_E2E_PYTHON || 'python3', ['-c', script], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env: { ...coreAppEnv(sandbox), SEED_PINNED: String(pinned) },
    timeout: 60_000
  })
}

async function geometry(page: Page): Promise<Geometry> {
  return page.evaluate(() => {
    const box = (selector: string) => document.querySelector(selector)?.getBoundingClientRect() ?? null
    const scroller = (selector: string) => document.querySelector<HTMLElement>(`${selector} .portal-section-scroll`)
    const column = box('.portal-sidebar-sections')
    const agents = box('[data-slot="agent-section"]')

    return {
      agentsOverflow: column && agents ? Math.round(agents.bottom - column.bottom) : Number.NaN,
      agentsSection: Math.round(agents?.height ?? 0),
      agentsViewport: scroller('[data-slot="agent-section"]')?.clientHeight ?? 0,
      column: Math.round(column?.height ?? 0),
      groupsContent: scroller('[data-slot="group-chats-section"]')?.scrollHeight ?? 0,
      groupsSection: Math.round(box('[data-slot="group-chats-section"]')?.height ?? 0),
      groupsViewport: scroller('[data-slot="group-chats-section"]')?.clientHeight ?? 0,
      pinnedContent: scroller('[data-slot="pinned-section"]')?.scrollHeight ?? 0,
      pinnedSection: Math.round(box('[data-slot="pinned-section"]')?.height ?? 0),
      pinnedViewport: scroller('[data-slot="pinned-section"]')?.clientHeight ?? 0
    }
  })
}

/** The layout at one window height, read once two frames in a row agree (no fixed sleep). */
async function geometryAt(page: Page, height: number): Promise<Geometry> {
  await page.setViewportSize({ width: 1280, height })
  let previous = ''

  await expect
    .poll(async () => {
      const current = JSON.stringify(await geometry(page))
      const steady = current === previous
      previous = current

      return steady
    })
    .toBe(true)

  return JSON.parse(previous) as Geometry
}

async function openSidebar(
  sandbox: Parameters<typeof coreAppEnv>[0],
  provider: { url: string },
  browser: Parameters<Parameters<typeof withWebapp>[1]>[2],
  pinned: number
): Promise<Page> {
  fs.writeFileSync(path.join(sandbox.hermesHome, 'SOUL.md'), 'General helper for routine tasks.\n')

  for (const name of AGENT_NAMES) {
    const home = path.join(sandbox.hermesHome, 'profiles', name)
    writeProviderHome(home, provider.url)
    fs.writeFileSync(path.join(home, 'SOUL.md'), `The ${name} agent.\n`)
  }

  seedPinnedChats(sandbox, pinned)

  const context = await browser.newContext({ colorScheme: 'dark', viewport: { width: 1280, height: 860 } })
  await context.addInitScript(() => {
    localStorage.setItem(
      'hermes.desktop.guidance.v1',
      JSON.stringify({ firstTimeSplash: 'seen', renameSplash: 'not_applicable' })
    )
    localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
  })

  const page = await context.newPage()
  await page.goto(webappLaunchLink(sandbox))
  await expect(composer(page)).toBeVisible({ timeout: 120_000 })
  await expect(page.locator('[data-slot="pinned-section"] .portal-session-row').first()).toBeVisible({ timeout: 60_000 })

  return page
}

async function createGroupChat(page: Page, index: number): Promise<void> {
  await page.getByRole('button', { name: 'New group chat', exact: true }).first().click()
  const dialog = page.getByRole('dialog', { name: /new group chat/i })

  for (const member of [AGENT_NAMES[index]!, AGENT_NAMES[index + 1]!]) {
    const label = member.charAt(0).toUpperCase() + member.slice(1)

    await dialog.getByText(label, { exact: true }).locator('xpath=ancestor::label').getByRole('checkbox').click()
  }

  await dialog.getByRole('textbox', { name: 'Group name' }).fill(`Group room ${index + 1}`)
  await dialog.getByRole('button', { name: 'Create group (2)' }).click()
  await expect(page.getByRole('textbox', { name: 'Group message', exact: true }).filter({ visible: true })).toBeVisible()
}

test('many pinned chats and group chats leave the Agents list two-fifths of the sidebar column', async () => {
  await withWebapp('sidebar-agents-floor', async (sandbox, provider, browser) => {
    const page = await openSidebar(sandbox, provider, browser, 40)

    try {
      for (let index = 0; index < 3; index++) {
        await createGroupChat(page, index)
      }

      await expect(page.locator('[data-slot="group-chats-section"] .portal-session-item')).toHaveCount(3)

      for (const height of WINDOW_HEIGHTS) {
        const g = await geometryAt(page, height)
        const note = `window ${height}px: ${JSON.stringify(g)}`

        // The Agents list keeps its share (or the old 6rem floor on a column too short for one).
        expect(g.agentsSection, note).toBeGreaterThanOrEqual(Math.max(AGENTS_FLOOR_PX, AGENTS_SHARE * g.column) - 1)
        // The three lists still fit the column: nothing spills past it.
        expect(g.agentsOverflow, note).toBeLessThanOrEqual(1)
        // Pinned and Group chats give way by scrolling, not by vanishing: each keeps a viewport.
        expect(g.pinnedViewport, note).toBeGreaterThan(0)
        expect(g.pinnedContent, note).toBeGreaterThan(g.pinnedViewport)
        expect(g.groupsViewport, note).toBeGreaterThan(0)
        // On a column that has the room, neither upper list is squeezed to a caption and a sliver.
        const rowOrMore = g.column >= ROOMY_COLUMN_PX ? ONE_ROW_PX : 1
        expect(g.pinnedViewport, note).toBeGreaterThanOrEqual(rowOrMore)
        expect(g.groupsViewport, note).toBeGreaterThanOrEqual(rowOrMore)
      }
    } finally {
      await page.context().close()
    }
  })
})

test('a light sidebar keeps its natural layout, and one pinned chat stays whole under group chats', async () => {
  await withWebapp('sidebar-agents-floor-light', async (sandbox, provider, browser) => {
    const page = await openSidebar(sandbox, provider, browser, 1)

    try {
      for (const height of WINDOW_HEIGHTS) {
        const g = await geometryAt(page, height)
        const note = `no group chats, window ${height}px: ${JSON.stringify(g)}`

        // Pinned shows its whole row, and no group chat section exists to share the column.
        expect(g.pinnedViewport, note).toBe(g.pinnedContent)
        expect(g.groupsSection, note).toBe(0)
        // The Agents section stays the flexible one: the column is Pinned, a gap and Agents.
        expect(g.agentsSection + g.pinnedSection, note).toBeGreaterThanOrEqual(g.column - 24)
        expect(g.agentsOverflow, note).toBeLessThanOrEqual(1)
      }

      for (let index = 0; index < 3; index++) {
        await createGroupChat(page, index)
      }

      for (const height of WINDOW_HEIGHTS) {
        const g = await geometryAt(page, height)
        const note = `3 group chats, window ${height}px: ${JSON.stringify(g)}`

        // The Agents share holds, and the one pinned chat is not clipped to make it.
        expect(g.agentsSection, note).toBeGreaterThanOrEqual(Math.max(AGENTS_FLOOR_PX, AGENTS_SHARE * g.column) - 1)
        expect(g.pinnedViewport, note).toBe(g.pinnedContent)
        expect(g.agentsOverflow, note).toBeLessThanOrEqual(1)
      }
    } finally {
      await page.context().close()
    }
  })
})
