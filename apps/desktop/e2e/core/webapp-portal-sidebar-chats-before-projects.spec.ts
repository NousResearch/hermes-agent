/**
 * An agent's chats come before its project folders in the redesigned sidebar.
 *
 * An agent card used to list every active project folder first and its own chats after them, in one
 * scroller. With 5 folders the first chat was already out of sight on a short window, with 15 it was
 * out of sight on a tall one, and with 46 (a real install) it sat 2240 px down the list at every
 * window height. The chat budget cannot make up for it: it counts the folder rows and falls to its
 * 3-chat floor. A list with no upper bound belongs at the tail of a scroller, so the chats lead and
 * the folders follow. Folders stay reachable: scroll to the end of the list, then open one.
 *
 * Real Webapp, real gateway, real Chromium layout: only the model is faked. Chats and projects are
 * seeded into the sandbox the way `webapp-mobile-compact-chats-sidebar.spec.ts` does it. The shape is
 * a real install's: most folders hold a few chats, many hold none.
 */
import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Locator, type Page, test } from '@playwright/test'

import { composer, coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp, writeProviderHome } from './harness'

const AGENT_NAMES = ['analyst', 'writer', 'reviewer', 'programmer', 'designer', 'tutor', 'planner', 'scout', 'editor']
/** Chats per project, cycled: a few busy folders, several with one or two, many empty. */
const PER_PROJECT = [1, 7, 7, 3, 1, 0, 2, 0, 0, 0, 0, 5, 1]
const LOOSE_CHATS = 40
/** One chat row (2.5rem): the Agents scroller must show a whole one, not a sliver. */
const CHAT_ROW_PX = 40
/** The agent chat cap: at least this many stored chats show before "Show more", whatever the window. */
const AGENT_CHAT_CAP = 3

interface AgentList {
  agentsSection: number
  chatBeforeFolder: boolean | null
  /** The caption between the chats and the folders: its text, and whether it sits wholly between them. */
  label: { between: boolean; inView: boolean; text: string } | null
  column: number
  firstChatTop: null | number
  folders: number
  storedChats: number
  storedInView: number
  viewport: number
}

function seed(sandbox: Parameters<typeof coreAppEnv>[0], projects: number): void {
  const script = `
import os, sqlite3
from pathlib import Path
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from hermes_cli import projects_db as pdb
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope

home = Path(os.environ["HERMES_HOME"])
repos = Path(os.environ["SEED_REPOS"])
per = [int(x) for x in os.environ["SEED_PER"].split(",")]
scope_handle = set_hermes_home_override(home)
try:
    plan = []
    with pdb.connect_closing() as conn:
        for i in range(int(os.environ["SEED_PROJECTS"])):
            repo = repos / f"repo-{i:02d}"
            repo.mkdir(parents=True, exist_ok=True)
            proj = pdb.create_project(conn, name=f"Project {i:02d}", folders=[str(repo)])
            pid = proj if isinstance(proj, str) else proj.id
            for j in range(per[i % len(per)]):
                plan.append((f"proj{i:02d}-chat-{j}", f"Project {i:02d} chat {j}", str(repo), pid))
    for k in range(int(os.environ["SEED_LOOSE"])):
        plan.append((f"loose-chat-{k:03d}", f"Recent chat {k:03d}", None, None))
    with open_persistence(profile_scope(home=home)) as db:
        for sid_str, title, _cwd, _pid in plan:
            sid = SessionId(sid_str)
            db.sessions.create(NewSession(session_id=sid, source="desktop", model="mock-model"))
            db.sessions.set_title(sid, title)
            db.messages.append_batch(sid, [
                NewMessage.from_live({"role": "user", "content": f"Synthetic user message for {title}"}),
                NewMessage.from_live({"role": "assistant", "content": f"Synthetic assistant reply for {title}"}),
            ])
    conn = sqlite3.connect(str(home / "state.db"))
    try:
        for sid_str, _title, cwd, pid in plan:
            if pid:
                conn.execute(
                    "UPDATE sessions SET cwd = ?, git_branch = 'main', git_repo_root = ?, project_id = ? WHERE id = ?",
                    (cwd, cwd, pid, sid_str),
                )
        conn.execute("UPDATE sessions SET pinned = 1 WHERE id = 'loose-chat-000'")
        conn.commit()
    finally:
        conn.close()
finally:
    reset_hermes_home_override(scope_handle)
`
  const reposDir = path.join(sandbox.root, 'seed-repos')
  fs.mkdirSync(reposDir, { recursive: true })
  execFileSync(process.env.HERMES_E2E_PYTHON || 'python3', ['-c', script], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env: {
      ...coreAppEnv(sandbox),
      SEED_LOOSE: String(LOOSE_CHATS),
      SEED_PER: PER_PROJECT.join(','),
      SEED_PROJECTS: String(projects),
      SEED_REPOS: reposDir
    },
    timeout: 120_000
  })
}

async function agentList(page: Page): Promise<AgentList> {
  return page.evaluate(() => {
    const scroller = document.querySelector<HTMLElement>('[data-slot="agent-section"] .portal-section-scroll')!
    const view = scroller.getBoundingClientRect()

    const chats = Array.from(
      document.querySelectorAll<HTMLElement>('[data-slot="agent-section"] .portal-agent-sessions .portal-session-row')
    ).filter(row => !row.closest('.portal-agent-projects') && row.dataset.provisional !== 'true')

    const folders = Array.from(document.querySelectorAll<HTMLElement>('[data-slot="portal-project-group"]'))
    const inView = (el: HTMLElement) => el.getBoundingClientRect().top >= view.top - 1 && el.getBoundingClientRect().bottom <= view.bottom + 1
    const first = chats[0]
    const last = chats.at(-1)
    const caption = document.querySelector<HTMLElement>('[data-slot="portal-agent-projects-label"]')

    const label = caption
      ? {
          between:
            Boolean(last && last.compareDocumentPosition(caption) & Node.DOCUMENT_POSITION_FOLLOWING) &&
            Boolean(folders[0] && caption.compareDocumentPosition(folders[0]) & Node.DOCUMENT_POSITION_FOLLOWING) &&
            caption.getBoundingClientRect().top >= (last?.getBoundingClientRect().bottom ?? 0) - 1 &&
            caption.getBoundingClientRect().bottom <= (folders[0]?.getBoundingClientRect().top ?? 0) + 1,
          inView: inView(caption),
          text: caption.textContent ?? ''
        }
      : null

    return {
      agentsSection: Math.round(document.querySelector('[data-slot="agent-section"]')!.getBoundingClientRect().height),
      column: Math.round(document.querySelector('.portal-sidebar-sections')!.getBoundingClientRect().height),
      chatBeforeFolder:
        first && folders[0] ? Boolean(first.compareDocumentPosition(folders[0]) & Node.DOCUMENT_POSITION_FOLLOWING) : null,
      label,
      firstChatTop: first ? Math.round(first.getBoundingClientRect().top - view.top + scroller.scrollTop) : null,
      folders: folders.length,
      storedChats: chats.length,
      storedInView: chats.filter(inView).length,
      viewport: scroller.clientHeight
    }
  })
}

/** The list at one window height, read once three readings in a row, 250 ms apart, agree. */
async function agentListAt(page: Page, height: number): Promise<AgentList> {
  await page.setViewportSize({ width: 1280, height })
  let readings: string[] = []

  await expect
    .poll(
      async () => {
        readings = [...readings, JSON.stringify(await agentList(page))].slice(-3)

        return readings.length === 3 && readings.every(reading => reading === readings[0])
      },
      { intervals: [250] }
    )
    .toBe(true)

  return JSON.parse(readings[0]!) as AgentList
}

/** Whether the element sits wholly inside the Agents scroller's visible part. */
async function inAgentsView(target: Locator): Promise<boolean> {
  return target.evaluate(el => {
    const view = document.querySelector('[data-slot="agent-section"] .portal-section-scroll')!.getBoundingClientRect()
    const box = el.getBoundingClientRect()

    return box.top >= view.top - 1 && box.bottom <= view.bottom + 1
  })
}

async function openSidebar(
  sandbox: Parameters<typeof coreAppEnv>[0],
  provider: { url: string },
  browser: Parameters<Parameters<typeof withWebapp>[1]>[2],
  projects: number,
  agentNames: readonly string[] = AGENT_NAMES
): Promise<Page> {
  fs.writeFileSync(path.join(sandbox.hermesHome, 'SOUL.md'), 'General helper for routine tasks.\n')

  for (const name of agentNames) {
    const home = path.join(sandbox.hermesHome, 'profiles', name)
    writeProviderHome(home, provider.url)
    fs.writeFileSync(path.join(home, 'SOUL.md'), `The ${name} agent.\n`)
  }

  seed(sandbox, projects)

  const context = await browser.newContext({ colorScheme: 'dark', viewport: { width: 1280, height: 860 } })
  await context.addInitScript(() => {
    localStorage.setItem(
      'hermes.desktop.guidance.v1',
      JSON.stringify({ checkIn: 'dismissed', firstTimeSplash: 'seen', renameSplash: 'not_applicable', usageStatsOffer: 'cleared' })
    )
    localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
  })

  const page = await context.newPage()
  await page.goto(webappLaunchLink(sandbox))
  await expect(composer(page)).toBeVisible({ timeout: 120_000 })
  await expect(page.locator('[data-slot="portal-project-group"]').first()).toBeVisible({ timeout: 90_000 })
  await page.getByRole('button', { name: 'No thanks' }).click({ timeout: 8000 }).catch(() => undefined)
  // The usage offer leaves the sidebar a moment after the click, and its height is not the layout under test.
  await expect(page.locator('.portal-usage-offer')).toHaveCount(0)

  return page
}

test('an agent with 46 project folders lists its chats first, and every folder is still reachable', async () => {
  await withWebapp('sidebar-chats-before-projects', async (sandbox, provider, browser) => {
    const page = await openSidebar(sandbox, provider, browser, 46)

    try {
      for (const height of [860, 1000, 1200]) {
        const list = await agentListAt(page, height)
        const note = `window ${height}px: ${JSON.stringify(list)}`

        expect(list.folders, note).toBe(46)
        // No folder stands between the card and its chats.
        expect(list.chatBeforeFolder, note).toBe(true)
        // The first chat starts inside the first screen of the list, a whole row of it.
        expect(list.firstChatTop! + CHAT_ROW_PX, note).toBeLessThanOrEqual(list.viewport)
        // The chat cap's worth of stored chats is in view without a scroll.
        expect(list.storedInView, note).toBeGreaterThanOrEqual(AGENT_CHAT_CAP)
        // A caption tells the folders from the chats, sits between them, and is in view: the folders are there.
        expect(list.label, note).toEqual({ between: true, inView: true, text: 'Projects' })
      }

      // The folders follow the chats: the last one is a scroll away, and a folder opens to its chats.
      const scroller = page.locator('[data-slot="agent-section"] .portal-section-scroll')
      await scroller.evaluate(el => void (el.scrollTop = el.scrollHeight))
      const last = page.locator('[data-slot="portal-project-item"]').filter({ hasText: 'Project 45' })
      await expect.poll(() => inAgentsView(last)).toBe(true)

      await scroller.evaluate(el => void (el.scrollTop = 0))
      await page.locator('[data-slot="portal-project-item"]').filter({ hasText: 'Project 01' }).first().click()
      await expect(page.getByText('Project 01 chat 6', { exact: true })).toBeVisible()
    } finally {
      await page.context().close()
    }
  })
})

test('a few folders still show whole beside the chats, the chats first', async () => {
  await withWebapp('sidebar-chats-before-few-projects', async (sandbox, provider, browser) => {
    const page = await openSidebar(sandbox, provider, browser, 3)

    try {
      const list = await agentListAt(page, 1000)
      const note = `3 folders, window 1000px: ${JSON.stringify(list)}`

      expect(list.folders, note).toBe(3)
      expect(list.chatBeforeFolder, note).toBe(true)
      expect(list.storedInView, note).toBeGreaterThanOrEqual(AGENT_CHAT_CAP)
      expect(list.label, note).toEqual({ between: true, inView: true, text: 'Projects' })

      // All three folders are in view below the chats: nothing was traded away for the order.
      const folders = page.locator('[data-slot="portal-project-item"]')
      await expect(folders).toHaveCount(3)

      for (let index = 0; index < 3; index++) {
        expect(await inAgentsView(folders.nth(index)), `folder ${index} in view`).toBe(true)
      }
    } finally {
      await page.context().close()
    }
  })
})

test('with room to spare the chats grow, and the caption and every folder under them still show whole', async () => {
  await withWebapp('sidebar-chats-before-few-projects-roomy', async (sandbox, provider, browser) => {
    // One agent, so the chat cap grows with the window: the chats must leave the caption and the folders their room.
    const page = await openSidebar(sandbox, provider, browser, 3, [])

    try {
      for (const height of [860, 1000, 1200]) {
        const list = await agentListAt(page, height)
        const note = `1 agent, 3 folders, window ${height}px: ${JSON.stringify(list)}`

        expect(list.chatBeforeFolder, note).toBe(true)
        expect(list.label, note).toEqual({ between: true, inView: true, text: 'Projects' })

        if (height > 860) {
          expect(list.storedInView, note).toBeGreaterThan(AGENT_CHAT_CAP)
        }

        const folders = page.locator('[data-slot="portal-project-item"]')
        await expect(folders).toHaveCount(3)

        for (let index = 0; index < 3; index++) {
          expect(await inAgentsView(folders.nth(index)), `${note}: folder ${index} in view`).toBe(true)
        }
      }
    } finally {
      await page.context().close()
    }
  })
})
