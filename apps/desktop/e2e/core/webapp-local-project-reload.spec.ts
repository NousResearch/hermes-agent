import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'

const AGENT_PROJECTS_KEY = 'hermes.desktop.portalSidebar.agentProjects.v1'
const DETACHED_SESSIONS_KEY = 'hermes.desktop.portalSidebar.detachedSessions.v1'
const LOCAL_PROJECT_ID = 'proj_local_scratchpad'

function runPythonSeed(
  sandbox: Parameters<typeof coreAppEnv>[0],
  script: string,
  extraEnv: Record<string, string> = {}
): string {
  return execFileSync(process.env.HERMES_E2E_PYTHON || 'python3', ['-c', script], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env: { ...coreAppEnv(sandbox), ...extraEnv },
    timeout: 60_000
  }).trim()
}

function seedFixture(sandbox: Parameters<typeof coreAppEnv>[0], repoDir: string): void {
  const script = `
import os, sqlite3, time
from pathlib import Path
from gateway.owner_identity import host_owner_subject
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from hermes_cli import projects_db as pdb
from persistence_assembly import open_persistence, profile_scope

home = Path(os.environ["HERMES_HOME"])
repo = os.environ["SEED_REPO"]
owner_subject = host_owner_subject()
now = time.time()
token = set_hermes_home_override(home)
try:
    with pdb.connect_closing() as conn:
        proj = pdb.create_project(conn, name="Archive", folders=[repo])
        archive_pid = proj if isinstance(proj, str) else proj.id
    with open_persistence(profile_scope(home=home)) as db:
        db.sessions.get("__init__")
        conn = sqlite3.connect(str(home / "state.db"))
        try:
            def insert_chat(sid, title, ts, cwd=None, repo_root=None, pid=None):
                conn.execute(
                    "INSERT INTO sessions (id, source, user_id, model, started_at, last_activity_at, title, "
                    "message_count, tool_call_count, input_tokens, output_tokens, cwd, git_branch, "
                    "git_repo_root, project_id, pinned, archived) "
                    "VALUES (?, 'desktop', ?, 'mock-model', ?, ?, ?, 2, 0, 100, 50, ?, 'main', ?, ?, 0, 0)",
                    (sid, owner_subject, ts, ts, title, cwd, repo_root, pid),
                )
                conn.execute(
                    "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                    (sid, f"Seed note for {title}", ts),
                )

            # 30 recent chats in backend Archive + 24 recent loose chats = 54 newer chats,
            # pushing everything older past SIDEBAR_SESSIONS_PAGE_SIZE (50).
            for i in range(1, 31):
                insert_chat(f"arch-{i:03d}", f"Archive Chat #{i:02d}", now - 60 - (31 - i) * 30, repo, repo, archive_pid)
            for i in range(1, 25):
                insert_chat(f"loose-{i:03d}", f"Loose Note #{i:02d}", now - 1500 - (25 - i) * 30)

            # Position 25 among unprojected chats (outside $sessions page 1, inside __no_project__ previewSessions).
            insert_chat("loose-preview-25", "Team offsite notes", now - 4000)

            # Positions 26..28 among unprojected chats (outside BOTH $sessions AND __no_project__ previewSessions).
            insert_chat("local-older-1", "Quarterly roadmap draft", now - 7000)
            insert_chat("local-older-2", "Sprint retro notes", now - 7100)
            insert_chat("local-older-3", "Release checklist", now - 7200)
            conn.commit()
        finally:
            conn.close()
finally:
    reset_hermes_home_override(token)
`
  runPythonSeed(sandbox, script, { SEED_REPO: repoDir })
}

test('collapsed local-only project counts older chats without fetching, reconciles 404s, and keeps detached older chats across reload', async () => {
  await withWebapp('local-project-reload', async (sandbox, _provider, browser) => {
    const repoDir = path.join(sandbox.root, 'archive-repo')
    fs.mkdirSync(path.join(repoDir, '.git'), { recursive: true })
    seedFixture(sandbox, repoDir)
    seedUiPreferences(
      sandbox.hermesHome,
      {
        ...DISCOVERY_SPLASHES_SEEN,
        'hermes-desktop-mode-v1': 'dark',
        'hermes-desktop-tips-enabled-v1': 'false',
        'hermes.desktop.guidance.v1': JSON.stringify({
          firstTimeSplash: 'seen',
          renameSplash: 'not_applicable',
          usageStatsOffer: 'cleared'
        })
      },
      { overwrite: true }
    )

    const link = webappLaunchLink(sandbox)
    const context = await browser.newContext({
      reducedMotion: 'reduce',
      viewport: { width: 1280, height: 860 }
    })
    const page = await context.newPage()
    const sessionDetailRequests: string[] = []
    const pageErrors: string[] = []
    let treeResponses = 0

    page.on('pageerror', err => pageErrors.push(err.message))
    page.on('websocket', ws => {
      if (!ws.url().includes('/api/ws')) {
        return
      }
      const treeIds = new Set<string>()
      ws.on('framesent', frame => {
        try {
          const msg = JSON.parse(String(frame.payload)) as { id?: string; method?: string }
          if (msg.id && msg.method === 'projects.tree') {
            treeIds.add(String(msg.id))
          }
        } catch {
          /* ignore */
        }
      })
      ws.on('framereceived', frame => {
        try {
          const msg = JSON.parse(String(frame.payload)) as { id?: string; result?: unknown }
          if (msg.id && treeIds.delete(String(msg.id)) && msg.result) {
            treeResponses += 1
          }
        } catch {
          /* ignore */
        }
      })
    })
    page.on('request', req => {
      if (req.method() !== 'GET') {
        return
      }
      const match = req.url().match(/\/api\/sessions\/([^/?#]+)(?:[?#]|$)/)
      if (match && !['search', 'stats', 'sidebar'].includes(match[1])) {
        sessionDetailRequests.push(decodeURIComponent(match[1]))
      }
    })

    await page.goto(link)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    // Seed collapsed local-only project with 3 older live chats + 1 deleted stale ID, then reload cleanly.
    await page.evaluate(
      ({ key, projectId }) => {
        localStorage.setItem(
          key,
          JSON.stringify({
            '[null,"default"]': {
              projects: [{ createdAt: Date.now(), id: projectId, name: 'Scratchpad' }],
              sessionProject: {
                'local-deleted-gone': projectId,
                'local-older-1': projectId,
                'local-older-2': projectId,
                'local-older-3': projectId
              }
            }
          })
        )
      },
      { key: AGENT_PROJECTS_KEY, projectId: LOCAL_PROJECT_ID }
    )

    sessionDetailRequests.length = 0
    treeResponses = 0
    await page.reload()
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => treeResponses, { timeout: 30_000 }).toBeGreaterThan(0)

    // 1. Collapsed local-only project shows persisted count immediately with zero by-id fetches.
    const scratchpadRow = page.locator('[data-slot="portal-project-row"]').filter({ hasText: 'Scratchpad' })
    const archiveRow = page.locator('[data-slot="portal-project-row"]').filter({ hasText: 'Archive' })
    await expect(archiveRow).toBeVisible({ timeout: 30_000 })
    await expect(scratchpadRow).toBeVisible({ timeout: 30_000 })
    await expect(scratchpadRow.locator('.portal-project-count')).toHaveText('4')
    expect(sessionDetailRequests.filter(id => id.startsWith('local-'))).toEqual([])
    expect(sessionDetailRequests).not.toContain('loose-preview-25')

    const expandLooseChatsUntil = async (title: string) => {
      const target = page.getByRole('button', { exact: true, name: title })
      const foldShowMore = page.locator('button.portal-session-more:not([data-load-more])').filter({ hasText: 'Show more' })
      const deadline = Date.now() + 15_000

      while (Date.now() < deadline) {
        if ((await target.count()) > 0) {
          await target.scrollIntoViewIfNeeded()
          return
        }
        if ((await foldShowMore.count()) > 0) {
          await foldShowMore.first().scrollIntoViewIfNeeded()
          await foldShowMore.first().click()
        } else {
          await page.waitForTimeout(150)
        }
      }
    }

    // 2. Older unprojected chat inside __no_project__.previewSessions is reachable after reload with zero getSession calls.
    await expandLooseChatsUntil('Team offsite notes')
    await expect(page.getByRole('button', { exact: true, name: 'Team offsite notes' })).toBeVisible({ timeout: 15_000 })
    expect(sessionDetailRequests).not.toContain('loose-preview-25')

    // 3. Expanding Scratchpad fetches by-id, shows all 3 live older chats, and prunes the 404 stale ID.
    await scratchpadRow.scrollIntoViewIfNeeded()
    await scratchpadRow.click()
    const scratchpadGroup = page.locator('[data-slot="portal-project-group"]').filter({ hasText: 'Scratchpad' })
    await expect(scratchpadGroup.getByText('Quarterly roadmap draft')).toBeVisible({ timeout: 20_000 })
    await expect(scratchpadGroup.getByText('Sprint retro notes')).toBeVisible()
    await expect(scratchpadGroup.getByText('Release checklist')).toBeVisible()
    await expect(scratchpadRow.locator('.portal-project-count')).toHaveText('3')

    await expect
      .poll(async () => {
        const raw = await page.evaluate(k => localStorage.getItem(k), AGENT_PROJECTS_KEY)
        const parsed = raw ? (JSON.parse(raw) as Record<string, { sessionProject?: Record<string, string> }>) : {}
        return Object.prototype.hasOwnProperty.call(parsed['[null,"default"]']?.sessionProject ?? {}, 'local-deleted-gone')
      })
      .toBe(false)

    // 4. Detach an older chat from Scratchpad -> immediately carried into loose chats, not dropped.
    const releaseRow = scratchpadGroup.locator('[data-session-key]').filter({ hasText: 'Release checklist' })
    await releaseRow.hover()
    await releaseRow.getByRole('button', { name: /Release checklist/ }).last().click()
    const moveToProject = page.getByRole('menuitem', { name: 'Move to project' })
    await expect(moveToProject).toBeVisible({ timeout: 10_000 })
    await moveToProject.hover()
    const removeFromProject = page.getByRole('menuitem', { name: 'Remove from project' })
    if (!(await removeFromProject.isVisible().catch(() => false))) {
      await moveToProject.click()
    }
    await expect(removeFromProject).toBeVisible({ timeout: 10_000 })
    await removeFromProject.click()

    await expect(scratchpadRow.locator('.portal-project-count')).toHaveText('2', { timeout: 15_000 })
    await expect(scratchpadGroup.getByText('Release checklist')).toHaveCount(0)
    await expandLooseChatsUntil('Release checklist')
    await expect(page.getByRole('button', { exact: true, name: 'Release checklist' })).toBeVisible({ timeout: 15_000 })

    // Collapse Scratchpad, verify detached ID persisted, and reload the page.
    await scratchpadRow.scrollIntoViewIfNeeded()
    await scratchpadRow.click()
    await expect
      .poll(async () => {
        const raw = await page.evaluate(k => localStorage.getItem(k), DETACHED_SESSIONS_KEY)
        const parsed = raw ? (JSON.parse(raw) as Record<string, string[]>) : {}
        return parsed['[null,"default"]'] ?? []
      })
      .toContain('local-older-3')

    sessionDetailRequests.length = 0
    treeResponses = 0
    await page.reload()
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => treeResponses, { timeout: 30_000 }).toBeGreaterThan(0)

    // 5. After reload: collapsed Scratchpad keeps count=2 with ZERO local-older-1/2 fetches,
    //    while Release checklist revalidates by-id and stays reachable in loose chats!
    const reloadedScratchpad = page.locator('[data-slot="portal-project-row"]').filter({ hasText: 'Scratchpad' })
    await expect(reloadedScratchpad).toBeVisible({ timeout: 30_000 })
    await expect(reloadedScratchpad.locator('.portal-project-count')).toHaveText('2')

    await expandLooseChatsUntil('Release checklist')
    await expect(page.getByRole('button', { exact: true, name: 'Release checklist' })).toBeVisible({ timeout: 20_000 })
    expect(sessionDetailRequests).toContain('local-older-3')
    expect(sessionDetailRequests).not.toContain('local-older-1')
    expect(sessionDetailRequests).not.toContain('local-older-2')
    expect(pageErrors).toEqual([])

    await context.close()
  })
})
