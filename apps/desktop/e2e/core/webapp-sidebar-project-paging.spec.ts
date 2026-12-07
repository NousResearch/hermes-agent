import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { composer, coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'

interface CapturedRpc {
  id: string
  method: string
  params: Record<string, unknown>
  reply?: Record<string, unknown>
  replyBytes?: number
}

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

function seedLargeProject(sandbox: Parameters<typeof coreAppEnv>[0], repoDir: string, count: number): string {
  const script = `
import json, os, sqlite3
from pathlib import Path
from hermes_constants import set_hermes_home_override, reset_hermes_home_override
from hermes_cli import projects_db as pdb
from persistence_assembly import open_persistence, profile_scope

home = Path(os.environ["HERMES_HOME"])
repo = os.environ["SEED_REPO"]
count = int(os.environ["SEED_COUNT"])
token = set_hermes_home_override(home)
try:
    with pdb.connect_closing() as conn:
        proj = pdb.create_project(conn, name="Paged Project", folders=[repo])
        pid = proj if isinstance(proj, str) else proj.id
    with open_persistence(profile_scope(home=home)) as db:
        live_pid = int(os.environ["SEED_LIVE_PID"])
        db.coordination.try_acquire_turn_lease(
            session_id="paged-005",
            holder=f"canonical:{live_pid}:e2e",
            ttl_seconds=600.0,
        )
        conn = sqlite3.connect(str(home / "state.db"))
        try:
            base = 1_700_000_000.0
            for i in range(1, count + 1):
                sid = f"paged-{i:03d}"
                ts = base + float(i * 10)
                pinned = 1 if i == 2 else 0
                conn.execute(
                    "INSERT INTO sessions (id, source, model, started_at, last_activity_at, title, "
                    "message_count, tool_call_count, input_tokens, output_tokens, cwd, git_branch, "
                    "git_repo_root, project_id, pinned, archived) "
                    "VALUES (?, 'desktop', 'test-model', ?, ?, ?, 2, 0, 100, 50, ?, 'main', ?, ?, ?, 0)",
                    (sid, ts, ts, f"Paged Chat #{i:03d}", repo, repo, pid, pinned),
                )
                conn.execute(
                    "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                    (sid, f"seed message body for paged chat {i:03d} " + ("x" * 160), ts),
                )
            conn.commit()
        finally:
            conn.close()
    print(json.dumps({"projectId": pid}))
finally:
    reset_hermes_home_override(token)
`
  const out = runPythonSeed(sandbox, script, {
    SEED_COUNT: String(count),
    SEED_LIVE_PID: String(process.pid),
    SEED_REPO: repoDir
  })
  return (JSON.parse(out) as { projectId: string }).projectId
}

function insertFreshChats(
  sandbox: Parameters<typeof coreAppEnv>[0],
  repoDir: string,
  projectId: string,
  startIndex: number,
  count: number
): void {
  const script = `
import os, sqlite3
from pathlib import Path

home = Path(os.environ["HERMES_HOME"])
repo = os.environ["SEED_REPO"]
pid = os.environ["SEED_PID"]
start = int(os.environ["SEED_START"])
count = int(os.environ["SEED_COUNT"])
conn = sqlite3.connect(str(home / "state.db"))
try:
    base = 1_700_100_000.0
    for offset in range(count):
        i = start + offset
        sid = f"paged-{i:03d}"
        ts = base + float(offset * 10)
        conn.execute(
            "INSERT INTO sessions (id, source, model, started_at, last_activity_at, title, "
            "message_count, tool_call_count, input_tokens, output_tokens, cwd, git_branch, "
            "git_repo_root, project_id, pinned, archived) "
            "VALUES (?, 'desktop', 'test-model', ?, ?, ?, 2, 0, 100, 50, ?, 'main', ?, ?, 0, 0)",
            (sid, ts, ts, f"Paged Chat #{i:03d}", repo, repo, pid),
        )
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
            (sid, f"fresh mid-scroll chat {i:03d}", ts),
        )
    conn.commit()
finally:
    conn.close()
`
  runPythonSeed(sandbox, script, {
    SEED_COUNT: String(count),
    SEED_PID: projectId,
    SEED_REPO: repoDir,
    SEED_START: String(startIndex)
  })
}

function measureUnpagedBytes(sandbox: Parameters<typeof coreAppEnv>[0], projectId: string): {
  pagedTreeBytes: number
  pagedDrillBytes: number
  unpagedDrillBytes: number
} {
  const script = `
import json, os, sys
from pathlib import Path
from hermes_constants import set_hermes_home_override, reset_hermes_home_override
from tui_gateway import server

home = Path(os.environ["HERMES_HOME"])
pid = os.environ["SEED_PID"]
token = set_hermes_home_override(home)
prev_home, prev_db = server._hermes_home, server._db
server._hermes_home = home
server._db = None
try:
    tree = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "projects.tree", "params": {"per_project_limit": 25}})
    paged = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "projects.project_sessions", "params": {"project_id": pid, "limit": 25}})
    unpaged = server.handle_request({"jsonrpc": "2.0", "id": 3, "method": "projects.project_sessions", "params": {"project_id": pid}})
    sys.__stdout__.write(json.dumps({
        "pagedTreeBytes": len(json.dumps(tree).encode("utf-8")),
        "pagedDrillBytes": len(json.dumps(paged).encode("utf-8")),
        "unpagedDrillBytes": len(json.dumps(unpaged).encode("utf-8")),
    }) + "\\n")
    sys.__stdout__.flush()
finally:
    if server._db is not None:
        server._db.close()
    server._db = prev_db
    server._hermes_home = prev_home
    reset_hermes_home_override(token)
`
  return JSON.parse(runPythonSeed(sandbox, script, { SEED_PID: projectId })) as {
    pagedTreeBytes: number
    pagedDrillBytes: number
    unpagedDrillBytes: number
  }
}

test('Webapp sidebar pages 25 chats per project with stable cursors, shelf preservation, and legacy fallback', async () => {
  await withWebapp('sidebar-s4-paging', async (sandbox, _provider, browser) => {
    const repoDir = path.join(sandbox.root, 'paged-repo')
    fs.mkdirSync(path.join(repoDir, '.git'), { recursive: true })
    const projectId = seedLargeProject(sandbox, repoDir, 85)

    const wire = measureUnpagedBytes(sandbox, projectId)
    console.log(
      `[HADESK-355 wire] 85-chat project: paged projects.tree=${wire.pagedTreeBytes}B, paged project_sessions(25)=${wire.pagedDrillBytes}B vs unpaged project_sessions(85)=${wire.unpagedDrillBytes}B (${Math.round((1 - wire.pagedDrillBytes / wire.unpagedDrillBytes) * 100)}% shrink)`
    )
    expect(wire.pagedDrillBytes).toBeLessThan(wire.unpagedDrillBytes * 0.45)

    // ── Part 1: S4-capable gateway (normal Webapp boot) ─────────────────────
    const link = webappLaunchLink(sandbox)
    const context = await browser.newContext({
      reducedMotion: 'reduce',
      viewport: { width: 1360, height: 900 }
    })
    const page = await context.newPage()
    const rpcs: CapturedRpc[] = []
    const byId = new Map<string, CapturedRpc>()

    page.on('websocket', ws => {
      if (!ws.url().includes('/api/ws')) {
        return
      }
      ws.on('framesent', frame => {
        try {
          const msg = JSON.parse(String(frame.payload)) as { id?: string; method?: string; params?: Record<string, unknown> }
          if (msg.id && msg.method) {
            const entry: CapturedRpc = { id: String(msg.id), method: msg.method, params: msg.params ?? {} }
            rpcs.push(entry)
            byId.set(entry.id, entry)
          }
        } catch {
          /* ignore non-JSON */
        }
      })
      ws.on('framereceived', frame => {
        try {
          const text = String(frame.payload)
          const msg = JSON.parse(text) as { id?: string; result?: Record<string, unknown>; error?: Record<string, unknown> }
          if (msg.id && byId.has(String(msg.id))) {
            const entry = byId.get(String(msg.id))!
            entry.reply = msg as Record<string, unknown>
            entry.replyBytes = Buffer.byteLength(text, 'utf8')
          }
        } catch {
          /* ignore non-JSON */
        }
      })
    })

    await page.goto(link)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    // Verify capability handshake + paged projects.tree on the real wire.
    await expect
      .poll(
        () =>
          rpcs.find(
            r =>
              r.method === 'client.capabilities' &&
              (r.reply?.result as { project_sessions_paging?: boolean } | undefined)?.project_sessions_paging === true
          ),
        { timeout: 30_000 }
      )
      .toBeTruthy()

    await expect
      .poll(
        () =>
          rpcs.find(
            r =>
              r.method === 'projects.tree' &&
              r.params.per_project_limit === 25 &&
              Boolean(r.reply?.result)
          ),
        { timeout: 30_000 }
      )
      .toBeTruthy()

    const pagedTreeRpc = rpcs.find(
      r => r.method === 'projects.tree' && r.params.per_project_limit === 25 && Boolean(r.reply?.result)
    )!
    const treeProjects = ((pagedTreeRpc.reply?.result as { projects?: Array<Record<string, unknown>> })?.projects ?? [])
    const projectNode = treeProjects.find(p => p.id === projectId)!
    expect(projectNode).toBeTruthy()
    expect(projectNode.sessionCount).toBe(85)
    expect((projectNode.previewSessions as unknown[]).length).toBe(25)
    expect(projectNode.hasMore).toBe(true)
    expect(typeof projectNode.nextCursor).toBe('string')
    const shelfIds = ((projectNode.shelfSessions as Array<{ id: string }>) ?? []).map(s => s.id)
    expect(shelfIds).toEqual(expect.arrayContaining(['paged-002', 'paged-005']))

    const shotDir = process.env.HERMES_E2E_SCREENSHOT_DIR
    if (shotDir) {
      fs.mkdirSync(shotDir, { recursive: true })
    }

    // Verify exact total badge (84 = 85 total - 1 pinned) and pinned chat #002 visible even though deep on page 4!
    const projectRow = page.locator('[data-slot="portal-project-row"]').filter({ hasText: 'Paged Project' })
    await expect(projectRow).toBeVisible({ timeout: 30_000 })
    await expect(projectRow.locator('.portal-project-count')).toHaveText('84')
    await expect(page.getByText('Paged Chat #002')).toBeVisible({ timeout: 15_000 })
    if (shotDir) {
      await page.screenshot({ path: path.join(shotDir, '01-collapsed-badge-and-pinned.png') })
    }

    // Expand Paged Project: initial view shows 25 newest + running chat #005 + Load older button.
    await projectRow.click()
    const projectGroup = page.locator('[data-slot="portal-project-group"]').filter({ hasText: 'Paged Project' })
    const projectChatTitles = projectGroup.locator('.portal-project-chats .portal-session-title')
    await expect(projectGroup.getByText('Paged Chat #085')).toBeVisible({ timeout: 15_000 })
    await expect(projectGroup.getByText('Paged Chat #061')).toBeVisible()
    await expect(projectGroup.getByText('Paged Chat #005')).toBeVisible()
    await expect(projectGroup.getByText('Paged Chat #060')).toHaveCount(0)
    const titlesPage1 = await projectChatTitles.allInnerTexts()
    expect(titlesPage1).toHaveLength(26)
    expect(new Set(titlesPage1).size).toBe(26)
    const loadOlderBtn = projectGroup.locator('[data-slot="portal-project-load-older"]')
    await expect(loadOlderBtn).toBeVisible()
    if (shotDir) {
      await loadOlderBtn.scrollIntoViewIfNeeded()
      await page.screenshot({ path: path.join(shotDir, '02-page1-load-older.png') })
    }

    // Insert 2 brand-new chats mid-scroll BEFORE clicking "Load older" -> page 2 must NOT shift or duplicate!
    insertFreshChats(sandbox, repoDir, projectId, 86, 2)

    await loadOlderBtn.click()
    await expect(projectGroup.getByText('Paged Chat #060')).toBeVisible({ timeout: 15_000 })
    await expect(projectGroup.getByText('Paged Chat #036')).toBeVisible()
    if (shotDir) {
      await projectGroup.getByText('Paged Chat #060').scrollIntoViewIfNeeded()
      await page.screenshot({ path: path.join(shotDir, '03-after-load-older-page2.png') })
    }

    // Assert zero duplicate titles across rendered rows and verify cursor RPC was sent.
    const titlesAfterPage2 = await projectChatTitles.allInnerTexts()
    expect(new Set(titlesAfterPage2).size).toBe(titlesAfterPage2.length)
    expect(titlesAfterPage2).toHaveLength(51)
    expect(titlesAfterPage2).not.toContain('Paged Chat #086')
    expect(titlesAfterPage2).not.toContain('Paged Chat #087')
    const page2Rpc = rpcs.find(
      r => r.method === 'projects.project_sessions' && r.params.project_id === projectId && typeof r.params.cursor === 'string'
    )
    expect(page2Rpc).toBeTruthy()
    expect(page2Rpc?.params.limit).toBe(25)
    expect(page2Rpc?.replyBytes).toBeLessThan(wire.unpagedDrillBytes * 0.45)

    // Load remaining pages until Load older disappears (no duplicates!).
    await loadOlderBtn.click()
    await expect(projectGroup.getByText('Paged Chat #011')).toBeVisible({ timeout: 15_000 })
    await loadOlderBtn.click()
    await expect(projectGroup.getByText('Paged Chat #001')).toBeVisible({ timeout: 15_000 })
    await expect(loadOlderBtn).toHaveCount(0)

    const finalTitles = await projectChatTitles.allInnerTexts()
    expect(new Set(finalTitles).size).toBe(finalTitles.length)
    expect(finalTitles.length).toBeGreaterThanOrEqual(84)

    await context.close()

    // ── Part 2: Legacy unpaged gateway fallback (strip project_sessions_paging from capabilities) ──
    const legacyLink = webappLaunchLink(sandbox)
    const legacyContext = await browser.newContext({
      reducedMotion: 'reduce',
      viewport: { width: 1360, height: 900 }
    })
    const legacyPage = await legacyContext.newPage()
    const legacySent: Array<{ method: string; params: Record<string, unknown> }> = []
    const legacyErrors: unknown[] = []
    const capIds = new Set<string>()
    const helloIds = new Set<string>()

    await legacyPage.routeWebSocket(/\/api\/ws/, ws => {
      const serverWs = ws.connectToServer()
      ws.onMessage(raw => {
        if (typeof raw === 'string') {
          try {
            const msg = JSON.parse(raw) as { id?: string; method?: string; params?: Record<string, unknown> }
            if (msg.method) {
              legacySent.push({ method: msg.method, params: msg.params ?? {} })
              if (msg.method === 'client.capabilities' && msg.id) {
                capIds.add(String(msg.id))
              } else if (msg.method === 'client.hello' && msg.id) {
                helloIds.add(String(msg.id))
              }
            }
          } catch {
            /* ignore */
          }
        }
        serverWs.send(raw)
      })
      serverWs.onMessage(raw => {
        if (typeof raw === 'string') {
          try {
            const msg = JSON.parse(raw) as { id?: string; result?: Record<string, unknown>; error?: unknown }
            if (msg.error) {
              legacyErrors.push(msg.error)
            }
            if (msg.id && capIds.has(String(msg.id)) && msg.result) {
              const { project_sessions_paging: _stripped, ...rest } = msg.result
              ws.send(JSON.stringify({ ...msg, result: rest }))
              return
            }
            if (msg.id && helloIds.has(String(msg.id)) && msg.result) {
              const capResult = msg.result.capabilities_result
              if (capResult && typeof capResult === 'object') {
                const { project_sessions_paging: _stripped, ...restCaps } = capResult as Record<string, unknown>
                ws.send(JSON.stringify({ ...msg, result: { ...msg.result, capabilities_result: restCaps } }))
                return
              }
            }
          } catch {
            /* ignore */
          }
        }
        ws.send(raw)
      })
    })

    await legacyPage.goto(legacyLink)
    await expect(composer(legacyPage)).toBeVisible({ timeout: 120_000 })

    const legacyProjectRow = legacyPage.locator('[data-slot="portal-project-row"]').filter({ hasText: 'Paged Project' })
    await expect(legacyProjectRow).toBeVisible({ timeout: 30_000 })
    // 87 seeded total (85 + 2 fresh) minus 1 pinned = 86.
    await expect(legacyProjectRow.locator('.portal-project-count')).toHaveText('86')

    // Expand under legacy fallback -> sends unpaged projects.project_sessions (NO limit/cursor) and shows all rows without Load older.
    await legacyProjectRow.click()
    const legacyGroup = legacyPage.locator('[data-slot="portal-project-group"]').filter({ hasText: 'Paged Project' })
    await expect(legacyGroup.getByText('Paged Chat #001')).toBeVisible({ timeout: 20_000 })
    await expect(legacyGroup.locator('[data-slot="portal-project-load-older"]')).toHaveCount(0)

    const legacyTreeCalls = legacySent.filter(c => c.method === 'projects.tree')
    expect(legacyTreeCalls.length).toBeGreaterThan(0)
    expect(legacyTreeCalls.every(c => c.params.per_project_limit === undefined)).toBe(true)

    const legacyDrillCalls = legacySent.filter(c => c.method === 'projects.project_sessions')
    expect(legacyDrillCalls.length).toBeGreaterThan(0)
    expect(legacyDrillCalls.every(c => c.params.limit === undefined && c.params.cursor === undefined)).toBe(true)
    expect(legacyErrors).toEqual([])

    await legacyContext.close()
  })
})
