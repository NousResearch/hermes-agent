import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Locator, test } from '@playwright/test'

import { composer, coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'

interface CapturedRpc {
  id: string
  method: string
  params: Record<string, unknown>
  reply?: Record<string, unknown>
  replyBytes?: number
}

function rpcProjectSessionIds(rpc: CapturedRpc): string[] {
  const project = (rpc.reply?.result as { project?: { sessionIds?: string[] } } | undefined)?.project
  return Array.isArray(project?.sessionIds) ? project.sessionIds : []
}

async function readSidebarScrollTop(projectGroup: Locator): Promise<number> {
  return projectGroup.evaluate(el => {
    let scroller: HTMLElement | null = el.parentElement
    while (scroller) {
      const { overflowY } = getComputedStyle(scroller)
      if (overflowY === 'auto' || overflowY === 'scroll') {
        return scroller.scrollTop
      }
      scroller = scroller.parentElement
    }
    throw new Error('Scrollable sidebar ancestor not found')
  })
}

async function scrollSidebarTo(projectGroup: Locator, target: 'top' | 'bottom' | number): Promise<number> {
  return projectGroup.evaluate(
    (el, mode) =>
      new Promise<number>(resolve => {
        let scroller: HTMLElement | null = el.parentElement
        while (scroller) {
          const { overflowY } = getComputedStyle(scroller)
          if (overflowY === 'auto' || overflowY === 'scroll') {
            break
          }
          scroller = scroller.parentElement
        }
        if (!scroller) {
          throw new Error('Scrollable sidebar ancestor not found')
        }
        const maxTop = Math.max(0, scroller.scrollHeight - scroller.clientHeight)
        const nextTop = mode === 'top' ? 0 : mode === 'bottom' ? maxTop : Math.min(maxTop, Math.max(0, mode))
        scroller.scrollTop = nextTop
        scroller.dispatchEvent(new Event('scroll'))
        requestAnimationFrame(() => requestAnimationFrame(() => resolve(scroller!.scrollTop)))
      }),
    target
  )
}

// The sidebar's scrollTop and windowed padding across 30 consecutive frames, deduped: a list at
// rest yields one entry, a scroll-anchoring/virtualizer feedback loop yields one per frame.
async function sampleSidebarFrames(projectGroup: Locator): Promise<string[]> {
  return projectGroup.evaluate(
    el =>
      new Promise<string[]>(resolve => {
        let scroller: HTMLElement | null = el.parentElement
        while (scroller && !['auto', 'scroll'].includes(getComputedStyle(scroller).overflowY)) {
          scroller = scroller.parentElement
        }
        const frames: string[] = []
        let remaining = 30
        const tick = () => {
          const list = el.querySelector<HTMLElement>('[data-slot="windowed-rows"]')
          const frame = `scrollTop=${scroller?.scrollTop} paddingTop=${list?.style.paddingTop}`
          if (frames.at(-1) !== frame) {
            frames.push(frame)
          }
          if (--remaining > 0) {
            requestAnimationFrame(tick)
          } else {
            resolve(frames)
          }
        }
        requestAnimationFrame(tick)
      })
  )
}

async function collectVirtualizedProjectTitles(projectGroup: Locator): Promise<string[]> {
  const { clientHeight, scrollHeight } = await projectGroup.evaluate(el => {
    let scroller: HTMLElement | null = el.parentElement
    while (scroller) {
      const { overflowY } = getComputedStyle(scroller)
      if (overflowY === 'auto' || overflowY === 'scroll') {
        return { clientHeight: scroller.clientHeight, scrollHeight: scroller.scrollHeight }
      }
      scroller = scroller.parentElement
    }
    throw new Error('Scrollable sidebar ancestor not found')
  })

  const step = Math.max(120, Math.floor(clientHeight * 0.5))
  const maxTop = Math.max(0, scrollHeight - clientHeight)
  const seen = new Map<string, string>()
  const titleKeys = new Map<string, string>()

  for (let y = 0; ; y += step) {
    const target = y >= maxTop ? 'bottom' : y
    await scrollSidebarTo(projectGroup, target)
    const rows = await projectGroup.locator('.portal-project-chats [data-session-key]').evaluateAll(nodes =>
      nodes.map(node => ({
        key: (node as HTMLElement).dataset.sessionKey ?? '',
        title: node.querySelector('.portal-session-title')?.textContent?.trim() ?? ''
      }))
    )
    const frameTitles = rows.map(row => row.title)
    expect(new Set(frameTitles).size).toBe(frameTitles.length)
    for (const row of rows) {
      if (!row.key || !row.title) {
        continue
      }
      const existingKey = titleKeys.get(row.title)
      if (existingKey && existingKey !== row.key) {
        throw new Error(`Duplicate title "${row.title}" across distinct keys ${existingKey} and ${row.key}`)
      }
      titleKeys.set(row.title, row.key)
      seen.set(row.key, row.title)
    }
    if (y >= maxTop) {
      break
    }
  }

  return [...seen.values()]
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

/** A folder shows a few chats first: press Show more until every loaded one is listed. */
async function showAllLoaded(group: Locator): Promise<void> {
  const more = group.locator('.portal-session-more:not([data-load-more]):not(.portal-session-less)')
  await expect(group.locator('.portal-session-more[aria-busy="true"]')).toHaveCount(0, { timeout: 15_000 })

  while (await more.count()) {
    await more.click()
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

    // Expand Paged Project: a few newest chats and the running #005, then Show more lists the page of
    // 25, and only then Load older is offered.
    await projectRow.click()
    const projectGroup = page.locator('[data-slot="portal-project-group"]').filter({ hasText: 'Paged Project' })
    const projectChatTitles = projectGroup.locator('.portal-project-chats .portal-session-title')
    const loadOlderBtn = projectGroup.locator('.portal-project-chats [data-load-more]')
    await expect(projectGroup.getByText('Paged Chat #085')).toBeVisible({ timeout: 15_000 })
    await expect(projectGroup.getByText('Paged Chat #005')).toBeVisible()
    expect(await projectChatTitles.count()).toBeLessThan(26)
    await expect(loadOlderBtn).toHaveCount(0)
    await showAllLoaded(projectGroup)
    await expect(projectGroup.getByText('Paged Chat #061')).toBeVisible()
    await expect(projectGroup.getByText('Paged Chat #005')).toBeVisible()
    await expect(projectGroup.getByText('Paged Chat #060')).toHaveCount(0)
    const titlesPage1 = await projectChatTitles.allInnerTexts()
    expect(titlesPage1).toHaveLength(26)
    expect(new Set(titlesPage1).size).toBe(26)
    await expect(loadOlderBtn).toBeVisible()
    if (shotDir) {
      await loadOlderBtn.scrollIntoViewIfNeeded()
      await page.screenshot({ path: path.join(shotDir, '02-page1-load-older.png') })
    }

    await loadOlderBtn.click()
    await showAllLoaded(projectGroup)
    await expect(projectGroup.getByText('Paged Chat #060')).toBeVisible({ timeout: 15_000 })
    await expect(projectGroup.getByText('Paged Chat #036')).toBeVisible()

    // Insert 2 brand-new chats mid-scroll. They arrive on top: the last chats shown must not fold away for
    // them, and page 3 must not shift or duplicate.
    insertFreshChats(sandbox, repoDir, projectId, 86, 2)
    await expect(projectGroup.getByText('Paged Chat #086')).toBeVisible({ timeout: 15_000 })
    await expect(projectGroup.getByText('Paged Chat #087')).toBeVisible({ timeout: 15_000 })
    await expect(projectGroup.getByText('Paged Chat #036')).toBeVisible()
    await expect(loadOlderBtn).toBeVisible()
    if (shotDir) {
      await projectGroup.getByText('Paged Chat #060').scrollIntoViewIfNeeded()
      await page.screenshot({ path: path.join(shotDir, '03-after-load-older-page2.png') })
    }

    // Assert zero duplicate titles across rendered rows and the exact cursor page.
    await expect
      .poll(
        () =>
          rpcs.find(
            r =>
              r.method === 'projects.project_sessions' &&
              r.params.project_id === projectId &&
              typeof r.params.cursor === 'string' &&
              Boolean(r.reply?.result)
          ),
        { timeout: 15_000 }
      )
      .toBeTruthy()
    const page2Rpc = rpcs.find(
      r =>
        r.method === 'projects.project_sessions' &&
        r.params.project_id === projectId &&
        typeof r.params.cursor === 'string' &&
        Boolean(r.reply?.result)
    )!
    expect(page2Rpc.params.limit).toBe(25)
    expect(page2Rpc.replyBytes).toBeLessThan(wire.unpagedDrillBytes * 0.45)
    const page2Ids = rpcProjectSessionIds(page2Rpc)
    expect(page2Ids).toHaveLength(25)
    expect(page2Ids[0]).toBe('paged-060')
    expect(page2Ids[24]).toBe('paged-036')

    const expectedPage2Titles = [
      'Paged Chat #005',
      ...Array.from({ length: 50 }, (_, idx) => `Paged Chat #${String(36 + idx).padStart(3, '0')}`)
    ]
    const titlesAfterPage2 = await projectChatTitles.allInnerTexts()
    expect(new Set(titlesAfterPage2).size).toBe(titlesAfterPage2.length)
    for (const expectedTitle of expectedPage2Titles) {
      expect(titlesAfterPage2).toContain(expectedTitle)
    }
    const extraTitles = titlesAfterPage2.filter(title => !expectedPage2Titles.includes(title))
    expect(extraTitles.every(title => title === 'Paged Chat #086' || title === 'Paged Chat #087')).toBe(true)

    // Page 3 crosses WINDOW_ROWS_AT (60): WindowedRows must engage without resetting the sidebar's scrollTop.
    await loadOlderBtn.scrollIntoViewIfNeeded()
    const scrollTopBeforeCross = await readSidebarScrollTop(projectGroup)
    expect(scrollTopBeforeCross).toBeGreaterThan(200)
    await loadOlderBtn.click()
    await expect(projectGroup.locator('[data-slot="windowed-rows"]')).toBeVisible({ timeout: 15_000 })
    await expect(projectGroup.getByText('Paged Chat #035')).toBeVisible({ timeout: 15_000 })
    const scrollTopAfterCross = await readSidebarScrollTop(projectGroup)
    expect(scrollTopAfterCross).toBeGreaterThan(200)
    expect(Math.abs(scrollTopAfterCross - scrollTopBeforeCross)).toBeLessThan(120)
    expect(await projectChatTitles.count()).toBeLessThan(60)

    await showAllLoaded(projectGroup)
    await loadOlderBtn.scrollIntoViewIfNeeded()
    await expect(projectGroup.getByText('Paged Chat #011')).toBeVisible({ timeout: 15_000 })
    // Scrolled to the end of a windowed list, the sidebar comes to rest: browser scroll anchoring
    // and the virtualizer must not shove scrollTop back and forth every frame.
    await expect.poll(() => sampleSidebarFrames(projectGroup), { timeout: 10_000 }).toHaveLength(1)

    // Page 4 exhausts the project: Load older disappears and every chat is reachable by scrolling the virtualized list.
    await loadOlderBtn.click()
    await showAllLoaded(projectGroup)
    await expect(loadOlderBtn).toHaveCount(0, { timeout: 15_000 })
    await scrollSidebarTo(projectGroup, 'bottom')
    await expect(projectGroup.getByText('Paged Chat #001')).toBeVisible({ timeout: 15_000 })
    expect(await projectChatTitles.count()).toBeLessThan(84)

    const pagedRpcs = rpcs.filter(
      r =>
        r.method === 'projects.project_sessions' &&
        r.params.project_id === projectId &&
        typeof r.params.cursor === 'string' &&
        Boolean(r.reply?.result)
    )
    // The cursor stayed anchored past the chats inserted before page 3.
    expect(rpcProjectSessionIds(pagedRpcs[1])[0]).toBe('paged-035')
    const allCursorPageIds = pagedRpcs.flatMap(rpcProjectSessionIds)
    expect(allCursorPageIds).not.toContain('paged-086')
    expect(allCursorPageIds).not.toContain('paged-087')
    expect(new Set(allCursorPageIds).size).toBe(allCursorPageIds.length)

    const finalTitles = await collectVirtualizedProjectTitles(projectGroup)
    expect(new Set(finalTitles).size).toBe(finalTitles.length)
    expect(finalTitles.length).toBeGreaterThanOrEqual(84)
    expect(finalTitles).toContain('Paged Chat #085')
    expect(finalTitles).toContain('Paged Chat #035')
    expect(finalTitles).toContain('Paged Chat #011')
    expect(finalTitles).toContain('Paged Chat #005')
    expect(finalTitles).toContain('Paged Chat #001')
    expect(finalTitles).not.toContain('Paged Chat #002')

    // Show less folds back to the few newest and brings the folder's own row back into view.
    await projectGroup.getByRole('button', { name: 'Show less' }).click()
    await expect(projectRow).toBeInViewport()
    expect(await projectChatTitles.count()).toBeLessThan(26)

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

    // Expand under legacy fallback -> sends unpaged projects.project_sessions (NO limit/cursor) and shows all rows via WindowedRows without Load older.
    await legacyProjectRow.click()
    const legacyGroup = legacyPage.locator('[data-slot="portal-project-group"]').filter({ hasText: 'Paged Project' })
    // Wait for the unpaged answer: only that one holds this many chats, and none beyond (no plus).
    await expect(legacyGroup.getByRole('button', { name: /^Show more \([78]\d\)$/ })).toBeVisible({ timeout: 20_000 })
    await showAllLoaded(legacyGroup)
    await expect(legacyGroup.locator('[data-slot="windowed-rows"]')).toBeVisible({ timeout: 20_000 })
    await scrollSidebarTo(legacyGroup, 'top')
    await expect(legacyGroup.getByText('Paged Chat #087')).toBeVisible({ timeout: 20_000 })
    await expect(legacyGroup.locator('.portal-project-chats [data-load-more]')).toHaveCount(0)
    expect(await legacyGroup.locator('.portal-project-chats .portal-session-title').count()).toBeLessThan(86)
    await scrollSidebarTo(legacyGroup, 'bottom')
    await expect(legacyGroup.getByText('Paged Chat #001')).toBeVisible({ timeout: 20_000 })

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
