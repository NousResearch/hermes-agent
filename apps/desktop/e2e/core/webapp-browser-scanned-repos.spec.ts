import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { composer, coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'

function initGitRepo(dir: string): void {
  fs.mkdirSync(dir, { recursive: true })
  execFileSync('git', ['init', '-q'], { cwd: dir, timeout: 15_000 })
}

function seedManualProjectAndSession(
  sandbox: Parameters<typeof coreAppEnv>[0],
  manualDir: string,
  sessionRepoDir: string
): void {
  const script = `
import os, sqlite3
from pathlib import Path
from hermes_constants import set_hermes_home_override, reset_hermes_home_override
from hermes_cli import projects_db as pdb
from persistence_assembly import open_persistence, profile_scope

home = Path(os.environ["HERMES_HOME"])
manual_dir = os.environ["SEED_MANUAL_DIR"]
session_repo = os.environ["SEED_SESSION_REPO"]
token = set_hermes_home_override(home)
try:
    with pdb.connect_closing() as conn:
        pdb.create_project(conn, name="Manual Workspace", folders=[manual_dir])
    with open_persistence(profile_scope(home=home)) as db:
        list(db.sessions.distinct_session_cwds())
        conn = sqlite3.connect(str(home / "state.db"))
        try:
            ts = 1_700_000_000.0
            conn.execute(
                "INSERT INTO sessions (id, source, model, started_at, last_activity_at, title, "
                "message_count, tool_call_count, input_tokens, output_tokens, cwd, git_branch, "
                "git_repo_root, pinned, archived) "
                "VALUES ('sess-existing-1', 'desktop', 'mock-model', ?, ?, 'Existing Repo Chat', "
                "2, 0, 100, 50, ?, 'main', ?, 0, 0)",
                (ts, ts, session_repo, session_repo),
            )
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES ('sess-existing-1', 'user', 'hi', ?)",
                (ts,),
            )
            conn.commit()
        finally:
            conn.close()
finally:
    reset_hermes_home_override(token)
`
  execFileSync(process.env.HERMES_E2E_PYTHON || 'python3', ['-c', script], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env: {
      ...coreAppEnv(sandbox),
      SEED_MANUAL_DIR: manualDir,
      SEED_SESSION_REPO: sessionRepoDir
    },
    timeout: 60_000
  })
}

test('Webapp discovers server-scanned git repositories in Portal and Classic while preserving explicit/session repos and Settings', async () => {
  await withWebapp('browser-scanned-repos', async (sandbox, _provider, browser) => {
    const scanRoot = path.join(sandbox.home, 'scanned-repos')
    const scannedRepo = path.join(scanRoot, 'apollo-scanned-repo')
    const excludedRepo = path.join(scanRoot, 'vendor', 'ignored-vendor-repo')
    const manualDir = path.join(sandbox.home, 'manual-folder')
    const sessionRepo = path.join(sandbox.home, 'session-derived-repo')

    initGitRepo(scannedRepo)
    initGitRepo(excludedRepo)
    fs.mkdirSync(manualDir, { recursive: true })
    initGitRepo(sessionRepo)

    seedManualProjectAndSession(sandbox, manualDir, sessionRepo)

    // Configure desktop.repo_scan_* in the sandbox config using ~ paths so both
    // tilde expansion and server-side scanning are exercised end-to-end.
    const configPath = path.join(sandbox.hermesHome, 'config.yaml')
    const existingYaml = fs.readFileSync(configPath, 'utf8')

    fs.writeFileSync(
      configPath,
      `${existingYaml}\ndesktop:\n  repo_scan_enabled: true\n  repo_scan_roots:\n    - ~/scanned-repos\n  repo_scan_exclude_paths:\n    - ~/scanned-repos/vendor\n`
    )

    const link = webappLaunchLink(sandbox)
    const context = await browser.newContext({ reducedMotion: 'reduce', viewport: { width: 1280, height: 860 } })
    const page = await context.newPage()
    interface ScanResponseRecord {
      repos: string[]
      scanEnabled: boolean | null
      status: number
      url: string
    }

    const scanResponses: ScanResponseRecord[] = []

    page.on('response', async res => {
      const url = res.url()

      if (!url.includes('/api/chat/workspaces') || !url.includes('scan=1')) {
        return
      }

      let repos: string[] = []
      let scanEnabled: boolean | null = null

      try {
        const body = (await res.json()) as { repos?: Array<{ root?: string }>; scan_enabled?: boolean }

        repos = Array.isArray(body.repos) ? body.repos.map(r => String(r.root || '')) : []
        scanEnabled = typeof body.scan_enabled === 'boolean' ? body.scan_enabled : null
      } catch {
        // Response body unavailable on aborted navigations.
      }

      scanResponses.push({ repos, scanEnabled, status: res.status(), url })
    })

    // 1. Portal shell (default Webapp shell): boot warms + scans via GET /api/chat/workspaces?scan=1.
    await page.goto(link)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => page.evaluate(() => window.document.documentElement.dataset.shell ?? 'classic')).toBe(
      'portal'
    )
    await expect
      .poll(
        () =>
          scanResponses.some(
            entry => entry.status === 200 && entry.scanEnabled === true && entry.repos.some(r => r.endsWith('apollo-scanned-repo'))
          ),
        { timeout: 30_000 }
      )
      .toBe(true)

    // Open Command Palette (Ctrl+K) and verify the zero-session server-scanned repo surfaces
    // alongside the explicit project and session-derived repo, while excluded paths stay out.
    await page.keyboard.press('Control+k')
    const palette = page.getByRole('dialog')

    await expect(palette).toBeVisible({ timeout: 15_000 })
    await expect(palette.getByText('apollo-scanned-repo')).toBeVisible({ timeout: 15_000 })
    await expect(palette.getByText('Manual Workspace')).toBeVisible()
    await expect(palette.getByText('session-derived-repo')).toBeVisible()
    await expect(palette.getByText('ignored-vendor-repo')).toHaveCount(0)
    await page.keyboard.press('Escape')
    await expect(palette).toBeHidden({ timeout: 10_000 })

    // 2. Classic shell: Sidebar Filters -> Project submenu and Command Palette surface the
    // server-scanned repo too alongside explicit and session-derived projects.
    const origin = new URL(page.url()).origin

    await page.goto(`${origin}/?shell=classic#/`)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    await page.getByRole('button', { name: 'Filters' }).click()
    const projectSubmenuTrigger = page.getByRole('menuitem', { name: 'Project' })

    await expect(projectSubmenuTrigger).toBeVisible({ timeout: 15_000 })
    await projectSubmenuTrigger.hover()
    await expect(page.getByRole('menuitemcheckbox', { name: /apollo-scanned-repo/ })).toBeVisible({ timeout: 15_000 })
    await expect(page.getByRole('menuitemcheckbox', { name: /Manual Workspace/ })).toBeVisible()
    await expect(page.getByRole('menuitemcheckbox', { name: /session-derived-repo/ })).toBeVisible()
    await expect(page.getByRole('menuitemcheckbox', { name: /ignored-vendor-repo/ })).toHaveCount(0)
    await page.keyboard.press('Escape')

    // 3. Settings -> Workspace -> Projects preserves configured desktop.repo_scan_roots and
    // rescans on save so a newly added scan root immediately surfaces in browser Projects.
    const extraRoot = path.join(sandbox.home, 'extra-repos')
    const addedRepo = path.join(extraRoot, 'orion-added-repo')

    initGitRepo(addedRepo)
    await page.goto(`${origin}/#/settings?tab=config:workspace&page=projects`)
    await expect(page.getByRole('tab', { name: 'Projects & discovery', selected: true })).toBeVisible({
      timeout: 30_000
    })

    const rootsInput = page.getByRole('textbox', { name: 'comma-separated values' }).first()

    await expect(rootsInput).toHaveValue('~/scanned-repos', { timeout: 15_000 })

    await rootsInput.fill('~/scanned-repos, ~/extra-repos')
    await rootsInput.blur()
    // Wait for the post-save rescan carrying the newly configured root (distinct from any
    // background boot warm-up scan triggered before autosave persisted config.yaml).
    await expect
      .poll(
        () =>
          scanResponses.some(
            entry => entry.status === 200 && entry.scanEnabled === true && entry.repos.some(r => r.endsWith('orion-added-repo'))
          ),
        { timeout: 20_000 }
      )
      .toBe(true)

    await page.goto(`${origin}/#/`)
    await expect(composer(page)).toBeVisible({ timeout: 60_000 })
    await page.keyboard.press('Control+k')
    await expect(palette).toBeVisible({ timeout: 15_000 })
    await expect(palette.getByText('orion-added-repo')).toBeVisible({ timeout: 15_000 })
    await expect(palette.getByText('apollo-scanned-repo')).toBeVisible()
    await expect(palette.getByText('Manual Workspace')).toBeVisible()
    await expect(palette.getByText('session-derived-repo')).toBeVisible()
    await expect(palette.getByText('ignored-vendor-repo')).toHaveCount(0)
    await page.keyboard.press('Escape')

    // 4. Disabling Automatic Repository Discovery clears scanned repos while preserving explicit & session-derived repos.
    await page.goto(`${origin}/#/settings?tab=config:workspace&page=projects`)
    const discoverySwitch = page.getByRole('switch', { name: 'Automatic Repository Discovery' })

    await expect(discoverySwitch).toBeChecked({ timeout: 15_000 })
    await discoverySwitch.click()
    await expect(discoverySwitch).not.toBeChecked({ timeout: 10_000 })
    await expect
      .poll(() => scanResponses.some(entry => entry.status === 200 && entry.scanEnabled === false), {
        timeout: 20_000
      })
      .toBe(true)

    await page.goto(`${origin}/#/`)
    await expect(composer(page)).toBeVisible({ timeout: 60_000 })
    await page.keyboard.press('Control+k')
    await expect(palette).toBeVisible({ timeout: 15_000 })
    await expect(palette.getByText('Manual Workspace')).toBeVisible({ timeout: 15_000 })
    await expect(palette.getByText('session-derived-repo')).toBeVisible()
    await expect(palette.getByText('apollo-scanned-repo')).toHaveCount(0)
    await expect(palette.getByText('orion-added-repo')).toHaveCount(0)

    await context.close()
  })
})
