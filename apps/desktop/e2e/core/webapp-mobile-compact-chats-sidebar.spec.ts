/**
 * HADESK-607: Compact (<640px) & touch usability of the Portal Chats sheet:
 * - Webapp UI scale (>100%) stays within the viewport and keeps the dismiss scrim tappable.
 * - "Chats" header never collides with Mark all read + Filter + Search on compact widths.
 * - Touch machine header yields the hidden "Connected" text reserve back to the machine name.
 * - Touch project rows expose the project menu (carrying New chat) without hover.
 * - Tapping a chat (including the already-open chat) dismisses the narrow sidebar drawer.
 * - Wide (>=1024px) desktop layout keeps desktop header spacing and status reserve unchanged.
 */

import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'

test('short touch columns keep a pinned row clear of the resize target', async ({ browser }) => {
  const page = await browser.newPage({ hasTouch: true })
  const header = '<div class="portal-section-header"><button class="portal-section-title">Title</button></div>'
  await page.setContent(`
    <html data-shell="portal" data-hermes-desktop-host="browser">
    <style>* { box-sizing: border-box; padding: 0; border: 0 }</style>
    <div class="portal-sidebar"><div class="portal-sidebar-sections" style="height:220px">
      <section class="portal-section" data-slot="pinned-section" data-open="true">
        ${header}
        <div class="portal-section-scroll" style="overflow-y:auto"><div class="portal-session-row">Pin</div></div>
        <div class="portal-pinned-resize"></div>
      </section>
      <section class="portal-section" data-slot="agent-section">${header}</section>
    </div></div></html>`)
  for (const file of ['redesign/tokens/space.css', 'redesign/tokens/sidebar.css', 'chat/sidebar/portal/portal-sidebar.css']) {
    await page.addStyleTag({ path: path.join(REPO_ROOT, 'apps/desktop/src/app', file) })
  }
  const row = page.locator('.portal-session-row')
  expect(await page.locator('.portal-section-scroll').evaluate(el => el.clientHeight)).toBeGreaterThanOrEqual(44)
  await expect(row).toBeInViewport({ ratio: 1 })
  expect(await page.locator('.portal-pinned-resize').evaluate(el => el.clientHeight)).toBe(44)
  await page.locator('[data-slot="agent-section"]').scrollIntoViewIfNeeded()
  await expect(page.locator('[data-slot="agent-section"]')).toBeInViewport({ ratio: 1 })
  await page.close()
})

const GUIDANCE_SEEN = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

function seedMobileSidebarData(sandbox: Parameters<typeof coreAppEnv>[0], repoDir: string): void {
  fs.mkdirSync(repoDir, { recursive: true })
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
repo = os.environ["SEED_REPO"]
token = set_hermes_home_override(home)
try:
    with pdb.connect_closing() as conn:
        proj = pdb.create_project(conn, name="Alpha Workspace", folders=[repo])
        pid = proj if isinstance(proj, str) else proj.id
    rows = [
        ("mobile-chat-001", "Release checklist", 1),
        ("mobile-chat-002", "Build diagnostics", 1),
        ("mobile-chat-003", "Inspect mobile layout", 0),
    ]
    with open_persistence(profile_scope(home=home)) as db:
        for sid_str, title, _pinned in rows:
            sid = SessionId(sid_str)
            db.sessions.create(NewSession(session_id=sid, source="desktop", model="mock-model"))
            db.sessions.set_title(sid, title)
            db.messages.append_batch(sid, [
                NewMessage.from_live({"role": "user", "content": f"Synthetic user message for {title}"}),
                NewMessage.from_live({"role": "assistant", "content": f"Synthetic assistant reply for {title}"}),
            ])
    conn = sqlite3.connect(str(home / "state.db"))
    try:
        for sid_str, _title, pinned in rows:
            conn.execute(
                "UPDATE sessions SET cwd = ?, git_branch = 'main', git_repo_root = ?, project_id = ?, pinned = ? WHERE id = ?",
                (repo, repo, pid, pinned, sid_str),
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
    env: { ...coreAppEnv(sandbox), SEED_REPO: repoDir },
    timeout: 60_000
  })
}

async function openChatsSheet(page: Page): Promise<void> {
  const sidebar = page.locator('.portal-sidebar')

  if (!(await sidebar.isVisible())) {
    await page
      .locator(
        '[data-slot="portal-compact-nav-toggle"], [data-slot="portal-chats-toggle"], [data-slot="portal-simple-chats-toggle"]'
      )
      .filter({ visible: true })
      .first()
      .tap()
  }

  await expect(sidebar).toBeVisible()
  await expect(page.locator('html')).toHaveAttribute('data-portal-sheet', 'sessions')
}

async function setUiScale(page: Page, percent: number): Promise<void> {
  const expected = percent / 100
  const applied = await page.evaluate(async value => {
    const zoom = (window as unknown as { hermesDesktop?: { zoom?: { setPercent?: (p: number) => void } } })
      .hermesDesktop?.zoom

    if (typeof zoom?.setPercent !== 'function') {
      throw new Error('window.hermesDesktop.zoom.setPercent is unavailable')
    }

    zoom.setPercent(value)
    await new Promise<void>(resolve => {
      requestAnimationFrame(() => requestAnimationFrame(() => resolve()))
    })

    return {
      cssVar: Number.parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--browser-ui-scale')),
      styleZoom: Number.parseFloat(document.documentElement.style.zoom)
    }
  }, percent)

  expect(applied.cssVar, `--browser-ui-scale matches ${percent}%`).toBeCloseTo(expected, 3)
  expect(applied.styleZoom, `documentElement.style.zoom matches ${percent}%`).toBeCloseTo(expected, 3)
}

test('compact & touch Portal Chats sheet fits under UI scale, avoids collisions, exposes project actions, and dismisses on tap', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-mobile-compact-chats-sidebar', async (sandbox, _provider, browser) => {
    seedMobileSidebarData(sandbox, path.join(sandbox.root, 'alpha-workspace'))
    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN)
    })

    const context = await browser.newContext({
      colorScheme: 'dark',
      hasTouch: true,
      isMobile: true,
      reducedMotion: 'reduce',
      viewport: { height: 915, width: 412 }
    })

    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
      localStorage.setItem('hermes.desktop.unreadFinishedSessions', JSON.stringify({ default: ['mobile-chat-002'] }))
    })

    const page = await context.newPage()

    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    // 1. At 125% Webapp UI scale on a 412px phone, the sheet must stay inside the viewport with a
    //    tappable dismiss scrim on the right, and the Chats header (with all 3 buttons) must not collide.
    await setUiScale(page, 125)
    await openChatsSheet(page)
    await expect(page.getByRole('button', { name: 'Mark all as read' })).toBeVisible()

    await expect
      .poll(async () =>
        page.evaluate(() => {
          const sheet = document.querySelector<HTMLElement>('[data-narrow-overlay="sessions"]')
          const sidebar = document.querySelector<HTMLElement>('.portal-sidebar')
          const wordmark = document.querySelector<HTMLElement>('.portal-sidebar-wordmark')
          const actions = document.querySelector<HTMLElement>('[data-slot="portal-sidebar-head-actions"]')

          if (!sheet || !sidebar || !wordmark || !actions) {
            return null
          }

          const sr = sheet.getBoundingClientRect()
          const sbr = sidebar.getBoundingClientRect()
          const wr = wordmark.getBoundingClientRect()
          const ar = actions.getBoundingClientRect()
          const buttons = [...actions.querySelectorAll<HTMLElement>('button')]
          const noOverlap = wr.right <= ar.left + 1 || wr.bottom <= ar.top + 1
          const actionsContained =
            buttons.length > 0 &&
            buttons.every(button => {
              const br = button.getBoundingClientRect()

              return br.right <= sbr.right + 1 && br.left >= sbr.left - 1
            })

          return {
            actionsContained,
            noOverlap,
            scrimPx: Math.round(window.innerWidth - sr.right),
            sheetRight: Math.round(sr.right)
          }
        })
      )
      .toEqual({
        actionsContained: true,
        noOverlap: true,
        scrimPx: expect.any(Number),
        sheetRight: expect.any(Number)
      })

    const scaledGeometry = await page.evaluate(() => {
      const sheet = document.querySelector<HTMLElement>('[data-narrow-overlay="sessions"]')!
      const sr = sheet.getBoundingClientRect()

      return { scrimPx: window.innerWidth - sr.right, sheetRight: sr.right }
    })

    expect(scaledGeometry.sheetRight, '125%-scaled sheet stays inside 412px viewport').toBeLessThanOrEqual(412 - 54)
    expect(
      scaledGeometry.scrimPx,
      'tappable 56px dismiss scrim remains exposed at 125% UI scale'
    ).toBeGreaterThanOrEqual(54)
    expect(scaledGeometry.scrimPx, 'dismiss scrim stays near 56px at 125% UI scale').toBeLessThanOrEqual(58)

    // Extreme compact zoom (360px at 200%): header action buttons wrap internally and stay contained.
    await page.setViewportSize({ height: 844, width: 360 })
    await setUiScale(page, 200)
    await expect
      .poll(
        () =>
          page.evaluate(() => {
            const sidebar = document.querySelector<HTMLElement>('.portal-sidebar')
            const actions = document.querySelector<HTMLElement>('[data-slot="portal-sidebar-head-actions"]')

            if (!sidebar || !actions) {
              return null
            }

            const sbr = sidebar.getBoundingClientRect()
            const buttons = [...actions.querySelectorAll<HTMLElement>('button')]

            return {
              buttonCountOk: buttons.length >= 3,
              buttonsContained: buttons.every(button => {
                const br = button.getBoundingClientRect()

                return br.right <= sbr.right + 1 && br.left >= sbr.left - 1
              })
            }
          }),
        { message: '360px @ 200% header buttons wrap inside sidebar' }
      )
      .toEqual({ buttonCountOk: true, buttonsContained: true })

    // Return to 412px @ 125% and confirm tapping the visible 56px scrim edge dismisses the sheet.
    await page.setViewportSize({ height: 915, width: 412 })
    await setUiScale(page, 125)
    await page.mouse.click(412 - 8, 200)
    await expect(page.locator('html')).not.toHaveAttribute('data-portal-sheet', /.+/)
    await expect(page.locator('.portal-sidebar')).not.toBeVisible()

    // 2. At 100% scale on 412px and 360px phones: header stays clear, machine status yields the
    //    88px text slot so "This Machine" is readable, and project menu is touch-reachable.
    await setUiScale(page, 100)

    for (const width of [412, 360]) {
      await page.setViewportSize({ height: 844, width })
      await openChatsSheet(page)

      await expect
        .poll(
          () =>
            page.evaluate(() => {
              const sidebar = document.querySelector<HTMLElement>('.portal-sidebar')
              const wordmark = document.querySelector<HTMLElement>('.portal-sidebar-wordmark')
              const actions = document.querySelector<HTMLElement>('[data-slot="portal-sidebar-head-actions"]')
              const status = document.querySelector<HTMLElement>('.portal-machine-status')
              const machineName = document.querySelector<HTMLElement>('.portal-machine-name')

              if (!sidebar || !wordmark || !actions) {
                return null
              }

              const sbr = sidebar.getBoundingClientRect()
              const wr = wordmark.getBoundingClientRect()
              const ar = actions.getBoundingClientRect()
              const statusWidth = status ? Math.round(status.getBoundingClientRect().width) : 0
              const machineNameWidth = machineName ? Math.round(machineName.getBoundingClientRect().width) : 0

              return {
                actionsContained: ar.right <= sbr.right + 1 && ar.left >= sbr.left - 1,
                headerNoOverlap: wr.right <= ar.left + 1 || wr.bottom <= ar.top + 1,
                machineNameFits: machineName ? machineName.scrollWidth <= machineName.clientWidth + 1 : false,
                machineNameReadable: machineNameWidth >= 50,
                statusCollapsed: statusWidth <= 36
              }
            }),
          { message: `${width}px compact chats sheet layout settles cleanly` }
        )
        .toEqual({
          actionsContained: true,
          headerNoOverlap: true,
          machineNameFits: width >= 412 ? true : expect.any(Boolean),
          machineNameReadable: true,
          statusCollapsed: true
        })

      await page.mouse.click(width - 8, 200)
      await expect(page.locator('.portal-sidebar')).not.toBeVisible()
    }

    // 3. Project menu trigger is visible without hover on touch, separate + stays hidden, and
    //    tapping the trigger opens the menu containing "New chat".
    await page.setViewportSize({ height: 915, width: 412 })
    await openChatsSheet(page)

    const projectRow = page.locator('.portal-project-item', { hasText: 'Alpha Workspace' })
    await expect(projectRow).toBeVisible({ timeout: 30_000 })

    const projectTouchState = await projectRow.evaluate(item => {
      const actions = item.querySelector<HTMLElement>('.portal-project-actions')
      const plus = item.querySelector<HTMLElement>('.portal-project-new')
      const trigger = item.querySelector<HTMLElement>('.portal-project-menu-trigger')

      return {
        actionsOpacity: actions ? Number.parseFloat(getComputedStyle(actions).opacity) : 0,
        plusDisplay: plus ? getComputedStyle(plus).display : 'missing',
        triggerHeight: trigger ? Math.round(trigger.getBoundingClientRect().height) : 0,
        triggerWidth: trigger ? Math.round(trigger.getBoundingClientRect().width) : 0
      }
    })

    expect(projectTouchState.actionsOpacity).toBe(1)
    expect(projectTouchState.plusDisplay).toBe('none')
    expect(projectTouchState.triggerWidth).toBeGreaterThanOrEqual(44)
    expect(projectTouchState.triggerHeight).toBeGreaterThanOrEqual(44)

    await projectRow.locator('.portal-project-menu-trigger').tap()
    await expect(page.getByRole('menuitem', { name: 'New chat' })).toBeVisible()
    await page.keyboard.press('Escape')

    // 4. Picking a conversation — AND re-picking the already-active conversation — dismisses the drawer.
    const checklistRow = page.locator('.portal-sidebar').getByRole('button', { name: 'Release checklist' }).first()
    await expect(checklistRow).toBeVisible()
    await checklistRow.tap()
    await expect(page.locator('.portal-sidebar')).not.toBeVisible()
    await expect(page.locator('html')).not.toHaveAttribute('data-portal-sheet', /.+/)

    // Reopen and tap the exact same already-active conversation: drawer must still dismiss.
    await openChatsSheet(page)
    await page.locator('.portal-sidebar').getByRole('button', { name: 'Release checklist' }).first().tap()
    await expect(page.locator('.portal-sidebar')).not.toBeVisible()
    await expect(page.locator('html')).not.toHaveAttribute('data-portal-sheet', /.+/)

    await context.close()

    // 5. Wide fine-pointer desktop keeps the 88px status slot and desktop header inset intact.
    const desktopContext = await browser.newContext({
      colorScheme: 'dark',
      hasTouch: false,
      isMobile: false,
      reducedMotion: 'reduce',
      viewport: { height: 860, width: 1280 }
    })

    await desktopContext.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const desktopPage = await desktopContext.newPage()
    await desktopPage.goto(webappLaunchLink(sandbox))
    await expect(composer(desktopPage)).toBeVisible({ timeout: 120_000 })
    await expect(desktopPage.locator('.portal-sidebar')).toBeVisible()

    const desktopMetrics = await desktopPage.evaluate(() => {
      const head = document.querySelector<HTMLElement>('.portal-sidebar-head')!
      const status = document.querySelector<HTMLElement>('.portal-machine-status')!

      return {
        headPaddingLeft: Math.round(Number.parseFloat(getComputedStyle(head).paddingLeft)),
        statusWidth: Math.round(status.getBoundingClientRect().width)
      }
    })

    expect(desktopMetrics.headPaddingLeft).toBeGreaterThanOrEqual(28)
    expect(desktopMetrics.statusWidth).toBeGreaterThanOrEqual(84)

    await desktopContext.close()
  })
})
