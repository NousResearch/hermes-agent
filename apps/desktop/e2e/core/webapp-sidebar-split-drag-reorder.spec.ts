/**
 * HADESK-403 (#164027): Dragging a chat row sideways out of the sidebar into a
 * workspace pane to split it must not reorder the sidebar list, while
 * intentional in-list reorders keep working across sidebar horizontal padding
 * and small vertical overshoot, scrolled-out rows behind headers/Pinned never
 * match, and grabbing the right half of a row to split diagonally at Pinned's
 * height never pins and splits at once.
 */
import { execFileSync } from 'node:child_process'

import { expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp } from './harness'

function seedSessions(sandbox: Parameters<typeof coreAppEnv>[0], count: number, pinnedIndices: number[] = []): void {
  const script = `
import json, os, sqlite3, time
from pathlib import Path
from gateway.owner_identity import host_owner_subject
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope

home = Path(os.environ["HERMES_HOME"])
count = int(os.environ["SEED_COUNT"])
pinned = set(json.loads(os.environ["SEED_PINNED"]))
owner = host_owner_subject()

with open_persistence(profile_scope(home=home)) as db:
    for i in range(1, count + 1):
        sid = SessionId(f"e2e-split-drag-{i:02d}")
        title = f"Split Chat {i:02d}"
        db.sessions.create(
            NewSession(
                session_id=sid,
                source="desktop",
                model="mock-model",
                user_id=owner,
                profile_name="default",
            )
        )
        db.sessions.set_title(sid, title)
        db.messages.append_batch(
            sid,
            [
                NewMessage.from_live({"role": "user", "content": f"hello from {title}"}),
                NewMessage.from_live({"role": "assistant", "content": f"reply from {title}"}),
            ],
        )

now = time.time() - 3600.0
conn = sqlite3.connect(str(home / "state.db"))
try:
    for i in range(1, count + 1):
        sid = f"e2e-split-drag-{i:02d}"
        ts = now + float(i * 60)
        is_pinned = 1 if i in pinned else 0
        conn.execute(
            "UPDATE sessions SET started_at = ?, last_activity_at = ?, pinned = ? WHERE id = ?",
            (ts, ts, is_pinned, sid),
        )
    conn.commit()
finally:
    conn.close()
`
  execFileSync(process.env.HERMES_E2E_PYTHON || 'python3', ['-c', script], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env: { ...coreAppEnv(sandbox), SEED_COUNT: String(count), SEED_PINNED: JSON.stringify(pinnedIndices) },
    timeout: 60_000
  })
}

/** Persisted, reorderable agent chat titles (provisional "Untitled chat" rows stay pinned above and non-sortable). */
async function getAgentSessionTitles(page: Page): Promise<string[]> {
  return page.evaluate(() =>
    Array.from(
      window.document.querySelectorAll<HTMLElement>(
        '.portal-agent-sessions .portal-session-item .portal-session-row:not([data-provisional="true"]) [data-slot="session-title"]'
      )
    ).map(el => (el.textContent || '').trim())
  )
}

async function getFirstAgentRowInfo(page: Page): Promise<{ provisional: boolean; title: string } | null> {
  return page.evaluate(() => {
    const first = window.document.querySelector<HTMLElement>('.portal-agent-sessions .portal-session-row')

    if (!first) {
      return null
    }

    return {
      provisional: first.getAttribute('data-provisional') === 'true',
      title: (first.querySelector('[data-slot="session-title"]')?.textContent || '').trim()
    }
  })
}

async function getPinnedSessionTitles(page: Page): Promise<string[]> {
  return page.evaluate(() =>
    Array.from(
      document.querySelectorAll<HTMLElement>(
        '[data-slot="pinned-section"] .portal-session-row [data-slot="session-title"]'
      )
    ).map(el => (el.textContent || '').trim())
  )
}

async function getSplitTabs(page: Page): Promise<string[]> {
  return page.evaluate(() =>
    Array.from(document.querySelectorAll<HTMLElement>('[data-tree-tab]')).map(
      el => el.getAttribute('data-tree-tab') || ''
    )
  )
}

async function waitFrames(page: Page, count = 2): Promise<void> {
  await page.evaluate(
    n =>
      new Promise<void>(resolve => {
        let left = n

        const tick = () => {
          if (--left <= 0) {
            resolve()
          } else {
            requestAnimationFrame(tick)
          }
        }

        requestAnimationFrame(tick)
      }),
    count
  )
}

async function dragPointer(
  page: Page,
  from: { x: number; y: number },
  waypoints: { x: number; y: number; steps?: number; onReach?: () => Promise<void> }[]
): Promise<void> {
  await page.mouse.move(from.x, from.y)
  await page.mouse.down()

  for (const wp of waypoints) {
    await page.mouse.move(wp.x, wp.y, { steps: wp.steps ?? 10 })
    await waitFrames(page, 2)

    if (wp.onReach) {
      await wp.onReach()
    }
  }

  await page.mouse.up()
  await waitFrames(page, 2)
}

async function measurePortalGeometry(page: Page) {
  return page.evaluate(() => {
    const box = (el: Element | null) => {
      const r = el?.getBoundingClientRect()

      return r ? { bottom: r.bottom, left: r.left, right: r.right, top: r.top } : null
    }

    const items = Array.from(
      window.document.querySelectorAll<HTMLElement>('.portal-agent-sessions .portal-session-item')
    )
      .filter(el => !el.querySelector('[data-provisional="true"]'))
      .map(el => {
        const r = el.getBoundingClientRect()

        return {
          bottom: r.bottom,
          left: r.left,
          right: r.right,
          title: el.querySelector('[data-slot="session-title"]')?.textContent?.trim() ?? '',
          top: r.top
        }
      })

    return {
      chatZone: box(document.querySelector('[data-session-anchor]')?.closest('[data-tree-group]') ?? null),
      items,
      pinnedSection: box(document.querySelector('[data-slot="pinned-section"]')),
      sidebar: box(document.querySelector('.portal-sidebar'))
    }
  })
}

test('HADESK-403: split drag keeps sidebar order while padding drift, edge overshoot, scrolled clip, and diagonal Pinned clearance stay exact', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-sidebar-split-drag-reorder', async (sandbox, _provider, browser) => {
    seedSessions(sandbox, 25, [1])
    seedUiPreferences(
      sandbox.hermesHome,
      {
        ...DISCOVERY_SPLASHES_SEEN,
        'hermes.desktop.guidance.v1': JSON.stringify({
          firstTimeSplash: 'seen',
          renameSplash: 'not_applicable',
          usageStatsOffer: 'cleared'
        })
      },
      { overwrite: true }
    )

    const context = await browser.newContext({
      colorScheme: 'dark',
      reducedMotion: 'reduce',
      viewport: { width: 1280, height: 700 }
    })

    await context.addInitScript(() => {
      localStorage.setItem(
        'hermes.desktop.guidance.v1',
        JSON.stringify({ firstTimeSplash: 'seen', renameSplash: 'not_applicable', usageStatsOffer: 'cleared' })
      )
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('.onboarding-v2')).toHaveCount(0, { timeout: 30_000 })
      await expect(page.locator('[data-slot="pinned-section"] .portal-session-row')).toHaveCount(1, { timeout: 30_000 })
      await expect(page.locator('.portal-agent-sessions .portal-session-item').nth(3)).toBeVisible({ timeout: 30_000 })
      expect(await getFirstAgentRowInfo(page)).toEqual({ provisional: true, title: 'Untitled chat' })

      // 1. Sideways split drag with +70px vertical drift opens a split without reordering or leaving sibling gaps.
      const g1 = await measurePortalGeometry(page)
      const orderBeforeSplit = await getAgentSessionTitles(page)
      const srcSplit = g1.items[2]!
      let siblingTransformsMidDrag: string[] = []

      await dragPointer(page, { x: (srcSplit.left + srcSplit.right) / 2, y: (srcSplit.top + srcSplit.bottom) / 2 }, [
        {
          onReach: async () => {
            siblingTransformsMidDrag = await page.evaluate(() =>
              Array.from(document.querySelectorAll<HTMLElement>('.portal-agent-sessions .portal-session-item'))
                .filter(el => !el.hasAttribute('data-dragging'))
                .map(el => el.style.transform)
            )
          },
          x: g1.chatZone!.right - 40,
          y: (srcSplit.top + srcSplit.bottom) / 2 + 70
        }
      ])

      expect(siblingTransformsMidDrag.every(t => t === '')).toBe(true)
      expect(await getAgentSessionTitles(page)).toEqual(orderBeforeSplit)
      expect(await getSplitTabs(page)).toContain('session-tile:e2e-split-drag-23')

      // 2. Right-half diagonal drag into chat pane at Pinned's y-height splits without also pinning.
      const g2 = await measurePortalGeometry(page)
      const srcDiag = g2.items[1]!
      const pinnedBeforeDiag = await getPinnedSessionTitles(page)
      let pinnedHoverMidDiag: string | null = null

      await dragPointer(page, { x: srcDiag.right - 55, y: (srcDiag.top + srcDiag.bottom) / 2 }, [
        {
          onReach: async () => {
            pinnedHoverMidDiag = await page.evaluate(
              () =>
                document.querySelector('[data-slot="pinned-section"]')?.getAttribute('data-session-drop-hover') ?? null
            )
          },
          x: g2.chatZone!.left + 25,
          y: (g2.pinnedSection!.top + g2.pinnedSection!.bottom) / 2
        }
      ])

      expect(pinnedHoverMidDiag).toBeNull()
      expect(await getSplitTabs(page)).toContain('session-tile:e2e-split-drag-24')
      expect(await getPinnedSessionTitles(page)).toEqual(pinnedBeforeDiag)

      // 3. Reordering into the sidebar's right horizontal padding and slightly past the last/first row still works.
      const g3 = await measurePortalGeometry(page)
      const first3 = g3.items[0]!
      const last3 = g3.items[g3.items.length - 1]!
      const row3 = g3.items[3]!
      const beforePad = await getAgentSessionTitles(page)

      // Drift 6px into the sidebar's right padding (still inside .portal-sidebar, left of chatZone).
      expect(g3.sidebar!.right - first3.right).toBeGreaterThanOrEqual(8)
      await dragPointer(page, { x: first3.right - 60, y: (first3.top + first3.bottom) / 2 }, [
        { x: first3.right + 6, y: (row3.top + row3.bottom) / 2 }
      ])
      const afterPad = await getAgentSessionTitles(page)
      expect(afterPad[3]).toBe(beforePad[0])

      // Overshoot 6px below the last row to move top item to the bottom.
      const g3b = await measurePortalGeometry(page)
      const beforeBot = await getAgentSessionTitles(page)
      const midX = (g3b.items[0]!.left + g3b.items[0]!.right) / 2

      await dragPointer(page, { x: midX, y: (g3b.items[0]!.top + g3b.items[0]!.bottom) / 2 }, [
        { x: midX, y: last3.bottom + 6 }
      ])
      const afterBot = await getAgentSessionTitles(page)
      expect(afterBot[afterBot.length - 1]).toBe(beforeBot[0])

      // Overshoot 6px above the first row to move bottom item to the top.
      const beforeTop = await getAgentSessionTitles(page)
      await dragPointer(page, { x: midX, y: (last3.top + last3.bottom) / 2 }, [{ x: midX, y: first3.top - 6 }])
      const afterTop = await getAgentSessionTitles(page)
      expect(afterTop[0]).toBe(beforeTop[beforeTop.length - 1])
      expect(await getFirstAgentRowInfo(page)).toEqual({ provisional: true, title: 'Untitled chat' })

      // 4. Dragging out sideways into chat pane and back into the list before release reorders without splitting.
      const tabsBeforeOutBack = await getSplitTabs(page)
      const beforeOutBack = await getAgentSessionTitles(page)
      const g4 = await measurePortalGeometry(page)

      await dragPointer(page, { x: midX, y: (g4.items[0]!.top + g4.items[0]!.bottom) / 2 }, [
        { x: g4.chatZone!.left + 100, y: (g4.items[2]!.top + g4.items[2]!.bottom) / 2 },
        { x: midX, y: (g4.items[2]!.top + g4.items[2]!.bottom) / 2 }
      ])
      expect(await getSplitTabs(page)).toEqual(tabsBeforeOutBack)
      expect((await getAgentSessionTitles(page))[2]).toBe(beforeOutBack[0])
      expect(await getFirstAgentRowInfo(page)).toEqual({ provisional: true, title: 'Untitled chat' })

      // 5. Scrolled list: dropping a visible row above the scroll container onto the sidebar header must not reorder.
      for (let k = 0; k < 5; k++) {
        const more = page.locator('[data-slot="portal-session-more-row"] button', { hasText: /more/i }).first()

        if ((await more.count()) > 0 && (await more.isVisible().catch(() => false))) {
          await more.click({ timeout: 3000 }).catch(() => {})
          await waitFrames(page, 2)
        }
      }

      const scrollClip = await page.evaluate(() => {
        const list = document.querySelector<HTMLElement>('.portal-agent-sessions .portal-session-list')

        for (let el = list?.parentElement ?? null; el; el = el.parentElement) {
          const { overflowY } = getComputedStyle(el)

          if ((overflowY === 'auto' || overflowY === 'scroll') && el.scrollHeight > el.clientHeight + 20) {
            el.scrollTop = el.scrollHeight - el.clientHeight
            const r = el.getBoundingClientRect()

            return { bottom: r.bottom, top: r.top }
          }
        }

        return null
      })

      await waitFrames(page, 2)
      expect(scrollClip).not.toBeNull()

      const g5 = await measurePortalGeometry(page)
      const visibleScrolled = g5.items.filter(
        it => it.top >= scrollClip!.top + 10 && it.bottom <= scrollClip!.bottom - 10
      )
      expect(visibleScrolled.length).toBeGreaterThanOrEqual(3)

      const srcScrolled = visibleScrolled[2]!
      const orderBeforeHeaderDrop = await getAgentSessionTitles(page)
      const sx = (srcScrolled.left + srcScrolled.right) / 2
      const sy = (srcScrolled.top + srcScrolled.bottom) / 2

      await dragPointer(page, { x: sx, y: sy }, [
        { steps: 2, x: sx, y: sy - 10 },
        { steps: 1, x: sx, y: Math.max(20, scrollClip!.top - 120) }
      ])

      expect(await getAgentSessionTitles(page)).toEqual(orderBeforeHeaderDrop)
    } finally {
      await context.close()
    }
  })
})
