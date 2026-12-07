import { expect, type Page, test } from '@playwright/test'

import { composer, webappLaunchLink, withWebapp } from './harness'

async function assertOverviewOnRightOfChat(page: Page): Promise<void> {
  const overview = page.getByRole('region', { name: 'Overview' })
  const chat = composer(page)
  const agentsRegion = page.getByRole('region', { name: 'Agents' })

  await expect(overview).toBeVisible({ timeout: 30_000 })
  await expect(chat).toBeVisible({ timeout: 30_000 })
  await expect(agentsRegion).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('[data-slot="portal-panel-add-tool"]')).toBeVisible({ timeout: 15_000 })
  await expect(page.locator('[data-slot="portal-panel-more-tool"]')).toBeVisible({ timeout: 15_000 })

  const [overviewGroupId, chatGroupId, sessionsGroupId] = await Promise.all([
    overview.evaluate(el => el.closest<HTMLElement>('[data-tree-group]')?.getAttribute('data-tree-group') ?? ''),
    chat.evaluate(el => el.closest<HTMLElement>('[data-tree-group]')?.getAttribute('data-tree-group') ?? ''),
    agentsRegion.evaluate(el => el.closest<HTMLElement>('[data-tree-group]')?.getAttribute('data-tree-group') ?? '')
  ])

  const geometry = await page.evaluate(
    ([ovId, chId, seId]) => {
      const zoneInfo = (groupId: string) => {
        const zone = groupId
          ? document.querySelector<HTMLElement>(`[data-tree-group="${groupId}"]:not([data-pane-host])`)
          : null
        const rect = zone?.getBoundingClientRect()

        return rect
          ? {
              groupId,
              headerText: zone?.querySelector<HTMLElement>('[data-panel-header]')?.textContent ?? '',
              left: rect.left,
              right: rect.right,
              width: rect.width
            }
          : null
      }

      return {
        chat: zoneInfo(chId),
        overview: zoneInfo(ovId),
        sessions: zoneInfo(seId)
      }
    },
    [overviewGroupId, chatGroupId, sessionsGroupId]
  )

  expect(geometry.overview).not.toBeNull()
  expect(geometry.chat).not.toBeNull()
  expect(geometry.sessions).not.toBeNull()
  expect(geometry.overview!.width).toBeGreaterThan(150)
  expect(geometry.overview!.groupId).not.toBe(geometry.sessions!.groupId)
  expect(geometry.overview!.left).toBeGreaterThanOrEqual(geometry.chat!.right - 2)
  expect(geometry.sessions!.right).toBeLessThanOrEqual(geometry.chat!.left + 2)
  expect(geometry.sessions!.headerText).not.toContain('Overview')
}

async function openRightSidebar(page: Page): Promise<void> {
  const toggle = page.locator('[data-slot="portal-side-panel-toggle"]').first()
  await expect(toggle).toBeVisible({ timeout: 30_000 })

  if ((await toggle.getAttribute('aria-pressed')) !== 'true') {
    await toggle.click()
  }

  await expect(toggle).toHaveAttribute('aria-label', 'Hide right sidebar', { timeout: 15_000 })
}

test('Portal right sidebar stays right of chat after applying Quad layout preset', async () => {
  test.setTimeout(300_000)

  await withWebapp('webapp-right-sidebar-preset', async (sandbox, _provider, browser) => {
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

    await page.locator('.portal-chat-view').first().click()
    await page.getByRole('menuitem', { name: 'Layout editor' }).click()
    const card = page.locator('[data-slot="layout-edit-card"]')
    await expect(card).toBeVisible({ timeout: 15_000 })
    await card.getByRole('button', { name: 'Quad' }).click()
    await card.getByRole('button', { name: 'Done' }).click()
    await expect(card).toHaveCount(0)

    const toggle = page.locator('[data-slot="portal-side-panel-toggle"]').first()
    if ((await toggle.getAttribute('aria-pressed')) === 'true') {
      await toggle.click()
      await expect(toggle).toHaveAttribute('aria-label', 'Show right sidebar', { timeout: 15_000 })
    }

    await openRightSidebar(page)
    await assertOverviewOnRightOfChat(page)
    await context.close()
  })
})

test('Portal right sidebar self-heals a persisted tree whose tools were trapped in sessions', async () => {
  test.setTimeout(300_000)

  await withWebapp('webapp-right-sidebar-heal', async (sandbox, _provider, browser) => {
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

    // Trigger one tree write so the active Portal layout-tree storage entry exists, then corrupt it
    // into the reported state (tools trapped inside grp-sessions) without hardcoding versioned keys.
    await openRightSidebar(page)
    const toggle = page.locator('[data-slot="portal-side-panel-toggle"]').first()
    await toggle.click()
    await expect(toggle).toHaveAttribute('aria-label', 'Show right sidebar', { timeout: 15_000 })

    const corruptedKey = await page.evaluate(() => {
      for (const [key, raw] of Object.entries(localStorage)) {
        if (!key.includes('layoutTree') || !raw) {
          continue
        }

        try {
          const parsed = JSON.parse(raw) as { type?: string }
          if (parsed && (parsed.type === 'split' || parsed.type === 'group')) {
            localStorage.setItem(
              key,
              JSON.stringify({
                children: [
                  {
                    active: 'sessions',
                    id: 'grp-sessions',
                    panes: ['sessions', 'portal-overview', 'files', 'review', 'terminal'],
                    type: 'group'
                  },
                  {
                    active: 'workspace',
                    id: 'grp-main',
                    panes: ['workspace'],
                    type: 'group'
                  }
                ],
                id: 'split-root',
                orientation: 'row',
                type: 'split',
                weights: [1, 3.4]
              })
            )

            return key
          }
        } catch {
          // Ignore non-JSON keys.
        }
      }

      return null
    })

    expect(corruptedKey).not.toBeNull()

    await page.reload()
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    await openRightSidebar(page)
    await assertOverviewOnRightOfChat(page)

    await page.reload()
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    await openRightSidebar(page)
    await assertOverviewOnRightOfChat(page)
    await context.close()
  })
})
