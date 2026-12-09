import { execFileSync } from 'node:child_process'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp, writeProviderHome } from './harness'

const AGENT_PROFILE = 'ops-bot'
const BOT_CHAT_ID = 'e2e-ops-bot-chat-1'
const VISIBLE_CHAT_ID = 'e2e-ops-visible-1'

function seedSecondaryProfileSessions(profileHome: string, env: Record<string, string>) {
  const python = process.env.HERMES_E2E_PYTHON || 'python3'
  const script = `
import sys
from pathlib import Path
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope

home = Path(sys.argv[1])
bot_id = SessionId(sys.argv[2])
visible_id = SessionId(sys.argv[3])

with open_persistence(profile_scope(home=home)) as db:
    db.sessions.create(NewSession(session_id=bot_id, source="desktop", model="mock-model"))
    db.sessions.set_title(bot_id, "Bot Chat")
    db.sessions.set_hidden(bot_id, True)
    db.messages.append_batch(bot_id, [
        NewMessage.from_live({"role": "user", "content": "Hello ops bot"}),
        NewMessage.from_live({"role": "assistant", "content": "Ops canonical Bot Chat ready."}),
    ])
    db.sessions.create(NewSession(session_id=visible_id, source="desktop", model="mock-model"))
    db.sessions.set_title(visible_id, "Weekly status digest")
    db.messages.append_batch(visible_id, [
        NewMessage.from_live({"role": "user", "content": "Summarize weekly checks"}),
        NewMessage.from_live({"role": "assistant", "content": "All synthetic checks passed."}),
    ])
`

  execFileSync(python, ['-c', script, profileHome, BOT_CHAT_ID, VISIBLE_CHAT_ID], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env,
    timeout: 60_000
  })
}

test('HADESK-460: Hidden agents unread clears after opening canonical Bot Chat or clicking Mark all as read', async () => {
  await withWebapp('hidden-agent-unread-clear', async (sandbox, provider, browser) => {
    const profileDir = path.join(sandbox.hermesHome, 'profiles', AGENT_PROFILE)
    writeProviderHome(profileDir, provider.url)
    seedSecondaryProfileSessions(profileDir, coreAppEnv(sandbox))
    seedUiPreferences(
      sandbox.hermesHome,
      {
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
      viewport: { width: 1280, height: 860 }
    })

    await context.addInitScript(
      ({ botChatId, profile }) => {
        if (sessionStorage.getItem('e2e-hadesk-460-seeded')) {
          return
        }

        sessionStorage.setItem('e2e-hadesk-460-seeded', '1')
        localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
        localStorage.setItem('hermes.desktop.hiddenSidebarAgents.v1', JSON.stringify([`[null,"${profile}"]`]))
        localStorage.setItem('hermes.desktop.hiddenSidebarAgentsExpanded.v1', 'true')
        localStorage.setItem('hermes.desktop.unreadFinishedSessions', JSON.stringify({ [profile]: [botChatId] }))
      },
      { botChatId: BOT_CHAT_ID, profile: AGENT_PROFILE }
    )

    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      const hiddenRow = page.locator('.portal-hidden-row', {
        has: page.locator('.portal-agent-name', { hasText: new RegExp(`^${AGENT_PROFILE}$`) })
      })

      await expect(hiddenRow).toBeVisible({ timeout: 60_000 })
      await expect(hiddenRow).toHaveAttribute('data-attention', 'unread', { timeout: 15_000 })
      await expect(page.getByRole('button', { name: 'Mark all as read' })).toBeVisible({ timeout: 15_000 })

      // Flow A: unhide the agent, click its visible agent row (Bot Chat), re-hide -> Unread must stay cleared.
      await hiddenRow.hover()
      await hiddenRow.getByRole('button', { name: new RegExp(`^Show: ${AGENT_PROFILE}`) }).click()

      const visibleGroup = page.locator('[data-slot="agent-group"]', {
        has: page.locator('.portal-agent-name', { hasText: new RegExp(`^${AGENT_PROFILE}$`) })
      })

      await expect(visibleGroup).toBeVisible({ timeout: 15_000 })
      await visibleGroup.locator('.portal-agent-chat').click()

      // Wait for the canonical Bot Chat to open and clear the persisted marker under ops-bot.
      await expect(page.getByText('Ops canonical Bot Chat ready.')).toBeVisible({ timeout: 30_000 })
      await expect
        .poll(
          () =>
            page.evaluate(
              ({ botId, profile }) => {
                const raw = localStorage.getItem('hermes.desktop.unreadFinishedSessions')
                const parsed = raw ? (JSON.parse(raw) as Record<string, string[]>) : {}

                return (parsed[profile] ?? []).includes(botId)
              },
              { botId: BOT_CHAT_ID, profile: AGENT_PROFILE }
            ),
          { timeout: 15_000 }
        )
        .toBe(false)

      // Re-hide the agent and confirm Unread stays gone immediately and after a reload.
      await visibleGroup.locator('[data-slot="agent-heading"]').click({ button: 'right' })
      await page.getByRole('menuitem', { name: 'Hide from chat list' }).click()

      await expect(hiddenRow).toBeVisible({ timeout: 15_000 })
      await expect(hiddenRow).not.toHaveAttribute('data-attention', 'unread')
      await expect(hiddenRow.locator('.portal-hidden-dot')).toHaveCount(0)

      await page.reload()
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(hiddenRow).toBeVisible({ timeout: 60_000 })
      await expect(hiddenRow).not.toHaveAttribute('data-attention', 'unread')

      // Flow B: with another chat focused, a persisted hidden-agent marker surviving reload surfaces
      // Mark all as read and clears cleanly across reload.
      await page.getByRole('button', { name: 'New chat', exact: true }).click()
      await expect(page.getByText('Welcome to Hermes')).toBeVisible({ timeout: 15_000 })

      await page.evaluate(
        ({ botId, profile }) => {
          localStorage.setItem('hermes.desktop.unreadFinishedSessions', JSON.stringify({ [profile]: [botId] }))
        },
        { botId: BOT_CHAT_ID, profile: AGENT_PROFILE }
      )
      await page.reload()
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(hiddenRow).toBeVisible({ timeout: 60_000 })
      await expect(hiddenRow).toHaveAttribute('data-attention', 'unread', { timeout: 15_000 })

      const markAll = page.getByRole('button', { name: 'Mark all as read' })
      await expect(markAll).toBeVisible({ timeout: 15_000 })
      await markAll.click()

      await expect(hiddenRow).not.toHaveAttribute('data-attention', 'unread', { timeout: 15_000 })
      await expect(hiddenRow.locator('.portal-hidden-dot')).toHaveCount(0)
      await expect(markAll).toHaveCount(0)

      await page.reload()
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(hiddenRow).toBeVisible({ timeout: 60_000 })
      await expect(hiddenRow).not.toHaveAttribute('data-attention', 'unread')
    } finally {
      await context.close()
    }
  })
})
