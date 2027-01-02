import { execFileSync } from 'node:child_process'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import {
  composer,
  coreAppEnv,
  createCoreSandbox,
  recordWebSockets,
  REPO_ROOT,
  send,
  webappLaunchLink,
  withWebapp,
  writeProviderHome
} from './harness'
import { gate } from './provider'
import { startRemoteBackend } from './remote-helpers'

async function openBots(page: Page, url: string) {
  await page.goto(url)
  await expect(composer(page)).toBeVisible({ timeout: 120_000 })
  await page
    .getByRole('button', { name: 'Bots', exact: true })
    .or(page.getByRole('tab', { name: 'Bots', exact: true }))
    .first()
    .click({ timeout: 10000 })
}

test('a secondary gateway reports only its own Bot Chat as running, then unread until opened', async () => {
  test.setTimeout(240_000)
  await withWebapp('bots', async (hub, provider, browser) => {
    const other = createCoreSandbox('peer')
    for (const box of [hub, other]) {
      writeProviderHome(path.join(box.hermesHome, 'profiles', 'research'), provider.url)
    }
    writeProviderHome(other.hermesHome, provider.url)
    const remote = await startRemoteBackend(other)
    const finish = gate()
    const second = gate()
    try {
      const id = execFileSync(
        process.env.HERMES_E2E_PYTHON || 'python3',
        [
          '-c',
          `
import sys, json
from hermes_cli.gateway_connections import save_connection
print(save_connection(json.load(sys.stdin))[0]['id'])
`
        ],
        {
          cwd: REPO_ROOT,
          env: coreAppEnv(hub),
          encoding: 'utf8',
          input: JSON.stringify({ kind: 'remote', label: 'Studio', url: remote.url, token: remote.token })
        }
      ).trim()
      const prefs = {
        'hermes.desktop.agentShell.v1': 'false',
        'hermes.desktop.interfaceMode.v1': 'advanced',
        'hermes.desktop.pluginDecisions.v2': JSON.stringify({ 'hermes-bots': true }),
        'hermes.desktop.guidance.v1': JSON.stringify({
          firstTimeSplash: 'seen',
          renameSplash: 'not_applicable',
          usageStatsOffer: 'cleared'
        })
      }
      seedUiPreferences(hub.hermesHome, prefs)
      const viewer = await browser.newPage({ viewport: { width: 1440, height: 900 } })
      const sender = await browser.newPage({ viewport: { width: 1440, height: 900 } })
      for (const page of [viewer, sender]) {
        await page.addInitScript(data => {
          for (const [k, v] of Object.entries(data)) {
            localStorage.setItem(k, v)
          }
        }, prefs)
      }

      // The sender is another device the user has put down: a reply it shows in front counts as read on
      // every device. Playwright reports each page as focused, so the page itself says it is not.
      await sender.addInitScript(() => {
        document.hasFocus = () => false
      })

      const wire = recordWebSockets(sender)
      const observer = recordWebSockets(viewer)
      const local = viewer.locator('[data-roster-key="local::research"]')
      const row = viewer.locator(`[data-roster-key="${id}::research"]`)
      const draft = 'Draft — nothing sent yet'
      await openBots(viewer, webappLaunchLink(hub))
      await expect(row).toBeVisible({ timeout: 25000 })
      await expect(local.getByTitle(draft)).toBeVisible()
      await expect(row.getByTitle(draft)).toBeVisible()

      // Sign in before choosing the redesign: consuming the launch link replaces the URL.
      await sender.goto(webappLaunchLink(hub))
      await expect(composer(sender)).toBeVisible()
      const link = new URL(sender.url())
      link.searchParams.set('shell', 'redesign')
      await sender.goto(link.toString())
      await expect(composer(sender)).toBeVisible()
      await expect(sender.locator('html')).toHaveAttribute('data-shell', 'portal', { timeout: 10000 })
      const agent = sender.locator('[data-slot="agent-group"][aria-label="research · Studio"] .portal-agent-chat')
      await agent.click({ timeout: 30000 })
      const routed = (method: string) =>
        wire.sent.some(frame => {
          const target = new URL(wire.sockets[frame.socket]!.url)
          return (
            frame.method === method &&
            target.pathname === `/api/relay/${id}/api/ws` &&
            target.searchParams.get('profile') === 'research'
          )
        })
      await expect.poll(() => routed('session.resume'), { timeout: 30000 }).toBe(true)
      await expect(agent).toHaveAttribute('aria-current', 'page')

      const marker = 'U1-studio'
      provider.script(marker, [{ text: ['Checking ', 'the studio roster.'], holdAfterFirstChunk: finish }])
      await send(sender, `${marker} check studio`, 'Enter', wire)
      await expect.poll(() => routed('prompt.submit'), { timeout: 10000 }).toBe(true)
      await provider.streamStarted(marker)
      await expect(sender.getByText('Checking', { exact: true }).first()).toBeVisible({ timeout: 30000 })
      await expect(row.getByRole('status', { name: 'Session running' })).toBeVisible({ timeout: 20000 })
      await expect(local.getByTitle(draft)).toBeVisible()
      finish.open()
      await expect(row.getByRole('status', { name: 'Finished — unread' })).toBeVisible({ timeout: 20000 })
      await expect(local.getByTitle(draft)).toBeVisible()

      await row.click()
      await expect(viewer.locator('[data-slot="aui_assistant-message-root"]').last()).toContainText(
        'Checking the studio roster.',
        { timeout: 30000 }
      )
      await expect(row.getByRole('status')).toHaveCount(0)

      // Observe a complete refresh interval, not just the optimistic click: the open Bots list polls
      // every 30 s while nothing changes (ROSTER_POLL_VISIBLE_MS).
      const polls = () => observer.sent.filter(frame => frame.method === 'profiles.list').length
      const opened = polls()
      await expect.poll(polls, { timeout: 75_000 }).toBeGreaterThan(opened + 1)
      await expect(row).toBeVisible()
      await expect(row.getByRole('status')).toHaveCount(0)
      await expect(row.getByTitle(draft)).toHaveCount(0)
      await expect(local.getByTitle(draft)).toBeVisible()

      // Reading the first reply must not consume another in the same activity heartbeat.
      await local.click()
      await expect(local).toHaveClass(/ui-row-active-background/)
      await expect(local).not.toHaveAttribute('aria-busy', 'true', { timeout: 15000 })
      provider.script('U2-second', [{ text: ['Rechecking ', 'the studio roster.'], holdAfterFirstChunk: second }])
      await send(sender, 'U2-second another reply', 'Enter', wire)
      await provider.streamStarted('U2-second')
      await expect(row.getByRole('status', { name: 'Session running' })).toBeVisible({ timeout: 20000 })
      await expect(local).toHaveClass(/ui-row-active-background/)
      second.open()
      await expect(row.getByRole('status', { name: 'Finished — unread' })).toBeVisible({ timeout: 20000 })
      await expect(local.getByRole('status')).toHaveCount(0)

      // Picked up again, it reads the reply, and the dot goes here too at the next roster poll.
      await sender.evaluate(() => {
        document.hasFocus = () => true
        window.dispatchEvent(new Event('focus'))
      })
      // With the reply still on the row: a poll its gateway missed would show no dot either.
      const read = row.filter({ hasNot: viewer.getByRole('status'), hasText: 'Rechecking the studio roster.' })
      await expect(read).toBeVisible({ timeout: 45_000 })
    } finally {
      second.open()
      finish.open()
      await remote.kill()
      other.cleanup()
    }
  })
})
