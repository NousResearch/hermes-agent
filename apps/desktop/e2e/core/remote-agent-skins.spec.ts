/**
 * Each agent on a remote gateway paints its own `display.skin` in a window that never picked a theme.
 * Two things used to hide it: a skin the gateway switched ONE agent to was saved as the window-wide
 * pick, and a stock theme saved that way kept covering every agent's skin on later launches.
 */
import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import {
  coreAppEnv,
  createCoreSandbox,
  launchCoreApp,
  REPO_ROOT,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'
import { startRemoteBackend } from './remote-helpers'

const AGENTS = { painter: '#262335', writer: '#402020' }

const SEED_CHATS = `
import sys
from pathlib import Path
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope

for agent in ('painter', 'writer'):
    with open_persistence(profile_scope(home=Path(sys.argv[1]) / 'profiles' / agent)) as db:
        db.sessions.create(NewSession(session_id=f'saved-{agent}', source='desktop', model='mock-model'))
        db.sessions.set_title(f'saved-{agent}', f'{agent} chat')
        db.messages.append_batch(f'saved-{agent}', [
            NewMessage.from_live({'role': 'user', 'content': 'hello'}),
            NewMessage.from_live({'role': 'assistant', 'content': f'{agent} reply'}),
        ])
`

function writeSkin(home: string, name: string, background: string): void {
  fs.mkdirSync(path.join(home, 'skins'), { recursive: true })
  fs.writeFileSync(
    path.join(home, 'skins', `${name}.yaml`),
    `name: ${name}\ncolors:\n  background: "${background}"\n  ui_accent: "#ff7edb"\n  banner_text: "#f4eee4"\n`
  )
}

async function openChat(page: Page, agent: string): Promise<void> {
  const row = page
    .locator('.portal-session-row')
    .filter({ hasText: `${agent} chat` })
    .first()

  if (!(await row.isVisible())) {
    const card = page.locator(`[data-slot="agent-group"][aria-label^="${agent} · "]`)
    await expect(card, 'the gateway listed its agent').toBeVisible({ timeout: 60_000 })
    await card.getByRole('button', { name: agent, exact: true }).click()
  }

  await row.click()
  await expect(page.getByText(`${agent} reply`, { exact: true }).first()).toBeVisible({ timeout: 30_000 })
}

for (const inherited of [null, 'portal']) {
  test(`agents on a remote gateway keep their own skins (saved window theme: ${inherited ?? 'none'})`, async () => {
    const cleanups: (() => Promise<unknown> | unknown)[] = []
    const client = createCoreSandbox('skin-client')
    const homelab = createCoreSandbox('skin-homelab')
    cleanups.push(client.cleanup, homelab.cleanup)

    try {
      const provider = await startScriptedProvider()
      cleanups.push(() => provider.close())
      seedUiPreferences(client.hermesHome, {
        ...DISCOVERY_SPLASHES_SEEN,
        ...(inherited && { 'hermes-desktop-theme-v2': inherited })
      })
      writeProviderHome(homelab.hermesHome, provider.url, 'gateway:\n  multiplex_profiles: true\n')

      for (const [agent, background] of Object.entries(AGENTS)) {
        const home = path.join(homelab.hermesHome, 'profiles', agent)
        writeProviderHome(home, provider.url, `display:\n  skin: ${agent}-skin\n`)
        writeSkin(home, `${agent}-skin`, background)
        writeSkin(home, `${agent}-second`, '#103010')
      }

      execFileSync(process.env.HERMES_E2E_PYTHON || 'python3', ['-c', SEED_CHATS, homelab.hermesHome], {
        cwd: REPO_ROOT,
        env: coreAppEnv(homelab)
      })
      const remote = await startRemoteBackend(homelab)
      cleanups.push(() => remote.kill())
      fs.writeFileSync(
        path.join(client.userDataDir, 'connections.json'),
        JSON.stringify({
          version: 2,
          primary: 'homelab',
          launchMode: 'primary',
          lastUsed: 'homelab',
          connections: [
            { id: 'local', kind: 'local', label: 'This device' },
            {
              id: 'homelab',
              kind: 'remote',
              label: 'Homelab',
              url: remote.url,
              authMode: 'token',
              token: { encoding: 'plain', value: remote.token }
            }
          ]
        }),
        { encoding: 'utf8', mode: 0o600 }
      )
      const { app, page } = await launchCoreApp(coreAppEnv(client))
      cleanups.push(() => app.close().catch(() => undefined))
      cleanups.push(() => page.screenshot({ path: test.info().outputPath('window.png') }).catch(() => undefined))

      const expectSkin = (name: string) =>
        expect(page.locator('html')).toHaveAttribute('data-hermes-theme', name, { timeout: 15_000 })

      await waitForInteractive(app, page)
      await openChat(page, 'painter')
      await expectSkin('painter-skin')
      await openChat(page, 'writer')
      await expectSkin('writer-skin')

      // A switch made on the gateway repaints that agent, and only that agent.
      const config = path.join(homelab.hermesHome, 'profiles', 'writer', 'config.yaml')
      fs.writeFileSync(config, fs.readFileSync(config, 'utf8').replace('writer-skin', 'writer-second'))
      await expectSkin('writer-second')
      await openChat(page, 'painter')
      await expectSkin('painter-skin')
      await openChat(page, 'writer')
      await expectSkin('writer-second')
    } finally {
      for (const cleanup of cleanups.reverse()) {
        await cleanup()
      }
    }
  })
}
