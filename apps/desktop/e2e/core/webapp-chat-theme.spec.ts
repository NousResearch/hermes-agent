import { execFileSync } from 'node:child_process'
import { join } from 'node:path'

import { expect, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, coreAppEnv, REPO_ROOT, webappLaunchLink, withWebapp, writeProviderHome } from './harness'

test('in All profiles, opening a saved chat displays and edits its agent’s appearance', async () => {
  await withWebapp('chat-theme', async (sandbox, provider, browser) => {
    for (const agent of ['home', 'work']) {
      writeProviderHome(join(sandbox.hermesHome, 'profiles', agent), provider.url)
    }

    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.showAllProfiles': 'true',
      'hermes-desktop-profile-themes-v1': JSON.stringify({ home: 'noir', work: 'catppuccin' }),
      'hermes-desktop-profile-modes-v1': JSON.stringify({ home: 'dark', work: 'light' })
    })
    const seed = `
import sys
from pathlib import Path
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope

for agent, title, reply in [('home', 'Garden plan', 'The herb bed is ready.'), ('work', 'Meeting plan', 'The meeting starts at noon.')]:
    with open_persistence(profile_scope(home=Path(sys.argv[1]) / 'profiles' / agent)) as db:
        sid = 'saved-' + agent
        db.sessions.create(NewSession(session_id=sid, source='desktop', model='mock-model'))
        db.sessions.set_title(sid, title)
        db.messages.append_batch(sid, [
            NewMessage.from_live({'role': 'user', 'content': title}),
            NewMessage.from_live({'role': 'assistant', 'content': reply}),
        ])
`
    execFileSync(process.env.HERMES_E2E_PYTHON || 'python3', ['-c', seed, sandbox.hermesHome], {
      cwd: REPO_ROOT,
      env: coreAppEnv(sandbox)
    })
    const page = await browser.newPage({ viewport: { width: 1440, height: 960 } })
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible()

    const root = page.locator('html')
    const expectAppearance = async (theme: string, mode: string) => {
      await expect(root).toHaveAttribute('data-hermes-theme', theme, { timeout: 5000 })
      await expect(root).toHaveAttribute('data-hermes-mode', mode, { timeout: 5000 })
    }
    const openChat = async (title: string, reply: string) => {
      await page.locator('.portal-session-row').filter({ hasText: title }).click()
      await expect(page.getByText(reply, { exact: true }).first()).toBeVisible()
    }

    await page.getByRole('button', { name: 'New chat with this agent: work' }).click()
    await expect(page.getByRole('tab', { selected: true })).toContainText('Untitled chat')
    await openChat('Meeting plan', 'The meeting starts at noon.')
    await expectAppearance('catppuccin', 'light')

    // Resuming the other agent must not require a new draft or moving the window's API home.
    await openChat('Garden plan', 'The herb bed is ready.')
    await expectAppearance('noir', 'dark')

    const chatHash = await page.evaluate(() => window.location.hash)
    await page.evaluate(() => {
      window.location.hash = '#/settings?tab=config:appearance'
    })
    await expect(page.getByText(/Saved for home —/)).toBeVisible()
    await page.getByRole('button', { name: /^Ember\b/ }).click()
    await page.getByRole('group', { name: 'Color mode' }).getByText('Light', { exact: true }).click()
    await expectAppearance('ember', 'light')
    await page.evaluate(hash => {
      window.location.hash = hash
    }, chatHash)
    await expect(composer(page)).toBeVisible()

    await openChat('Meeting plan', 'The meeting starts at noon.')
    await expectAppearance('catppuccin', 'light')
    await openChat('Garden plan', 'The herb bed is ready.')
    await expectAppearance('ember', 'light')
  })
})
