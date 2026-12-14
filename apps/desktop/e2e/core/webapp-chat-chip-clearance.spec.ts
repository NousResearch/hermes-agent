import fs from 'node:fs'
import path from 'node:path'

import { expect, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, recordWebSockets, send, webappLaunchLink, withWebapp, writeProviderHome } from './harness'
import { gate } from './provider'

test('agent identity stays clear of delegated work when the chat pane narrows', async () => {
  const hold = gate()
  await withWebapp('chat-chip-clearance', async (sandbox, provider, browser) => {
    writeProviderHome(path.join(sandbox.hermesHome, 'profiles', 'review'), provider.url)
    // A local-only cluster exercises the real placement labels without a second gateway.
    fs.appendFileSync(
      path.join(sandbox.hermesHome, 'config.yaml'),
      `
delegation:
  prefix_stagger_seconds: 0
  cluster:
    enabled: true
    name: workstation
    projects: {demo: ${JSON.stringify(sandbox.home)}}
    toolsets: [file]
    peers: {}
`
    )
    seedUiPreferences(sandbox.hermesHome, { 'hermes.desktop.interfaceMode.v1': 'advanced' })
    const page = await browser.newPage({ viewport: { height: 720, width: 860 } })
    const ws = recordWebSockets(page)
    const chip = page.getByTestId('chat-agent-chip')
    const viewport = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()
    const tasks = [{ goal: 'Inspect README.md' }, { goal: 'Inspect LICENSE' }]
    provider.scriptPrompt('inspect', 'Inspect ', [{ holdAfterFirstChunk: hold, text: ['Reading ', 'done.'] }])
    provider.script('U1-delegate', [
      { toolCalls: [{ args: { tasks }, name: 'delegate_task' }] },
      { holdAfterFirstChunk: hold, text: ['Checking the files.', ' Both files checked.'] }
    ])

    try {
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(chip).toHaveCount(0)
      await send(page, 'U1-delegate check two files', 'Enter', ws)
      const card = viewport.locator('[data-delegate-card]').first()
      const machine = card.locator('[data-slot="subagent-machine"]').first()
      await expect(machine).toContainText('workstation')
      await expect(viewport).toContainText('Checking the files.')
      await expect(chip).toBeVisible()

      // Check the scroller's edge, not just the current task position: scrolling
      // must never move a task title or host underneath the badge.
      for (const width of [860, 390]) {
        await page.setViewportSize({ height: 660, width })
        await expect(machine).toBeInViewport({ timeout: 5000 })
        await expect
          .poll(async () => {
            const badge = await chip.boundingBox()
            const thread = await viewport.boundingBox()
            return badge && thread && thread.y - (badge.y + badge.height)
          })
          .toBeGreaterThanOrEqual(0)
      }

      // In a wide pane the badge fits beside the column without costing a row.
      await page.setViewportSize({ height: 900, width: 2300 })
      await expect
        .poll(async () => {
          const badge = await chip.boundingBox()
          const thread = await viewport.boundingBox()
          const task = await card.boundingBox()
          return badge && thread && task && badge.y >= thread.y && badge.x + badge.width <= task.x
        })
        .toBe(true)
      hold.open()
      await expect(viewport).toContainText('Both files checked.')
    } finally {
      hold.open()
    }
  })
})
