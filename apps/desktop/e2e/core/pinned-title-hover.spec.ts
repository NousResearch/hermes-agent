/**
 * A Pinned row names its agent and machine beside the title. Hover hides that name for the row's
 * action, so its width must go to the title rather than leaving a gap beside clipped text.
 */

import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { REPO_ROOT } from './harness'

async function mountRow(page: Page, badge = '') {
  await page.setContent(`
    <html data-shell="portal">
    <style>* { box-sizing: border-box; padding: 0; border: 0 } .portal-session-item { width: 280px }</style>
    <div class="portal-sidebar">
      <div class="portal-session-item" data-actions="">
        <div class="portal-session-row">
          <button class="portal-session-open" aria-label="Chat" aria-describedby="agent">
            <span class="portal-session-title">A pinned chat title long enough to be clipped at any width</span>
          </button>
          <span class="portal-session-meta">
            <span class="portal-session-meta-agent" id="agent" aria-label="Agents: Hermes · Server">Hermes · Server</span>
            <span class="portal-session-meta-sep" aria-hidden="true">·</span>
            ${badge}
            <time>6d</time>
          </span>
        </div>
        <button class="portal-row-action">…</button>
      </div>
    </div></html>`)

  for (const file of [
    'redesign/tokens/space.css',
    'redesign/tokens/sidebar.css',
    'chat/sidebar/portal/portal-sidebar.css'
  ]) {
    await page.addStyleTag({ path: path.join(REPO_ROOT, 'apps/desktop/src/app', file) })
  }

  const box = async (selector: string) => (await page.locator(selector).boundingBox())!
  const title = page.locator('.portal-session-title')
  const rest = (await box('.portal-session-title')).width
  const agentWidth = (await box('.portal-session-meta-agent')).width

  expect(await title.evaluate(el => el.scrollWidth > el.clientWidth)).toBe(true)
  expect(agentWidth).toBeGreaterThan(1)

  const expectWidened = async () => {
    const { width, x } = await box('.portal-session-title')

    expect(width).toBeGreaterThanOrEqual(rest + agentWidth)
    expect(x + width).toBeLessThanOrEqual((await box('.portal-row-action')).x)
    // The age is invisible but still holds the space the action stands on.
    expect(x + width).toBeLessThanOrEqual((await box('time')).x)
  }

  const expectResting = async () => expect((await box('.portal-session-title')).width).toBe(rest)

  return { box, expectResting, expectWidened, title }
}

test('hover and keyboard focus give the hidden agent name’s width to the title', async ({ page }) => {
  const { expectResting, expectWidened, title } = await mountRow(page)

  await title.hover()
  await expectWidened()

  await page.mouse.move(600, 400)
  await expectResting()

  await page.keyboard.press('Tab')

  const open = page.locator('.portal-session-open')

  await expect(open).toBeFocused()
  await expectWidened()
  // Clipped from view, the agent and machine are still there to be read out.
  await expect(open).toHaveAccessibleDescription('Agents: Hermes · Server')
  await expect(page.locator('.portal-sidebar')).toMatchAriaSnapshot('- text: /Hermes · Server/')
})

test('crossing onto the source badge restores the agent name without moving the badge', async ({ page }) => {
  const { box, expectResting, expectWidened, title } = await mountRow(
    page,
    '<span class="portal-session-source-badge" role="img" aria-label="Telegram" tabindex="0"></span>'
  )

  const fixed = async () => [
    await box('.portal-session-source-badge'),
    await box('time'),
    await box('.portal-row-action')
  ]

  const rest = await fixed()

  await title.hover()
  await expectWidened()
  expect(await fixed()).toEqual(rest)

  await page.locator('.portal-session-source-badge').hover()
  await expectResting()
  expect(await fixed()).toEqual(rest)

  await title.hover()
  await expectWidened()
})
