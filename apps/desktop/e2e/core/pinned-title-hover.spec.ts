/**
 * A Pinned row names its agent and machine beside the title. Hover hides that name for the row's
 * action, so its width must go to the title rather than leaving a gap beside clipped text.
 */

import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { REPO_ROOT } from './harness'

test('hovering or focusing a pinned row gives the hidden agent name’s width to the title', async ({ browser }) => {
  const page = await browser.newPage()

  await page.setContent(`
    <html data-shell="portal">
    <style>* { box-sizing: border-box; padding: 0; border: 0 } .portal-session-item { position: relative; width: 280px }</style>
    <div class="portal-sidebar">
      <div class="portal-session-item" data-actions="">
        <div class="portal-session-row">
          <button class="portal-session-open">
            <span class="portal-session-title">A pinned chat title long enough to be clipped at any width</span>
          </button>
          <span class="portal-session-meta">
            <span class="portal-session-meta-agent">Hermes · Server</span>
            <span class="portal-session-meta-sep">·</span>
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

  const title = page.locator('.portal-session-title')
  const width = () => title.evaluate(el => el.clientWidth)
  const agentWidth = await page.locator('.portal-session-meta-agent').evaluate(el => el.clientWidth)
  const rest = await width()

  expect(agentWidth).toBeGreaterThan(0)

  const expectWidened = async () => {
    expect(await width()).toBeGreaterThanOrEqual(rest + agentWidth)

    const titleBox = (await title.boundingBox())!
    const ageBox = (await page.locator('time').boundingBox())!

    // The age is invisible but still holds the space the action stands on.
    expect(titleBox.x + titleBox.width).toBeLessThanOrEqual(ageBox.x)
  }

  await title.hover()
  await expectWidened()

  await page.mouse.move(600, 400)
  expect(await width()).toBe(rest)

  await page.keyboard.press('Tab')
  await expect(page.locator('.portal-session-open')).toBeFocused()
  await expectWidened()

  await page.close()
})
