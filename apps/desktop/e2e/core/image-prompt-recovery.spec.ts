import fs from 'node:fs'
import path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import {
  composer,
  coreAppEnv,
  createCoreSandbox,
  launchCoreApp,
  recordWebSockets,
  send,
  waitForInteractive,
  webappLaunchLink,
  withWebapp,
  writeProviderHome
} from './harness'
import { gate, type ScriptedProvider, startScriptedProvider } from './provider'

const nativeImages = '\nagent:\n  image_input_mode: native\n'

async function reloadImageTurn(page: Page, provider: ScriptedProvider) {
  const hold = gate()
  const prompt = 'Describe the colors in U1-picture.'
  const progress = 'Checking the colors'
  const reply = 'The background is blue'
  const ws = recordWebSockets(page)
  provider.script('U1-picture', [
    {
      text: ['Inspecting the image.'],
      toolCalls: [{ name: 'todo_list', args: { todos: [{ id: '1', content: 'Check colors', status: 'in_progress' }] } }]
    },
    { text: [progress, `. ${reply}.`], holdAfterFirstChunk: hold }
  ])
  const viewport = page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()
  const prompts = viewport.locator('[data-slot="aui_user-message-root"]').filter({ hasText: prompt })
  try {
    await composer(page).evaluate(async editor => {
      const canvas = document.createElement('canvas')
      const ctx = canvas.getContext('2d')!
      ctx.fillStyle = '#3265cc'
      ctx.fillRect(0, 0, canvas.width, canvas.height)
      const png = await new Promise<Blob>(resolve => canvas.toBlob(blob => resolve(blob!)))
      const clipboardData = new DataTransfer()
      clipboardData.items.add(new File([png], 'picture.png', { type: 'image/png' }))
      editor.dispatchEvent(new ClipboardEvent('paste', { clipboardData, bubbles: true, cancelable: true }))
    })
    await expect(page.locator('[data-slot="composer-attachments"]').first()).toBeVisible()
    await send(page, prompt, 'Enter', ws)
    await expect(viewport).toContainText(progress)
    await expect(prompts).toHaveCount(1)
    // Reload after the tool round is stored and the live reply is journaled, before completion can clear it.
    await page.waitForFunction(
      text =>
        Object.entries(localStorage).some(
          ([key, value]) => key.includes('inflightTurnJournal') && value.includes(text)
        ),
      progress
    )
    await page.reload()
    await expect(viewport).toContainText(progress)
    await expect(page.locator('[data-slot="composer-root"]').getByRole('button', { name: 'Stop' })).toBeVisible()
    await expect(prompts).toHaveCount(1, { timeout: 5_000 })
    await expect(viewport.locator('[data-slot="aui_directive-image"] img')).toBeVisible()
    await expect(viewport.getByText('Inspecting the image.', { exact: true })).toHaveCount(1)
    hold.open()
    await expect(viewport).toContainText(reply)
    await expect(prompts).toHaveCount(1)
  } finally {
    hold.open()
  }
}

test('Webapp resumes a streaming image prompt once', async () => {
  await withWebapp('image', async (sandbox, provider, browser) => {
    fs.appendFileSync(path.join(sandbox.hermesHome, 'config.yaml'), nativeImages)
    const page = await browser.newPage()
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible()
    await reloadImageTurn(page, provider)
  })
})

test('Desktop resumes a streaming image prompt once', async () => {
  const sandbox = createCoreSandbox('image')
  const provider = await startScriptedProvider()
  writeProviderHome(sandbox.hermesHome, provider.url, nativeImages)
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))
  try {
    await waitForInteractive(app, page)
    await reloadImageTurn(page, provider)
  } finally {
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
})
