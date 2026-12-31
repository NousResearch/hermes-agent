import { expect, test } from '@playwright/test'

import { composer, recordWebSockets, send, webappLaunchLink, withWebapp } from './harness'

test('pasting an image and video outside the Webapp editor keeps both on send', async () => {
  await withWebapp('paste-video', async (sandbox, provider, browser) => {
    const page = await browser.newPage()
    const ws = recordWebSockets(page)
    provider.script('U1-start', [{ text: ['Ready for the clip.'] }])
    provider.script('U2-clip', [{ text: ['Received the attachments.'] }])
    await page.goto(webappLaunchLink(sandbox))
    await send(page, 'U1-start', 'Enter', ws)
    const thread = page.locator('[data-slot="aui_thread-viewport"]:visible')
    await expect(thread).toContainText('Ready for the clip.')
    const uploaded = Promise.withResolvers<number>()
    const release = Promise.withResolvers<void>()
    await page.route('**/api/chat/media-upload*', async route => {
      const response = await route.fetch()
      uploaded.resolve(response.status())
      await release.promise
      await route.fulfill({ response })
    })
    const editor = composer(page)
    const draft = 'Compare these in U2-clip.'
    await editor.fill(draft)
    await editor.blur()
    await page.evaluate(async () => {
      const canvas = document.createElement('canvas')
      const context = canvas.getContext('2d')!
      const stream = canvas.captureStream()
      const recorder = new MediaRecorder(stream, { mimeType: 'video/webm' })
      const movie = await new Promise<Blob>((resolve, reject) => {
        recorder.ondataavailable = event => resolve(event.data)
        recorder.onerror = reject
        recorder.start(1)
        context.fillRect(0, 0, canvas.width, canvas.height)
      })
      recorder.stop()
      stream.getTracks().forEach(track => track.stop())
      const png = await new Promise<Blob>(resolve => canvas.toBlob(blob => resolve(blob!)))
      const clipboardData = new DataTransfer()
      clipboardData.items.add(new File([png], 'still.png', { type: 'image/png' }))
      clipboardData.items.add(new File([movie], 'movie.webm', { type: 'video/webm' }))
      document.body.dispatchEvent(new ClipboardEvent('paste', { clipboardData, bubbles: true, cancelable: true }))
    })

    const chips = page.locator('[data-slot="composer-attachments"]:visible')
    try {
      expect(await uploaded.promise).toBe(200)
      await expect(chips.locator('img')).toHaveCount(1)
      await expect(editor).toBeFocused()
      await editor.press('Enter')
      await expect(editor).toHaveText(draft)
      await expect(page.getByText('Attaching…', { exact: true }).first()).toBeVisible()
    } finally {
      release.resolve()
    }
    await expect(chips.getByText('movie.webm', { exact: true })).toBeVisible({ timeout: 10_000 })
    await expect(editor).toBeFocused()
    await editor.press('Enter')
    await expect(thread).toContainText('Received the attachments.')
    await expect(thread.locator('[data-slot="aui_directive-image"] img')).toBeVisible()
    await expect(thread.locator('video')).toHaveCount(1)
    await expect(chips).toHaveCount(0)
  })
})
