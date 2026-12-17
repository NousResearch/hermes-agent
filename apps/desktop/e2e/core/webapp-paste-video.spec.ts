import { expect, test } from '@playwright/test'

import { composer, recordWebSockets, send, webappLaunchLink, withWebapp } from './harness'

test('pasting an image and video outside the Webapp editor keeps both on send', async () => {
  await withWebapp('paste-video', async (sandbox, provider, browser) => {
    const page = await browser.newPage()
    const ws = recordWebSockets(page)
    provider.script('U1-clip', [{ text: ['Received the attachments.'] }])
    await page.goto(webappLaunchLink(sandbox))
    const editor = composer(page)
    await editor.click()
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
    await expect(chips.locator('img')).toHaveCount(1)
    await expect(chips.getByText('movie.webm', { exact: true })).toBeVisible({ timeout: 10_000 })
    await expect(editor).toBeFocused()
    await send(page, 'Compare these in U1-clip.', 'Enter', ws)
    const thread = page.locator('[data-slot="aui_thread-viewport"]:visible')
    await expect(thread).toContainText('Received the attachments.')
    await expect(thread.locator('[data-slot="aui_directive-image"] img')).toBeVisible()
    await expect(thread.locator('video')).toHaveCount(1)
  })
})
