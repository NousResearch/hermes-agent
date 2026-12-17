import { setupMockBackend, waitForAppReady } from './fixtures'
import { expect, test } from './test'

test('pasted-content removal is visible and has an unobstructed target in both color modes', async () => {
  test.slow()
  const fixture = await setupMockBackend()

  try {
    await waitForAppReady(fixture, 120_000)
    const { page } = fixture
    const composer = page
      .locator('[data-slot="composer-root"] [contenteditable="true"]')
      .filter({ visible: true })
      .first()
    const remove = page.getByRole('button', { name: /^Remove Pasted content/ })

    for (const colorScheme of ['light', 'dark'] as const) {
      await page.emulateMedia({ colorScheme })
      await expect
        .poll(() => page.locator('html').evaluate(root => root.classList.contains('dark')))
        .toBe(colorScheme === 'dark')
      await composer.click()
      await composer.evaluate(editor => {
        const clipboardData = new DataTransfer()
        clipboardData.setData('text/plain', 'pasted line\n'.repeat(400))
        editor.dispatchEvent(new ClipboardEvent('paste', { clipboardData, bubbles: true, cancelable: true }))
      })
      await page.mouse.move(0, 0)
      await expect(remove).toBeVisible()
      await expect(remove).toHaveCSS('opacity', '1')
      const target = await remove.evaluate(button => {
        const bounds = button.getBoundingClientRect()
        // Check the full central 24px square, not just the center of the button.
        const x = bounds.x + bounds.width / 2
        const y = bounds.y + bounds.height / 2
        const reachable = [-11, 11].every(dx =>
          [-11, 11].every(dy => button.contains(document.elementFromPoint(x + dx, y + dy)))
        )
        return { height: bounds.height, reachable, width: bounds.width }
      })
      expect(target.width).toBeGreaterThanOrEqual(24)
      expect(target.height).toBeGreaterThanOrEqual(24)
      expect(target.reachable).toBe(true)

      if (colorScheme === 'light') {
        await remove.focus()
        await page.keyboard.press('Enter')
      } else {
        await remove.click()
      }
      await expect(remove).toHaveCount(0)
    }
  } finally {
    await fixture.cleanup()
  }
})
