import { type Browser, chromium, expect, type Page, test } from '@playwright/test'

import { serveWebappFixture } from './webapp-fixture'

// The composer's prompt-height grip, as the user sees it: the real transcript and ChatBar under the
// production stylesheets (src/test/webapp-composer-height-grip.fixture.tsx), the saved limit read
// from localStorage as in the app.

let fixture: Awaited<ReturnType<typeof serveWebappFixture>>
let browser: Browser

test.beforeAll(async () => {
  fixture = await serveWebappFixture('webapp-composer-height-grip')
  browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
})

test.afterAll(async () => {
  await browser?.close()
  await fixture?.close()
})

interface Open {
  prefs?: Record<string, string>
  query?: string
  viewport?: { height: number; width: number }
}

async function open({ prefs = {}, query = '', viewport = { height: 900, width: 1280 } }: Open = {}) {
  const page = await browser.newPage({ reducedMotion: 'reduce', viewport })

  await page.addInitScript(entries => {
    for (const [key, value] of Object.entries(entries)) {
      window.localStorage.setItem(key, value)
    }

    // Chromium reports a ResizeObserver loop as an ErrorEvent on window, not on the console.
    const errors: string[] = []
    Object.assign(window, { pageErrors: errors })
    window.addEventListener('error', event => errors.push(String(event.message)))
  }, prefs)
  await page.goto(`${fixture.url}${query}`)
  await expect(page.locator("[data-slot='composer-rich-input']")).toBeVisible()

  return page
}

const pageErrors = (page: Page) => page.evaluate(() => (window as unknown as { pageErrors: string[] }).pageErrors)

/** Waits until the card stops moving: its padding and the editor's cap ease, and the stylesheets
 *  and fonts may land after the first paint. */
async function settled(page: Page) {
  await page.evaluate(async () => {
    await document.fonts.ready
    const frame = () => new Promise(resolve => requestAnimationFrame(resolve))
    const surface = document.querySelector<HTMLElement>("[data-slot='composer-surface']")!
    let last = ''

    for (let i = 0; i < 60; i += 1) {
      await frame()
      const now = JSON.stringify(surface.getBoundingClientRect())

      if (now === last && surface.getAnimations({ subtree: true }).length === 0) {
        return
      }

      last = now
    }
  })
}

test('a short viewport or a raised keyboard keeps the shell layout: no limit, no grip', async () => {
  const prefsCases: Record<string, string>[] = [{}, { 'hermes.desktop.composerInputMax': '400' }]

  for (const signal of ['data-viewport-short', 'data-virtual-keyboard']) {
    const layouts = []

    for (const prefs of prefsCases) {
      const page = await open({ prefs })

      // The browser-viewport signals lib/browser-viewport.ts publishes on <html>.
      await page.evaluate(
        name => document.documentElement.setAttribute(name, name.endsWith('keyboard') ? 'open' : ''),
        signal
      )
      await settled(page)
      layouts.push({
        editorMax: await page
          .locator("[data-slot='composer-rich-input']")
          .evaluate(element => getComputedStyle(element).maxHeight),
        grip: await page
          .locator("[data-slot='composer-height-handle']")
          .evaluate(element => getComputedStyle(element).display)
      })
      await page.close()
    }

    const [plain, chosen] = layouts

    expect(chosen.editorMax, signal).toBe(plain.editorMax)
    expect(chosen.grip, signal).toBe('none')
  }
})

test('the grip applies from exactly 640px wide and above 30rem (480px) tall', async () => {
  const cases = [
    { applies: true, viewport: { height: 481, width: 640 } },
    { applies: false, viewport: { height: 481, width: 639 } },
    { applies: false, viewport: { height: 480, width: 640 } }
  ]

  for (const { applies, viewport } of cases) {
    const label = `${viewport.width}x${viewport.height}`
    const page = await open({ viewport })
    const grip = await page
      .locator("[data-slot='composer-height-handle']")
      .evaluate(element => getComputedStyle(element).display)

    expect(grip === 'none', label).toBe(!applies)
    await page.close()
  }

  // The new-chat landing's centred composer keeps the shell's cap.
  const landing = await open({ query: '?landing=1' })
  expect(
    await landing
      .locator("[data-slot='composer-height-handle']")
      .evaluate(element => getComputedStyle(element).display)
  ).toBe('none')
  await landing.close()
})

test('dragging the grip sets the editor ceiling; a long draft then scrolls inside it', async () => {
  const page = await open()
  const grip = page.locator("[data-slot='composer-height-handle']")
  const editor = page.locator("[data-slot='composer-rich-input']")

  await expect(grip).toHaveAttribute('role', 'separator')
  const start = (await grip.boundingBox())!
  // The grip primitive's 48x16 target.
  expect([Math.round(start.width), Math.round(start.height)]).toEqual([48, 16])
  const x = start.x + start.width / 2
  const y = start.y + start.height / 2

  // A long drag, many frames: the grip writes at most once a frame and never loops the observer.
  await page.mouse.move(x, y)
  await page.mouse.down()

  for (let step = 1; step <= 60; step += 1) {
    await page.mouse.move(x, y - step * 4)
  }

  // The editor follows the pointer while the grip is held.
  await expect.poll(async () => (await editor.boundingBox())!.height).toBeGreaterThan(200)
  await page.mouse.up()
  const limit = Number(await page.evaluate(() => window.localStorage.getItem('hermes.desktop.composerInputMax')))

  expect(limit).toBeGreaterThan(200)
  await expect(grip).toHaveAttribute('aria-valuenow', String(limit))

  // A ceiling, not a height: the empty draft settles back to its resting size.
  await expect.poll(async () => (await editor.boundingBox())!.height).toBeLessThan(limit - 100)

  await editor.click()
  await page.keyboard.insertText('A draft long enough to pass the ceiling and scroll inside the editor. '.repeat(120))
  await expect.poll(async () => Math.round((await editor.boundingBox())!.height)).toBeGreaterThanOrEqual(limit - 2)
  const scroll = await editor.evaluate(element => ({ client: element.clientHeight, height: element.scrollHeight }))

  expect((await editor.boundingBox())!.height).toBeLessThanOrEqual(limit + 2)
  expect(scroll.height).toBeGreaterThan(scroll.client)
  expect((await pageErrors(page)).filter(text => text.includes('ResizeObserver loop'))).toEqual([])
  await page.close()
})

test('the grip keeps focus and announces the shell cap again after Enter resets it', async () => {
  const page = await open()
  const grip = page.locator("[data-slot='composer-height-handle']")
  const editorCap = () =>
    page.locator("[data-slot='composer-rich-input']").evaluate(element => getComputedStyle(element).maxHeight)

  const cap = await editorCap()
  const shellCap = String(Math.round(parseFloat(cap)))

  await expect(grip).toHaveAttribute('aria-valuenow', shellCap)
  await grip.focus()

  for (const key of ['ArrowUp', 'End']) {
    await page.keyboard.press(key)
    await expect(grip).not.toHaveAttribute('aria-valuenow', shellCap)
    // The editor eases to the new cap; let it get there, as it has by the time anyone presses Enter.
    await expect.poll(editorCap).toBe(`${await grip.getAttribute('aria-valuenow')}px`)

    // Enter, and what a screen reader hears in the same task: the reset is announced with the reset,
    // not whenever the card next happens to resize.
    const announced = await grip.evaluate(element => {
      element.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Enter' }))

      return element.getAttribute('aria-valuenow')
    })

    expect(announced, `after ${key}, Enter`).toBe(shellCap)

    expect([null, 'null']).toContain(
      await page.evaluate(() => window.localStorage.getItem('hermes.desktop.composerInputMax'))
    )
    await expect.poll(editorCap).toBe(cap)
    await expect(grip, `after ${key}, Enter`).toBeFocused()
  }

  await page.close()
})

test('the grip shows at full strength while hovered, focused or held, even with the pointer on the card', async () => {
  const page = await open()
  const grip = page.locator("[data-slot='composer-height-handle']")
  const opacity = () => grip.evaluate(element => getComputedStyle(element).opacity)
  const box = (await grip.boundingBox())!

  // The pointer on the card shows the grip dimmed, as a hint.
  const editorBox = (await page.locator("[data-slot='composer-rich-input']").boundingBox())!
  await page.mouse.move(editorBox.x + editorBox.width / 2, editorBox.y + editorBox.height / 2)
  await expect.poll(opacity).toBe('0.45')

  // Keyboard focus with the pointer still on the card.
  await grip.focus()
  expect(await grip.evaluate(element => element.matches(':focus-visible'))).toBe(true)
  await expect.poll(opacity).toBe('1')

  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
  await grip.evaluate(element => (element as HTMLElement).blur())
  await expect.poll(opacity).toBe('1')

  await page.mouse.down()
  await page.mouse.move(box.x + box.width / 2, box.y - 40)
  await expect.poll(opacity).toBe('1')
  await page.mouse.up()
  await page.close()
})
