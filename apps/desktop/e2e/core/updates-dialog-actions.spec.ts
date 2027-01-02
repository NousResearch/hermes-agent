import { fileURLToPath } from 'node:url'

import { type Browser, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))

const FIXTURE_HTML = `<!doctype html>
<html lang="en">
<head><meta charset="utf-8"></head>
<body style="margin:0"><div id="root"></div>
<script type="module">
const params = new URLSearchParams(location.search)
const work = Array.from({ length: Number(params.get('work')) }, (_, i) => ({
  elapsed_s: 65, kind: 'chat', profile: 'default', session_id: 'local-' + i, title: 'Running chat ' + (i + 1)
}))
const status = {
  behind: 8,
  branch: 'release',
  commits: Array.from({ length: 8 }, (_, i) => ({
    at: 1, author: 'dev', sha: String(i).repeat(40), summary: 'fix(desktop): change number ' + i + ' with a summary long enough to wrap onto a second line in the dialog'
  })),
  fetchedAt: Date.now(), mechanism: 'app-installer', preparedVersion: '26.1230.6.4714', supported: true, updateAvailable: true
}
// A source install on macOS or Linux, where the user may also stop the work.
if (params.has('posix')) {
  Object.assign(status, { mechanism: 'posix-handoff', preparedVersion: undefined })
}
// Packaged builds read their rows from the release page, which can answer after the dialog has painted.
if (params.has('notes')) {
  Object.assign(status, { branch: undefined, channel: 'canary', commits: [], releaseTag: 'canary.20261230T064714Z-v1.1.2' })
}
window.__applied = []
window.hermesDesktop = {
  updates: {
    apply: async opts => {
      window.__applied.push(opts)
      return opts?.confirmActiveWork ? { handedOff: true, ok: true } : { activeWork: work, error: 'active-work', canStopActiveWork: params.has('posix'), ok: false }
    },
    check: async () => status
  }
}
await import('/src/styles.css')
await import('/src/app/redesign/tokens/index.css')
await import('/src/app/redesign/portal-stylesheets.ts')
const React = (await import('react')).default
const { createRoot } = await import('react-dom/client')
const { I18nProvider } = await import('/src/i18n/index.ts')
const { RootTooltipProvider } = await import('/src/components/ui/tooltip.tsx')
const { ThemeProvider } = await import('/src/themes/context.tsx')
const { $shellChoice, installShellAttribute } = await import('/src/store/shell-variant.ts')
const { $updateOverlayTarget, $updateStatus, setUpdateOverlayOpen } = await import('/src/store/updates.ts')
const { UpdatesOverlay } = await import('/src/app/updates-overlay.tsx')
$shellChoice.set(params.get('shell') === 'portal')
installShellAttribute()
$updateStatus.set(status)
$updateOverlayTarget.set('client')
const h = React.createElement
createRoot(document.getElementById('root')).render(
  h(I18nProvider, { configClient: null, initialLocale: 'en' }, h(ThemeProvider, null, h(RootTooltipProvider, null, h(UpdatesOverlay))))
)
setUpdateOverlayOpen(true)
</script></body></html>`

let server: ViteDevServer
let browser: Browser
let url: string

test.describe.configure({ timeout: 90_000 })

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/updates-dialog-actions`,
    configFile: `${desktopRoot}/vite.config.ts`,
    plugins: [
      {
        configureServer(vite) {
          vite.middlewares.use('/updates-dialog-actions', async (_req, res, next) => {
            try {
              res.setHeader('Content-Type', 'text/html')
              res.end(await vite.transformIndexHtml('/updates-dialog-actions', FIXTURE_HTML))
            } catch (error) {
              next(error)
            }
          })
        },
        name: 'updates-dialog-actions-fixture'
      }
    ],
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false }
  })
  await server.listen()
  url = `${server.resolvedUrls!.local[0]}updates-dialog-actions`
  browser = await launchCoreChromium()
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

/** Whether a real pointer at the element's centre would land on it: not clipped, covered or off screen. */
const reachable = (page: Page, role: 'button' | 'text', name: string) => {
  const target =
    role === 'button' ? page.getByRole('button', { exact: true, name }) : page.getByText(name, { exact: true })

  return target.evaluate(el => {
    const r = el.getBoundingClientRect()
    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)

    return Boolean(hit && (el === hit || el.contains(hit)))
  })
}

for (const [shell, work, heading] of [
  ['portal', 1, '1 active task is running'],
  ['portal', 12, '12 active tasks are running'],
  ['classic', 1, '1 active task is running'],
  ['classic', 12, '12 active tasks are running']
] as const) {
  test(`${shell}: a short window keeps the update buttons in view, and the ${work} running`, async () => {
    const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height: 480, width: 800 } })

    await page.goto(`${url}?shell=${shell}&work=${work}`)

    const dialog = page.getByRole('dialog')
    const install = page.getByRole('button', { exact: true, name: 'Restart to update' })
    await expect(install).toBeAttached({ timeout: 60_000 })

    await expect.poll(() => reachable(page, 'button', 'Restart to update')).toBe(true)
    expect(await reachable(page, 'button', 'Maybe later')).toBe(true)

    if (process.env.UPDATES_DIALOG_SHOTS) {
      await page.screenshot({ path: `${process.env.UPDATES_DIALOG_SHOTS}/${shell}-${work}-first.png` })
    }

    // The rest of the dialog is still there to scroll to.
    const body = dialog.locator('[data-dialog-body]')
    await body.hover({ position: { x: 100, y: 100 } })
    await page.mouse.wheel(0, 4000)
    await expect
      .poll(() => body.evaluate(el => el.scrollTop > 0 && el.scrollHeight - el.scrollTop - el.clientHeight < 2))
      .toBe(true)
    await page.mouse.wheel(0, -4000)
    await expect.poll(() => body.evaluate(el => el.scrollTop)).toBe(0)

    // The next press confirms, so the work it would stop has to be in view, not under the buttons.
    await install.click()
    await expect(page.getByText(heading)).toBeAttached()
    await expect.poll(() => reachable(page, 'text', heading)).toBe(true)
    expect(await reachable(page, 'text', 'Running chat 1')).toBe(true)
    expect(await reachable(page, 'button', 'Restart to update')).toBe(true)
    expect(await page.evaluate(() => (window as unknown as { __applied: unknown[] }).__applied)).toEqual([{}])

    if (process.env.UPDATES_DIALOG_SHOTS) {
      await page.screenshot({ path: `${process.env.UPDATES_DIALOG_SHOTS}/${shell}-${work}-notice.png` })
    }

    await page.close()
  })
}

for (const shell of ['portal', 'classic']) {
  test(`${shell}: release notes that arrive late leave the running work and a focused link in view`, async () => {
    const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height: 480, width: 800 } })
    let answer = () => {}
    const answered = new Promise<void>(resolve => (answer = resolve))

    await page.route('https://api.github.com/**', async route => {
      await answered
      await route.fulfill({
        json: { body: ['## Highlights', ...[1, 2, 3, 4, 5].map(n => `- Highlight ${n}`)].join('\n') }
      })
    })
    await page.goto(`${url}?shell=${shell}&work=1&notes=1`)

    const heading = page.getByText('1 active task is running')
    await page.getByRole('button', { exact: true, name: 'Restart to update' }).click({ timeout: 60_000 })
    await expect(heading).toBeAttached()
    await expect(page.getByText('Highlight 5')).toHaveCount(0)
    answer()
    await expect(page.getByText('Highlight 5')).toBeAttached()
    await expect.poll(() => reachable(page, 'text', '1 active task is running')).toBe(true)
    expect(await reachable(page, 'text', 'Running chat 1')).toBe(true)

    // Tab must not leave the focused link behind the pinned buttons.
    const link = page.getByRole('link', { name: 'Release notes' })
    await page.locator('[data-dialog-body]').evaluate(el => el.scrollTo(0, 0))
    await link.focus()
    await expect
      .poll(() =>
        link.evaluate(el => {
          const r = el.getBoundingClientRect()

          return el.contains(document.elementFromPoint(r.left + r.width / 2, r.bottom - 2))
        })
      )
      .toBe(true)

    await page.close()
  })
}

for (const [shell, height] of [
  ['portal', 660],
  ['classic', 600]
] as const) {
  test(`${shell}: a double-click does not confirm the running work it has only just listed`, async () => {
    const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height, width: 800 } })
    await page.goto(`${url}?shell=${shell}&work=1`)

    const install = page.getByRole('button', { exact: true, name: 'Restart to update' })
    const applied = () => page.evaluate(() => (window as unknown as { __applied: unknown[] }).__applied)
    await expect.poll(() => reachable(page, 'button', 'Restart to update'), { timeout: 60_000 }).toBe(true)
    const box = (await install.boundingBox())!
    const [x, y] = [box.x + box.width / 2, box.y + box.height / 2]
    await page.mouse.move(x, y)
    await page.mouse.down()
    await page.mouse.up()
    await expect(page.getByText('1 active task is running')).toBeAttached()

    // The pinned button is still under the pointer, so the second click lands on it.
    await expect
      .poll(() => install.evaluate((el, at) => el.contains(document.elementFromPoint(at[0], at[1])), [x, y]))
      .toBe(true)
    await page.mouse.down({ clickCount: 2 })
    await page.mouse.up({ clickCount: 2 })
    expect(await applied()).toEqual([{}])

    await install.click()
    await expect.poll(applied).toEqual([{}, { confirmActiveWork: true }])
    await page.close()
  })
}

const STOP = 'Stop active work & update now'
const CONFIRM = 'Stop & update now'

/** The dialog of a source install that has just named its running work, and what it asked Electron for so far. */
async function openStopChoice(shell: string, height: number) {
  const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height, width: 800 } })
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  await page.goto(`${url}?shell=${shell}&work=3&posix=1`)
  await page.getByRole('button', { exact: true, name: 'Update now' }).click({ timeout: 60_000 })
  const stop = page.getByRole('button', { exact: true, name: STOP })
  await expect(stop).toBeAttached()

  return {
    applied: () => page.evaluate(() => (window as unknown as { __applied: unknown[] }).__applied),
    confirm: page.getByRole('button', { exact: true, name: CONFIRM }),
    errors,
    page,
    stop
  }
}

for (const shell of ['portal', 'classic']) {
  // scrollIntoView answers a promise in Chromium; handed to React as an effect's cleanup, it took the app down.
  for (const leave of ['Back', 'Maybe later', 'Update when idle', 'Escape']) {
    test(`${shell}: the confirm step closes cleanly on ${leave}`, async () => {
      const { applied, confirm, errors, page, stop } = await openStopChoice(shell, 700)
      await stop.click()
      await expect.poll(() => reachable(page, 'button', CONFIRM), { timeout: 5000 }).toBe(true)

      if (leave === 'Escape') {
        await page.keyboard.press('Escape')
      } else {
        await page.getByRole('button', { exact: true, name: leave }).click()
      }

      await expect(confirm).toHaveCount(0)
      await expect(page.getByRole('dialog')).toHaveCount(leave === 'Back' || leave === 'Update when idle' ? 1 : 0)
      expect(errors).toEqual([])
      expect(await applied()).toEqual(leave === 'Update when idle' ? [{}, { confirmActiveWork: true }] : [{}])
      await page.close()
    })
  }

  // The scroll puts the confirm button where the pointer already is.
  for (const [name, clickCount, pause] of [
    ['a double-click', 2, 100],
    ['a slow double-click', 2, 700],
    ['two quick single clicks', 1, 250]
  ] as const) {
    test(`${shell}: ${name} on the stop button does not confirm it`, async () => {
      let landed = 0

      for (const height of [480, 540, 600, 720, 860]) {
        const { applied, confirm, page, stop } = await openStopChoice(shell, height)
        await stop.scrollIntoViewIfNeeded()
        const box = (await stop.boundingBox())!
        const [x, y] = [box.x + box.width * 0.75, box.y + box.height / 2]
        await page.mouse.move(x, y)
        await page.mouse.down()
        await page.mouse.up()
        await expect(confirm).toBeAttached()
        await page.waitForTimeout(pause)
        landed += Number(await confirm.evaluate((el, at) => el.contains(document.elementFromPoint(at[0], at[1])), [x, y]))
        await page.mouse.down({ clickCount })
        await page.mouse.up({ clickCount })
        expect(await applied()).toEqual([{}])
        await page.close()
      }

      expect(landed, 'the second click reached the confirm button at least once').toBeGreaterThan(0)
    })
  }

  for (const input of ['pointer', 'keyboard']) {
    test(`${shell}: the confirm step takes a deliberate answer by ${input}`, async () => {
      const { applied, confirm, errors, page, stop } = await openStopChoice(shell, 700)
      await stop.focus()
      await page.keyboard.press('Enter')
      await expect(confirm).toBeAttached()

      if (input === 'keyboard') {
        await confirm.focus()
        await page.keyboard.press('Enter')
      } else {
        await page.waitForTimeout(600)
        await confirm.click()
      }

      await expect.poll(applied).toEqual([{}, { confirmActiveWork: true, stopActiveWork: true }])
      await expect(confirm).toHaveCount(0)
      expect(errors).toEqual([])
      await page.close()
    })
  }
}
