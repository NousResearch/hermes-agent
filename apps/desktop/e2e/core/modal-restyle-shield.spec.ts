import { fileURLToPath } from 'node:url'

import { type Browser, expect, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))

test.describe.configure({ timeout: 60_000 })

let server: ViteDevServer
let browser: Browser
let url: string

const FIXTURE_HTML = `<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><link rel="stylesheet" href="/src/styles.css"></head>
<body style="margin:0">
  <span aria-hidden="true" data-radix-focus-guard="" style="outline:none;opacity:0;position:fixed;pointer-events:none" tabindex="-1"></span>
  <div id="root">
    <button id="bg-btn" style="position:fixed;left:20px;top:20px;width:100px;height:40px">BG</button>
    <div id="overlay-view" data-overlay-surface="" style="position:fixed;left:20px;top:80px;width:100px;height:40px;z-index:50">Settings</div>
    <div id="onboarding" style="position:fixed;left:20px;top:140px;width:100px;height:40px;z-index:var(--z-onboarding)">Guide</div>
    <iframe id="root-iframe" srcdoc="<p>hi</p>" style="position:fixed;left:20px;top:200px;width:100px;height:40px;border:0;z-index:60"></iframe>
    <webview id="root-webview" style="display:block;position:fixed;left:20px;top:260px;width:100px;height:40px;z-index:60"></webview>
  </div>
  <div id="find-bar" class="portal-find-bar pointer-events-auto" style="position:fixed;left:200px;top:20px;width:100px;height:40px;z-index:50">Find</div>
  <div id="toast-region" class="hermes-toast-region pointer-events-none" style="position:fixed;left:200px;top:80px;width:100px;height:40px;z-index:var(--z-over-modal)">
    <div id="toast-card" class="hermes-toast-surface pointer-events-auto" style="width:100%;height:100%">Toast</div>
  </div>
  <div id="win-ctrl" data-window-controls="" class="pointer-events-auto" style="position:fixed;left:200px;top:140px;width:100px;height:40px;z-index:var(--z-window-controls)">Win</div>
  <div id="floating-host" data-floating-composer-target="main" style="display:contents">
    <button id="floating-composer" style="position:fixed;left:200px;top:200px;width:100px;height:40px;z-index:var(--z-modal-popover)">Composer</button>
    <div id="floating-drawer" data-modal-inert="" style="position:fixed;left:200px;top:260px;width:100px;height:40px;z-index:var(--z-modal-popover)">/list</div>
  </div>
  <div id="bph-menu" data-browser-portal-host="menu"><div id="bph-nonmodal" style="position:fixed;left:200px;top:320px;width:100px;height:40px">BPH</div></div>
  <div id="setup-stage" data-modal-inert="" style="position:fixed;left:380px;top:180px;width:240px;height:180px;z-index:var(--z-setup)">
    <button id="setup-card" style="position:fixed;left:400px;top:200px;width:100px;height:40px">Card</button>
    <div data-radix-portal="">
      <button id="setup-menu-item" data-radix-dismissable-layer="" style="position:fixed;left:400px;top:260px;width:100px;height:40px;z-index:var(--z-modal-popover);pointer-events:auto">Account</button>
    </div>
  </div>
  <div data-radix-portal="">
    <button id="radix-menu" data-radix-dismissable-layer="" style="position:fixed;left:400px;top:20px;width:100px;height:40px;z-index:50;pointer-events:auto">Menu</button>
  </div>
  <div id="radix-dialog-portal" data-radix-portal="">
    <div data-radix-dismissable-layer="" style="position:fixed;left:400px;top:80px;width:100px;height:40px;z-index:var(--z-modal);pointer-events:auto">
      <iframe id="dialog-iframe" srcdoc="<p>in</p>" style="width:100%;height:100%;border:0"></iframe>
    </div>
  </div>
  <script>
    window.__hits = [];
    for (const el of document.querySelectorAll('[id]')) {
      el.addEventListener('click', (e) => { if (e.target === el) window.__hits.push(el.id); });
    }
  </script>
</body></html>`

const SHEET_FIXTURE_HTML = `<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><link rel="stylesheet" href="/src/styles.css"></head>
<body style="margin:0"><div id="root"></div>
<script type="module">
import React from 'react'
import { createRoot } from 'react-dom/client'
import { Sheet, SheetContent, SheetTitle } from '/src/components/ui/sheet.tsx'
window.__bgClicks = 0
function App() {
  const [open, setOpen] = React.useState(true)
  return React.createElement(React.Fragment, null,
    React.createElement('button', {
      id: 'ws-btn',
      style: { position: 'fixed', left: '40px', top: '40px', width: '120px', height: '40px' },
      onClick: () => { window.__bgClicks += 1 }
    }, 'Workspace'),
    React.createElement(Sheet, { modal: true, open, onOpenChange: setOpen },
      React.createElement(SheetContent, { showCloseButton: false, side: 'right' },
        React.createElement(SheetTitle, null, 'Details'),
        React.createElement('div', null, 'Body')
      )
    )
  )
}
createRoot(document.getElementById('root')).render(React.createElement(App))
</script></body></html>`

let sheetUrl: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/modal-restyle-shield`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'modal-restyle-shield-fixture',
        configureServer(vite) {
          vite.middlewares.use('/modal-restyle-shield', async (_req, res, next) => {
            try {
              res.setHeader('Content-Type', 'text/html')
              res.end(await vite.transformIndexHtml('/modal-restyle-shield', FIXTURE_HTML))
            } catch (error) {
              next(error)
            }
          })
          vite.middlewares.use('/modal-restyle-sheet', async (_req, res, next) => {
            try {
              res.setHeader('Content-Type', 'text/html')
              res.end(await vite.transformIndexHtml('/modal-restyle-sheet', SHEET_FIXTURE_HTML))
            } catch (error) {
              next(error)
            }
          })
        }
      }
    ]
  })
  await server.listen()
  url = `${server.resolvedUrls!.local[0]}modal-restyle-shield`
  sheetUrl = `${server.resolvedUrls!.local[0]}modal-restyle-sheet`
  browser = await launchCoreChromium()
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

const BLOCKED_WHEN_LOCKED = [
  'bg-btn',
  'overlay-view',
  'onboarding',
  'root-iframe',
  'root-webview',
  'floating-composer',
  'floating-drawer',
  'bph-nonmodal',
  'setup-card'
]

const REACHABLE_WHEN_LOCKED = ['find-bar', 'toast-card', 'win-ctrl', 'radix-menu', 'setup-menu-item', 'dialog-iframe']

test('CSS shield blocks background, floating composer host, and setup card while keeping modals and opt-in chrome live', async () => {
  const page = await browser.newPage({ viewport: { height: 600, width: 800 } })
  await page.goto(url, { waitUntil: 'networkidle' })

  const probe = () =>
    page.evaluate(ids => {
      const out: Record<string, { hit: string; pe: string }> = {}

      for (const id of ids) {
        const el = document.getElementById(id)!
        const r = el.getBoundingClientRect()
        const h = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)
        out[id] = { hit: h ? h.id || h.tagName : 'null', pe: getComputedStyle(el).pointerEvents }
      }

      return out
    }, [...BLOCKED_WHEN_LOCKED, ...REACHABLE_WHEN_LOCKED])

  // Both lock forms: scroll-locked + inline pointer-events, and inline pointer-events alone (no RemoveScroll).
  for (const scrollLocked of [true, false]) {
    await page.evaluate(withScroll => {
      if (withScroll) {
        document.body.setAttribute('data-scroll-locked', '1')
      } else {
        document.body.removeAttribute('data-scroll-locked')
      }

      document.body.style.pointerEvents = 'none'
      ;(window as unknown as { __hits: string[] }).__hits = []
    }, scrollLocked)

    const result = await probe()

    for (const id of BLOCKED_WHEN_LOCKED) {
      expect(result[id].hit, `scrollLocked=${scrollLocked} ${id}`).not.toBe(id)
    }

    for (const id of REACHABLE_WHEN_LOCKED) {
      expect(result[id].hit, `scrollLocked=${scrollLocked} ${id}`).toBe(id)
    }

    // Real pointer clicks against background, floating drawer, and setup card must not fire; menu and setup menu item do.
    for (const [x, y] of [
      [70, 40],
      [250, 280],
      [450, 220],
      [450, 40],
      [450, 280]
    ]) {
      await page.mouse.click(x, y)
    }

    const hits = await page.evaluate(() => (window as unknown as { __hits: string[] }).__hits)
    expect(hits, `scrollLocked=${scrollLocked}`).toEqual(['radix-menu', 'setup-menu-item'])
  }

  // Dialog overlay (z-120) covers FindBar and z-50 menu while keeping toast, window controls, and dialog iframe live.
  await page.evaluate(() => {
    const ov = document.createElement('div')
    ov.id = 'dlg-ov'
    ov.style.cssText = 'position:fixed;inset:0;z-index:var(--z-modal-backdrop);pointer-events:auto'
    document.getElementById('radix-dialog-portal')!.prepend(ov)
  })
  const over = await probe()
  expect(over['find-bar'].hit).toBe('dlg-ov')
  expect(over['radix-menu'].hit).toBe('dlg-ov')
  expect(over['toast-card'].hit).toBe('toast-card')
  expect(over['win-ctrl'].hit).toBe('win-ctrl')
  expect(over['dialog-iframe'].hit).toBe('dialog-iframe')

  // Sheet-exit transition: inline pointer lock clears before data-scroll-locked unmounts;
  // background controls and guests must immediately receive clicks without waiting for exit end.
  await page.evaluate(() => {
    document.getElementById('dlg-ov')?.remove()
    document.body.setAttribute('data-scroll-locked', '1')
    document.body.style.pointerEvents = ''
    ;(window as unknown as { __hits: string[] }).__hits = []
  })
  const exiting = await probe()
  expect(exiting['bg-btn'].hit).toBe('bg-btn')
  expect(exiting['overlay-view'].hit).toBe('overlay-view')
  expect(exiting['root-iframe'].hit).toBe('root-iframe')
  expect(exiting['floating-drawer'].hit).toBe('floating-drawer')
  await page.mouse.click(70, 40)
  expect(await page.evaluate(() => (window as unknown as { __hits: string[] }).__hits)).toEqual(['bg-btn'])

  await page.close()
})

test('a click 100 ms after dismissing a right-side Sheet reaches the workspace button', async () => {
  const page = await browser.newPage({ viewport: { height: 600, width: 1000 } })
  await page.goto(sheetUrl, { waitUntil: 'networkidle' })
  await page.getByText('Details').waitFor({ state: 'visible' })
  await page.waitForFunction(() => document.body.style.pointerEvents === 'none')
  // Wait one tick so DismissableLayer's outside listener is installed.
  await page.waitForTimeout(30)

  // Click outside the right-side sheet (on the scrim) to dismiss it; workspace button must not fire.
  await page.mouse.click(100, 60)
  await page.waitForFunction(() => document.body.style.pointerEvents === '')
  expect(await page.evaluate(() => (window as unknown as { __bgClicks: number }).__bgClicks)).toBe(0)

  // 100 ms later (while RightSheetContent's ~250 ms exit still keeps data-scroll-locked mounted),
  // clicking the workspace button must reach it immediately.
  await page.waitForTimeout(100)
  await page.mouse.click(100, 60)
  expect(await page.evaluate(() => (window as unknown as { __bgClicks: number }).__bgClicks)).toBe(1)

  await page.close()
})
