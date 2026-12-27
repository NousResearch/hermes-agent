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
<html lang="en" data-shell="portal" data-artwork-light="ascend" data-sessions-docked="">
<head>
  <meta charset="utf-8">
  <link rel="stylesheet" href="/src/styles.css">
  <link rel="stylesheet" href="/src/app/redesign/tokens/raw.css">
  <link rel="stylesheet" href="/src/app/redesign/tokens/color.css">
  <link rel="stylesheet" href="/src/app/redesign/portal-artwork.css">
  <style>
    .portal-overview[data-top-drag]::before,
    .portal-global-nav::before,
    [data-contrib-shell]::before,
    [data-overlay-surface][data-page-surface]:not([data-in-tile]) > div > [data-glass-raised]::before,
    [data-tree-group][data-zone-page][data-window-top]:not([data-zone-header])::before {
      content: '';
      -webkit-app-region: drag;
    }
    .portal-sidebar-head,
    .portal-nav-header,
    .portal-session-tab-cluster,
    .portal-simple-panel-toggle-wrap {
      -webkit-app-region: drag;
    }
  </style>
</head>
<body>
  <div id="zone-page" data-tree-group="" data-zone-page="" data-window-top=""></div>
  <div id="chat-landing" data-chat-surface="" data-chat-landing="true"></div>
  <div id="overlay" data-overlay-surface="" data-page-surface="">
    <div><div id="glass-raised" data-glass-raised=""></div></div>
  </div>
  <div id="splash" class="discovery-splash-layer"></div>
  <div id="light-setup" class="light-setup"></div>
  <div id="drag-util" class="[-webkit-app-region:drag]"></div>
  <div id="sidebar-head" class="portal-sidebar-head"></div>
  <div id="nav-header" class="portal-nav-header"></div>
  <div id="tab-cluster" class="portal-session-tab-cluster"></div>
  <div id="panel-toggle" class="portal-simple-panel-toggle-wrap"></div>
  <div id="overview" class="portal-overview" data-top-drag=""></div>
  <div id="global-nav" class="portal-global-nav"></div>
  <div id="contrib-shell" data-contrib-shell=""></div>
</body></html>`

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/style-recalc-computed`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'style-recalc-computed-fixture',
        configureServer(vite) {
          vite.middlewares.use('/style-recalc-computed', async (_req, res, next) => {
            try {
              res.setHeader('Content-Type', 'text/html')
              res.end(await vite.transformIndexHtml('/style-recalc-computed', FIXTURE_HTML))
            } catch (error) {
              next(error)
            }
          })
        }
      }
    ]
  })
  await server.listen()
  url = `${server.resolvedUrls!.local[0]}style-recalc-computed`
  browser = await launchCoreChromium()
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

test('Light Ascend docked veil is scoped off :root and covers all stage-veil surfaces including .light-setup', async () => {
  const page = await browser.newPage({ viewport: { height: 800, width: 1280 } })
  await page.goto(url, { waitUntil: 'networkidle' })

  const readVeils = () =>
    page.evaluate(() => {
      const root = document.documentElement
      const ids = ['zone-page', 'chat-landing', 'overlay', 'splash', 'light-setup']

      return {
        rootDockedVar: getComputedStyle(root).getPropertyValue('--artwork-sidebar-docked').trim(),
        veils: Object.fromEntries(ids.map(id => [id, getComputedStyle(document.getElementById(id)!).getPropertyValue('--portal-surface-stage-veil').trim()]))
      }
    })

  const docked = await readVeils()
  expect(docked.rootDockedVar).toBe('')

  for (const [id, value] of Object.entries(docked.veils)) {
    expect(value, `docked Light Ascend veil on #${id}`).toContain('90%')
  }

  for (const apply of [
    () => document.documentElement.classList.add('dark'),
    () => {
      document.documentElement.classList.remove('dark')
      document.documentElement.setAttribute('data-custom-skin', '')
    },
    () => {
      document.documentElement.removeAttribute('data-custom-skin')
      document.documentElement.setAttribute('data-route-covered', '')
    },
    () => {
      document.documentElement.removeAttribute('data-route-covered')
      document.documentElement.setAttribute('data-artwork-light', 'wing')
    }
  ]) {
    await page.evaluate(apply)
    const state = await readVeils()
    expect(state.veils['light-setup']).not.toContain('90%')
    expect(state.veils['chat-landing']).not.toContain('90%')
  }

  await page.close()
})

test('body keeps lock baseline and body[data-scroll-locked] disables all 10 drag regions', async () => {
  const page = await browser.newPage({ viewport: { height: 800, width: 1280 } })
  await page.goto(url, { waitUntil: 'networkidle' })

  const baseline = await page.evaluate(() => {
    const s = getComputedStyle(document.body)

    return {
      overscroll: s.overscrollBehavior,
      position: s.position,
      scrollbarVar: s.getPropertyValue('--removed-body-scroll-bar-size').trim()
    }
  })
  expect(baseline).toEqual({ overscroll: 'contain', position: 'relative', scrollbarVar: '0px' })

  const readRegions = () =>
    page.evaluate(() => {
      const checks: Array<[string, string | null]> = [
        ['drag-util', null],
        ['sidebar-head', null],
        ['nav-header', null],
        ['tab-cluster', null],
        ['panel-toggle', null],
        ['overview', '::before'],
        ['glass-raised', '::before'],
        ['zone-page', '::before'],
        ['contrib-shell', '::before'],
        ['global-nav', '::before']
      ]

      return Object.fromEntries(
        checks.map(([id, pseudo]) => [
          `${id}${pseudo ?? ''}`,
          getComputedStyle(document.getElementById(id)!, pseudo).getPropertyValue('-webkit-app-region').trim()
        ])
      )
    })

  const before = await readRegions()

  for (const [key, value] of Object.entries(before)) {
    expect(value, `before lock: ${key}`).toBe('drag')
  }

  await page.evaluate(() => document.body.setAttribute('data-scroll-locked', '1'))
  const locked = await readRegions()

  for (const [key, value] of Object.entries(locked)) {
    expect(value, `while locked: ${key}`).toBe('no-drag')
  }

  await page.close()
})
