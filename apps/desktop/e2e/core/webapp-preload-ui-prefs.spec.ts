import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN } from '../ui-preferences-seed'

import { composer, DESKTOP_ROOT, webappLaunchLink, withWebapp } from './harness'

const SKIN_KEY = 'hermes-desktop-theme-v2'
const FAVORITES_KEY = 'hermes.desktop.favorite-models'
const UI_PREFS_DELAY_MS = 1000

interface ManifestEntry {
  css?: string[]
  dynamicImports?: string[]
  file: string
  imports?: string[]
  isDynamicEntry?: boolean
}

// The code highlighter (the @pierre/highlights WebAssembly lexer) is reached
// only through this dynamic entry; its chunks must stay off the startup path.
const LAZY_HIGHLIGHTER_ENTRY = 'src/components/chat/highlight-engine.ts'
// The lexer chunk is ~270 KB; a stub-only lazy set is well under this.
const LAZY_HIGHLIGHTER_MIN_BYTES = 100_000

/** Files reachable from `roots` through static imports only. */
function staticClosure(manifest: Record<string, ManifestEntry>, roots: string[]): Set<string> {
  const seen = new Set<string>()
  const files = new Set<string>()
  const queue = [...roots]

  while (queue.length > 0) {
    const key = queue.pop()!

    if (seen.has(key) || !manifest[key]) {
      continue
    }

    seen.add(key)
    files.add(manifest[key].file)
    queue.push(...(manifest[key].imports ?? []))
  }

  return files
}

function readMainManifestAssets(): { lazyHighlighterFiles: string[]; mainCss: string; mainJs: string } {
  const manifestPath = path.join(DESKTOP_ROOT, 'dist-webapp', 'renderer-manifest.json')
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8')) as Record<string, ManifestEntry>
  const mainEntry = manifest['src/main.tsx']
  expect(mainEntry, 'renderer-manifest.json contains src/main.tsx').toBeTruthy()
  const mainCss = mainEntry.css?.[0]
  expect(mainCss, 'src/main.tsx emits a static main CSS asset').toBeTruthy()
  expect(manifest[LAZY_HIGHLIGHTER_ENTRY], `${LAZY_HIGHLIGHTER_ENTRY} is a lazy chunk`).toMatchObject({
    isDynamicEntry: true
  })

  // Small shared modules (theme constants, the plain-text fallback) are on the
  // boot path by design; only what the highlighter alone pulls in is lazy.
  const bootFiles = staticClosure(manifest, ['src/main.tsx'])
  const lazyHighlighterFiles = [...staticClosure(manifest, [LAZY_HIGHLIGHTER_ENTRY])].filter(f => !bootFiles.has(f))
  // A static import from the boot path pulls the lexer into bootFiles and
  // leaves only the entry's re-export stub here, so the lazy-only files must
  // still carry the lexer itself, not just exist.
  const lazyHighlighterBytes = lazyHighlighterFiles.reduce(
    (total, file) => total + fs.statSync(path.join(DESKTOP_ROOT, 'dist-webapp', file)).size,
    0
  )
  expect(lazyHighlighterBytes, 'the highlighter lexer stays out of the boot bundle').toBeGreaterThan(
    LAZY_HIGHLIGHTER_MIN_BYTES
  )

  return { lazyHighlighterFiles: lazyHighlighterFiles.map(f => `/${f}`), mainCss: `/${mainCss}`, mainJs: `/${mainEntry.file}` }
}

test('Webapp preloads main bundle during ui-preferences boot, downloads assets once, hydrates before eval, and sends one GET /api/ui-preferences', async () => {
  await withWebapp('preload-ui-prefs', async (sandbox, _provider, browser) => {
    fs.writeFileSync(
      path.join(sandbox.hermesHome, 'ui-preferences.json'),
      JSON.stringify({
        generation: 'e2e-preload-gen',
        revision: 3,
        values: {
          ...DISCOVERY_SPLASHES_SEEN,
          [FAVORITES_KEY]: '["host::sentinel-model"]',
          [SKIN_KEY]: 'everforest'
        },
        version: 1
      })
    )

    const { lazyHighlighterFiles, mainCss, mainJs } = readMainManifestAssets()
    const link = webappLaunchLink(sandbox)
    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })
    const page = await context.newPage()

    await page.addInitScript(
      ({ favoritesKey, skinKey }) => {
        const probe = {
          bridgeInstalledAt: null as null | number,
          hydratedAt: null as null | number,
          observedThemes: [] as string[]
        }

        ;(window as unknown as Record<string, unknown>).__e2ePreloadProbe = probe

        if (window.location.pathname === '/' && !window.sessionStorage.getItem('__e2e_stale_seeded')) {
          window.sessionStorage.setItem('__e2e_stale_seeded', '1')
          window.localStorage.setItem(skinKey, 'nous')
          window.localStorage.setItem(favoritesKey, '["stale::local"]')
        }

        const originalSetItem = Storage.prototype.setItem

        Storage.prototype.setItem = function patchedSetItem(key: string, value: string) {
          if (this === window.localStorage && key === skinKey && value === 'everforest' && probe.hydratedAt === null) {
            probe.hydratedAt = performance.now()
          }

          return originalSetItem.call(this, key, value)
        }

        let desktopBridge: unknown = undefined

        Object.defineProperty(window, 'hermesDesktop', {
          configurable: true,
          get() {
            return desktopBridge
          },
          set(value: unknown) {
            desktopBridge = value

            if (value && probe.bridgeInstalledAt === null) {
              probe.bridgeInstalledAt = performance.now()
            }
          }
        })

        const observer = new MutationObserver(records => {
          for (const record of records) {
            if (record.attributeName === 'data-hermes-theme' && record.target === document.documentElement) {
              const value = document.documentElement.dataset.hermesTheme

              if (value) {
                probe.observedThemes.push(value)
              }
            }
          }
        })

        observer.observe(document, {
          attributeFilter: ['data-hermes-theme'],
          attributes: true,
          subtree: true
        })
      },
      { favoritesKey: FAVORITES_KEY, skinKey: SKIN_KEY }
    )

    const cdp = await context.newCDPSession(page)
    await cdp.send('Network.enable')

    const t0 = performance.now()
    const assetRequests = new Map<string, number[]>()
    const preloadWarnings: string[] = []
    let uiPrefsGetCount = 0
    let firstUiPrefsSettledMs: null | number = null

    page.on('console', msg => {
      if (msg.type() === 'warning' && msg.text().toLowerCase().includes('preload')) {
        preloadWarnings.push(msg.text())
      }
    })

    cdp.on('Network.requestWillBeSent', ev => {
      const url = new URL(ev.request.url)

      if (url.pathname.startsWith('/assets/')) {
        const list = assetRequests.get(url.pathname) ?? []
        list.push(performance.now() - t0)
        assetRequests.set(url.pathname, list)
      }
    })

    await page.route('**/api/ui-preferences', async route => {
      if (route.request().method().toUpperCase() === 'GET') {
        uiPrefsGetCount += 1
        const response = await route.fetch()

        if (uiPrefsGetCount === 1) {
          await new Promise(resolve => setTimeout(resolve, UI_PREFS_DELAY_MS))
          firstUiPrefsSettledMs = performance.now() - t0
        }

        await route.fulfill({ response })

        return
      }

      await route.continue()
    })

    await page.goto(link)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    // Allow any post-mount sync microtasks/timers to fire if a duplicate GET existed.
    await page.waitForTimeout(500)

    const probe = await page.evaluate(
      ({ favoritesKey }) => ({
        currentTheme: document.documentElement.dataset.hermesTheme ?? null,
        favorites: window.localStorage.getItem(favoritesKey),
        probe: (window as unknown as Record<string, unknown>).__e2ePreloadProbe as {
          bridgeInstalledAt: null | number
          hydratedAt: null | number
          observedThemes: string[]
        },
        snapshot: (window as unknown as { hermesDesktop?: { uiPreferences?: { snapshot?: unknown } } }).hermesDesktop
          ?.uiPreferences?.snapshot
      }),
      { favoritesKey: FAVORITES_KEY }
    )

    const mainJsStarts = assetRequests.get(mainJs) ?? []
    const mainCssStarts = assetRequests.get(mainCss) ?? []

    expect(firstUiPrefsSettledMs, 'GET /api/ui-preferences settled').not.toBeNull()
    expect(mainJsStarts, `${mainJs} downloaded exactly once`).toHaveLength(1)
    expect(mainCssStarts, `${mainCss} downloaded exactly once`).toHaveLength(1)
    expect(mainJsStarts[0], 'main-*.js begins downloading before /api/ui-preferences settles').toBeLessThan(
      firstUiPrefsSettledMs!
    )
    expect(mainCssStarts[0], 'main-*.css begins downloading before /api/ui-preferences settles').toBeLessThan(
      firstUiPrefsSettledMs!
    )

    const duplicatedAssets = [...assetRequests.entries()].filter(([, times]) => times.length > 1)
    expect(duplicatedAssets, 'no /assets/* file is downloaded more than once').toEqual([])
    expect(preloadWarnings, 'no unused preload console warnings').toEqual([])

    expect(
      lazyHighlighterFiles.filter(file => assetRequests.has(file)),
      'lazy code-highlighter chunks are not fetched on startup'
    ).toEqual([])

    expect(uiPrefsGetCount, 'only one startup GET /api/ui-preferences fires').toBe(1)
    expect(probe.snapshot).toMatchObject({
      exists: true,
      generation: 'e2e-preload-gen',
      revision: 3
    })

    expect(probe.probe.hydratedAt, 'hydration wrote host theme to localStorage').not.toBeNull()
    expect(probe.probe.bridgeInstalledAt, 'main bundle evaluated and installed browser bridge').not.toBeNull()
    expect(probe.probe.hydratedAt!, 'hydration finishes before main bundle evaluates').toBeLessThan(
      probe.probe.bridgeInstalledAt!
    )
    expect(probe.probe.observedThemes[0], 'first paint uses host preference, never stale local value').toBe(
      'everforest'
    )
    expect(probe.currentTheme).toBe('everforest')
    expect(probe.favorites).toBe('["host::sentinel-model"]')

    await context.close()
  })
})
