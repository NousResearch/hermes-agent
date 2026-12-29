// @vitest-environment jsdom
import type { Mock } from 'vitest'
import { afterEach, expect, it, vi } from 'vitest'

vi.mock('../store/desktop-metrics', () => ({
  DESKTOP_BUTTON_ACTIONS: { sidebarEnableSettings: 'enable', sidebarDisable: 'disable' },
  recordAction: vi.fn(),
  recordFeatureToggle: vi.fn()
}))
vi.mock('../app/redesign/artwork', () => ({ installArtworkAttributes: vi.fn() }))
vi.mock('../app/redesign/browser-chrome', () => ({ installPortalBrowserChrome: vi.fn() }))
vi.mock('../app/redesign/layout-scale', () => ({ installLayoutScale: vi.fn() }))
vi.mock('../app/redesign/page-scrollbar-gutter', () => ({ installPageScrollbarGutter: vi.fn() }))
vi.mock('../app/shell/shell-sheet', () => ({ installShellSheetAttribute: vi.fn() }))
vi.mock('../store/portal-accent', () => ({ installPortalAccentAttribute: vi.fn() }))
vi.mock('../store/portal-density', () => ({ installPortalDensityAttribute: vi.fn() }))
vi.mock('../store/portal-reading-width', () => ({ installPortalReadingWidthAttribute: vi.fn() }))
vi.mock('../store/portal-sidebar-style', () => ({ installPortalSidebarStyleAttribute: vi.fn() }))

const shellKey = 'hermes.desktop.agentShell.v1'
const cleanups: (() => void)[] = []

type Installers = Record<
  'accent' | 'density' | 'readingWidth' | 'sidebarStyle' | 'artwork' | 'scale' | 'sheet' | 'chrome' | 'gutter',
  Mock
>

async function importInstallers(): Promise<Installers> {
  const [accent, density, readingWidth, sidebarStyle, artwork, scale, sheet, chrome, gutter] = await Promise.all([
    import('../store/portal-accent'),
    import('../store/portal-density'),
    import('../store/portal-reading-width'),
    import('../store/portal-sidebar-style'),
    import('../app/redesign/artwork'),
    import('../app/redesign/layout-scale'),
    import('../app/shell/shell-sheet'),
    import('../app/redesign/browser-chrome'),
    import('../app/redesign/page-scrollbar-gutter')
  ])

  return {
    accent: accent.installPortalAccentAttribute as Mock,
    density: density.installPortalDensityAttribute as Mock,
    readingWidth: readingWidth.installPortalReadingWidthAttribute as Mock,
    sidebarStyle: sidebarStyle.installPortalSidebarStyleAttribute as Mock,
    artwork: artwork.installArtworkAttributes as Mock,
    scale: scale.installLayoutScale as Mock,
    sheet: sheet.installShellSheetAttribute as Mock,
    chrome: chrome.installPortalBrowserChrome as Mock,
    gutter: gutter.installPageScrollbarGutter as Mock
  }
}

// Cold launches must re-evaluate persisted state, exactly as a real restart would.
async function launch(search = '', configure?: (installers: Installers) => void) {
  vi.resetModules()
  window.history.replaceState(null, '', `/${search}`)
  const shell = await import('../store/shell-variant')
  const installers = await importInstallers()

  configure?.(installers)

  const { installPortalBootAttributes } = await import('./portal-boot')
  const uninstall = installPortalBootAttributes()
  cleanups.push(uninstall)

  return { shell, installers }
}

const expectInstalled = (installers: Installers) => {
  for (const installer of Object.values(installers)) {
    expect(installer).toHaveBeenCalledTimes(1)
  }
}

const expectSkipped = (installers: Installers) => {
  for (const installer of Object.values(installers)) {
    expect(installer).not.toHaveBeenCalled()
  }
}

afterEach(() => {
  for (const cleanup of cleanups.splice(0)) {
    cleanup()
  }

  vi.resetAllMocks()
  localStorage.removeItem(shellKey)
  window.history.replaceState(null, '', '/')
  vi.resetModules()
})

it('skips every redesign installer for a stored classic rollback, even one that would crash boot', async () => {
  localStorage.setItem(shellKey, 'false')

  // This is the regression: a stored `"false"` without `?shell=classic` must gate boot exactly
  // like the query does. Otherwise the installer throws before React mounts on every relaunch.
  const { installers } = await launch('', mocks => {
    mocks.artwork.mockImplementation(() => {
      throw new Error('redesign boot installer ran under a stored classic choice')
    })
  })

  expectSkipped(installers)
})

it('installs immediately for a stored redesign choice', async () => {
  localStorage.setItem(shellKey, 'true')

  const { installers } = await launch()

  expectInstalled(installers)
})

it('installs immediately when no choice is stored (redesign is the default)', async () => {
  const { installers } = await launch()

  expectInstalled(installers)
})

it('skips the installers for ?shell=classic even when the stored choice is redesign', async () => {
  localStorage.setItem(shellKey, 'true')

  const { installers } = await launch('?shell=classic')

  expectSkipped(installers)
})

it('installs immediately for ?shell=redesign even when the stored choice is classic', async () => {
  localStorage.setItem(shellKey, 'false')

  const { installers } = await launch('?shell=redesign')

  expectInstalled(installers)
})

it('installs once, at runtime, when a stored-classic session switches to the redesign', async () => {
  localStorage.setItem(shellKey, 'false')

  const { shell, installers } = await launch()
  expectSkipped(installers)

  shell.setPortalPreferred(true)
  expectInstalled(installers)

  // Later toggles must not reinstall: the boot installers run at most once per launch.
  shell.setPortalPreferred(false)
  shell.setPortalPreferred(true)
  expectInstalled(installers)
})

it('skips every redesign installer in a popped-out classic Browser window even when redesign is preferred', async () => {
  localStorage.setItem(shellKey, 'true')

  const { installers } = await launch('?win=browser')

  expectSkipped(installers)
})
