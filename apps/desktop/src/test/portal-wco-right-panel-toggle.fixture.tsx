import '@/styles.css'
import '@/app/redesign/tokens/index.css'
import '@/app/redesign/overview-pane.css'
import '@/app/redesign/portal-shell.css'

import { useStore } from '@nanostores/react'
import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { $widthClass } from '@/app/redesign/breakpoints'
import { isSidePanelZone } from '@/app/redesign/developer-tool-panel'
import { usePortalZoneHeader } from '@/app/redesign/portal-conversation-header'
import { installTitlebarBandProperty } from '@/app/shell/use-touch-titlebar'
import { group, split } from '@/components/pane-shell/tree/model'
import { LayoutTreeRoot } from '@/components/pane-shell/tree/renderer'
import { provideZoneHeader } from '@/components/pane-shell/tree/renderer/zone-header-provider'
import { $hiddenTreePanes, $layoutTree, $narrowViewport, setTreePaneHidden } from '@/components/pane-shell/tree/store'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { registry } from '@/contrib/registry'
import type { HermesConnection } from '@/global'
import { I18nProvider } from '@/i18n/context'
import { type InterfaceMode, setInterfaceMode } from '@/store/interface-mode'
import { OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $connection } from '@/store/session'
import { $shellChoice, installShellAttribute } from '@/store/shell-variant'
import { ThemeProvider } from '@/themes/context'
import { portalTheme } from '@/themes/portal'

export interface FixtureOptions {
  band?: boolean
  mode?: InterfaceMode
  panelOpen?: boolean
  wcoWidth?: number
  macStart?: number
  nativeTop?: number
  shell?: 'classic' | 'portal'
  showWcoGuide?: boolean
  theme?: 'dark' | 'light'
}

function applyThemeSeeds(theme: 'dark' | 'light') {
  const root = document.documentElement
  const dark = theme === 'dark'
  const palette = (dark ? portalTheme.darkColors : portalTheme.colors) ?? portalTheme.colors
  const sidebarBg = palette.sidebarBackground ?? palette.background

  root.classList.toggle('dark', dark)
  root.style.setProperty('--portal-skin-window', dark ? '#0a0a1a' : '#ededed')
  root.style.setProperty('--ui-bg-chrome', sidebarBg)
  root.style.setProperty('--ui-bg-elevated', palette.card)
  root.style.setProperty('--ui-editor-surface-background', palette.background)
  root.style.setProperty('--ui-sidebar-surface-background', sidebarBg)
  root.style.setProperty('--ui-text-primary', palette.foreground)
  root.style.setProperty('--ui-text-secondary', palette.mutedForeground)
  root.style.setProperty('--ui-text-tertiary', palette.mutedForeground)
  root.style.setProperty('--ui-stroke-tertiary', palette.border)
  root.style.setProperty('--ui-stroke-quaternary', palette.border)
  root.style.setProperty('--ui-base', dark ? '#ffffff' : '#000000')
  root.style.setProperty('--theme-primary', palette.primary)
}

function registerFixturePanes() {
  registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => (
      <div className="flex h-full flex-col gap-3 p-6 text-(--ui-text-secondary)">
        <div className="font-semibold text-(--ui-text-primary)">Chat workspace</div>
        <div className="max-w-xl rounded-(--portal-radius-surface) border border-(--ui-stroke-tertiary) p-4">
          Active conversation body used to measure top-right toggle geometry.
        </div>
      </div>
    ),
    title: 'Primary chat'
  })

  registry.register({
    area: 'panes',
    data: { placement: 'main' },
    id: 'session-tile:second',
    render: () => <div className="p-6">Second chat</div>,
    title: 'Windows layout check'
  })

  registry.register({
    area: 'panes',
    data: { collapsible: true, minWidth: '18rem', placement: 'right', uncloseable: true, width: '23.75rem' },
    id: OVERVIEW_PANE_ID,
    render: () => <div className="p-4 text-(--ui-text-secondary)">Overview panel</div>,
    title: 'Overview'
  })

  registry.register({
    area: 'panes',
    data: { collapsible: true, minWidth: '18rem', placement: 'right', width: '23.75rem' },
    id: 'files',
    render: () => <div className="p-4 text-(--ui-text-secondary)">Files panel</div>,
    title: 'Files'
  })
}

const FIXTURE_TREE = split(
  'row',
  [
    group(['workspace', 'session-tile:second'], { active: 'workspace', id: 'main-zone' }),
    group([OVERVIEW_PANE_ID, 'files'], { active: OVERVIEW_PANE_ID, id: 'side-zone' })
  ],
  [1, 0.35],
  'root-row'
)

provideZoneHeader(usePortalZoneHeader)
installShellAttribute()
installTitlebarBandProperty()
registerFixturePanes()
$layoutTree.set(FIXTURE_TREE)

let showWcoGuideState = false

function WcoOverlayGuide() {
  const connection = useStore($connection)
  const width = connection?.nativeChrome?.end ?? connection?.nativeOverlayWidth ?? 0

  if (!showWcoGuideState || width <= 0) {
    return null
  }

  return (
    <div
      aria-hidden="true"
      data-slot="test-wco-overlay"
      style={{
        alignItems: 'center',
        background: 'rgba(239, 68, 68, 0.22)',
        borderBottom: '1px solid rgba(239, 68, 68, 0.65)',
        borderLeft: '1px solid rgba(239, 68, 68, 0.65)',
        color: '#fca5a5',
        display: 'flex',
        fontFamily: 'monospace',
        fontSize: '11px',
        height: '32px',
        justifyContent: 'space-around',
        pointerEvents: 'none',
        position: 'fixed',
        right: 0,
        top: 0,
        width: `${width}px`,
        zIndex: 999
      }}
    >
      <span>─</span>
      <span>□</span>
      <span>✕</span>
    </div>
  )
}

function FixtureShell() {
  const widthClass = useStore($widthClass)

  // Keep `$narrowViewport` in sync with `$widthClass` just like the real Portal shell.
  const narrow = widthClass !== 'wide'

  if ($narrowViewport.get() !== narrow) {
    $narrowViewport.set(narrow)
  }

  return (
    <I18nProvider>
      <ThemeProvider>
        <RootTooltipProvider>
          <MemoryRouter initialEntries={['/']}>
            <div
              className="flex h-full min-h-0 w-screen flex-col"
              data-contrib-shell=""
              style={{
                background: 'var(--portal-skin-window, var(--ui-bg-chrome))',
                color: 'var(--ui-text-primary)'
              }}
            >
              <div className="flex min-h-0 flex-1">
                <nav
                  aria-label="Hermes"
                  className="portal-rail shrink-0"
                  data-collapsed="false"
                  data-slot="global-nav"
                  style={{ width: '200px' }}
                >
                  <div className="portal-nav-header">
                    <span className="portal-nav-brand">Hermes</span>
                  </div>
                </nav>
                <div className="flex min-h-0 min-w-0 flex-1" data-slot="layout-cover">
                  <LayoutTreeRoot titlebar />
                </div>
              </div>
              <WcoOverlayGuide />
            </div>
          </MemoryRouter>
        </RootTooltipProvider>
      </ThemeProvider>
    </I18nProvider>
  )
}

function setFixtureState(options: FixtureOptions) {
  const {
    macStart = 0,
    mode = 'advanced',
    nativeTop = 34,
    panelOpen = false,
    shell = 'portal',
    showWcoGuide = false,
    theme = 'dark',
    wcoWidth = 0
  } = options
  // The caption band normally follows the WCO width; `band: false` models the pre-band fallback
  // where the shell still reports the native footprint for horizontal clearance only.
  const band = options.band ?? wcoWidth > 0

  showWcoGuideState = showWcoGuide
  applyThemeSeeds(theme)
  $shellChoice.set(shell === 'portal')
  setInterfaceMode(mode)
  $layoutTree.set(FIXTURE_TREE)

  $connection.set({
    isFullscreen: false,
    nativeChrome: { end: wcoWidth, start: macStart, top: wcoWidth > 0 || macStart > 0 ? nativeTop : 0 },
    nativeOverlayWidth: band ? wcoWidth : 0,
    windowButtonPosition: macStart > 0 ? { x: 11, y: 23 } : null
  } as HermesConnection)

  // Toggle side-panel visibility cleanly through the layout store. Simple mode mirrors the real
  // overview-only side panel (its strip is hidden, so the "+" floats) by hiding the second pane.
  for (const paneId of [OVERVIEW_PANE_ID, 'files']) {
    setTreePaneHidden(paneId, !panelOpen || (mode === 'simple' && paneId === 'files'))
  }

  // Trigger a fresh tree snapshot if needed so TreeSplit recomputes visibleOrder immediately.
  if (isSidePanelZone([OVERVIEW_PANE_ID, 'files'])) {
    $hiddenTreePanes.set(new Set($hiddenTreePanes.get()))
  }
}

Object.assign(window, { setHadesk401State: setFixtureState })
setFixtureState({ mode: 'advanced', panelOpen: false, shell: 'portal', theme: 'dark', wcoWidth: 138 })

createRoot(document.getElementById('root')!).render(<FixtureShell />)
