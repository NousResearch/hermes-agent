import '@/styles.css'
import '@/app/redesign/tokens/index.css'
import '@/app/redesign/overview-pane.css'
import '@/app/redesign/portal-floating.css'
import '@/app/redesign/portal-shell.css'
import '@/app/chat/sidebar/portal/portal-sidebar.css'

import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { PortalSidebarHead, usePortalSidebarSearch } from '@/app/chat/sidebar/portal/portal-sidebar-head'
import { $widthClass } from '@/app/redesign/breakpoints'
import { isSidePanelZone } from '@/app/redesign/developer-tool-panel'
import { usePortalZoneHeader } from '@/app/redesign/portal-conversation-header'
import { installTitlebarBandProperty } from '@/app/shell/use-touch-titlebar'
import { WindowControls } from '@/app/shell/window-controls'
import { group, split } from '@/components/pane-shell/tree/model'
import { LayoutTreeRoot } from '@/components/pane-shell/tree/renderer'
import { provideZoneHeader } from '@/components/pane-shell/tree/renderer/zone-header-provider'
import { $hiddenTreePanes, $layoutTree, $narrowViewport, setTreePaneHidden } from '@/components/pane-shell/tree/store'
import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog'
import { Sheet, SheetContent } from '@/components/ui/sheet'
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
  mode?: InterfaceMode
  panelOpen?: boolean
  wcoWidth?: number
  macStart?: number
  nativeTop?: number
  shell?: 'classic' | 'portal'
  showWcoGuide?: boolean
  theme?: 'dark' | 'light'
  customWindowControls?: boolean
  fullscreen?: boolean
  maximized?: boolean
  modal?: 'dialog' | 'sheet' | null
  rootFontSize?: number
  stackedChats?: boolean
  layout?: 'default' | 'minimized-right-rail' | 'minimized-right-column' | 'minimized-right-stack' | 'right-chats'
  /** Show Files above the minimized zone of 'minimized-right-column'. */
  filesAbove?: boolean
}

const STACK_PANE_IDS = Array.from({ length: 8 }, (_, i) => `stack-${i}`)
const SECOND_CHAT_PANE_ID = 'session-tile:second'
const $fixtureModal = atom<'dialog' | 'sheet' | null>(null)
const controlClicks: string[] = []
const modalDismissals: string[] = []

window.hermesDesktop = {
  windowControls: {
    custom: true,
    isMaximized: () => false,
    minimize: () => controlClicks.push('minimize'),
    toggleMaximize: () => controlClicks.push('toggleMaximize'),
    close: () => controlClicks.push('close')
  }
} as unknown as Window['hermesDesktop']

Object.assign(window, { __controlClicks: controlClicks, __modalDismissals: modalDismissals })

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

function ChatsHeader() {
  const search = usePortalSidebarSearch(() => {})

  return (
    <div className="portal-sidebar">
      <div className="portal-sidebar-content">
        <PortalSidebarHead search={search} />
      </div>
    </div>
  )
}

function registerFixturePanes() {
  registry.register({
    area: 'panes',
    data: { collapsible: true, placement: 'left', width: '21rem' },
    id: 'sessions',
    render: () => <ChatsHeader />,
    title: 'Chats'
  })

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
    id: SECOND_CHAT_PANE_ID,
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

  registry.register({
    area: 'panes',
    data: { collapsible: true, placement: 'right', width: '20rem' },
    id: 'plugin-pane',
    render: () => <div className="p-4 text-(--ui-text-secondary)">Plugin panel</div>,
    title: 'Plugin pane'
  })

  STACK_PANE_IDS.forEach((id, i) =>
    registry.register({
      area: 'panes',
      data: { collapsible: true, placement: 'right', width: '20rem' },
      id,
      render: () => <div className="p-4">Tool {i + 1}</div>,
      title: `Project tool ${i + 1}`
    })
  )
}

const MINIMIZED_RIGHT_STACK_TREE = split(
  'row',
  [
    group(['workspace'], { active: 'workspace', id: 'main-zone' }),
    split(
      'column',
      [
        group(STACK_PANE_IDS, { active: STACK_PANE_IDS[0], id: 'stack-zone', minimized: true, tabStrip: 'always' }),
        group(['plugin-pane'], { active: 'plugin-pane', id: 'rail-zone', minimized: true, tabStrip: 'always' })
      ],
      [1, 1],
      'right-col'
    )
  ],
  [1, 0.35],
  'root-row'
)

const RIGHT_CHATS_TREE = split(
  'row',
  [
    group(['workspace'], { active: 'workspace', id: 'main-zone' }),
    group(['sessions'], { active: 'sessions', id: 'side-zone' })
  ],
  [1, 0.35],
  'root-row'
)

const FIXTURE_TREE = split(
  'row',
  [
    group(['workspace', SECOND_CHAT_PANE_ID], { active: 'workspace', id: 'main-zone' }),
    group([OVERVIEW_PANE_ID, 'files'], { active: OVERVIEW_PANE_ID, id: 'side-zone' })
  ],
  [1, 0.35],
  'root-row'
)

const MINIMIZED_RIGHT_RAIL_TREE = split(
  'row',
  [
    group(['workspace'], { active: 'workspace', id: 'main-zone' }),
    group([OVERVIEW_PANE_ID], { active: OVERVIEW_PANE_ID, id: 'side-zone', tabStrip: 'always' }),
    group(['plugin-pane'], { active: 'plugin-pane', id: 'rail-zone', minimized: true, tabStrip: 'always' })
  ],
  [1, 0.35, 0.2],
  'root-row'
)

const MINIMIZED_RIGHT_COLUMN_TREE = split(
  'row',
  [
    group(['workspace'], { active: 'workspace', id: 'main-zone' }),
    split(
      'column',
      [
        group(['files'], { active: 'files', id: 'col-hidden' }),
        group(['plugin-pane'], { active: 'plugin-pane', id: 'rail-zone', minimized: true, tabStrip: 'always' })
      ],
      [1, 1],
      'right-col'
    )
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

function FixtureWindowControls() {
  const connection = useStore($connection)

  if (!connection?.customWindowControls) {
    return null
  }

  return (
    <WindowControls
      isFullscreen={Boolean(connection.isFullscreen)}
      isMaximized={Boolean(connection.isMaximized)}
    />
  )
}

function FixtureModal() {
  const modal = useStore($fixtureModal)

  if (modal === 'sheet') {
    return (
      <Sheet
        modal
        onOpenChange={open => {
          if (!open) {
            modalDismissals.push('sheet')
          }
        }}
        open
      >
        <SheetContent side="right">
          <div>Modal sheet body</div>
        </SheetContent>
      </Sheet>
    )
  }

  if (modal === 'dialog') {
    return (
      <Dialog
        onOpenChange={open => {
          if (!open) {
            modalDismissals.push('dialog')
          }
        }}
        open
      >
        <DialogContent aria-describedby={undefined}>
          <DialogTitle>Modal dialog</DialogTitle>
          <div>Modal dialog body</div>
        </DialogContent>
      </Dialog>
    )
  }

  return null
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
              <FixtureWindowControls />
              <FixtureModal />
            </div>
          </MemoryRouter>
        </RootTooltipProvider>
      </ThemeProvider>
    </I18nProvider>
  )
}

function setFixtureState(options: FixtureOptions) {
  const {
    customWindowControls,
    fullscreen = false,
    filesAbove = false,
    layout = 'default',
    macStart = 0,
    maximized = false,
    modal = null,
    mode = 'advanced',
    nativeTop = 34,
    panelOpen = false,
    rootFontSize,
    shell = 'portal',
    showWcoGuide = false,
    stackedChats = false,
    theme = 'dark',
    wcoWidth = 0
  } = options

  showWcoGuideState = showWcoGuide
  controlClicks.length = 0
  modalDismissals.length = 0
  $fixtureModal.set(modal)
  document.documentElement.style.fontSize = rootFontSize ? `${rootFontSize}px` : ''
  applyThemeSeeds(theme)
  $shellChoice.set(shell === 'portal')
  setInterfaceMode(mode)
  $layoutTree.set(
    layout === 'minimized-right-rail'
      ? MINIMIZED_RIGHT_RAIL_TREE
      : layout === 'minimized-right-column'
        ? MINIMIZED_RIGHT_COLUMN_TREE
        : layout === 'minimized-right-stack'
          ? MINIMIZED_RIGHT_STACK_TREE
          : layout === 'right-chats'
            ? RIGHT_CHATS_TREE
            : FIXTURE_TREE
  )

  $connection.set({
    customWindowControls: customWindowControls ?? wcoWidth > 0,
    isFullscreen: fullscreen,
    isMaximized: maximized,
    nativeChrome: fullscreen
      ? { end: 0, start: 0, top: 0 }
      : { end: wcoWidth, start: macStart, top: wcoWidth > 0 || macStart > 0 ? nativeTop : 0 },
    nativeOverlayWidth: fullscreen ? 0 : wcoWidth,
    windowButtonPosition: macStart > 0 ? { x: 11, y: 23 } : null
  } as HermesConnection)

  // Toggle side-panel visibility cleanly through the layout store. Simple mode shows the
  // headerless Overview-only panel so the floating "+" path is exercised.
  if (layout === 'minimized-right-rail') {
    setTreePaneHidden(OVERVIEW_PANE_ID, false)
    setTreePaneHidden('files', true)
    setTreePaneHidden('plugin-pane', false)
  } else if (layout === 'minimized-right-column' || layout === 'minimized-right-stack') {
    setTreePaneHidden(OVERVIEW_PANE_ID, true)
    setTreePaneHidden('files', !filesAbove)
    setTreePaneHidden('plugin-pane', false)
  } else {
    for (const paneId of [OVERVIEW_PANE_ID, 'files']) {
      setTreePaneHidden(paneId, !panelOpen || (mode === 'simple' && paneId === 'files'))
    }
  }

  // Simple mode's lone floating toggle is the one-chat column; stacked Simple chats get a 48px
  // tab bar instead (#165125), measured separately through `stackedChats`.
  setTreePaneHidden(SECOND_CHAT_PANE_ID, mode === 'simple' && !stackedChats)

  // Trigger a fresh tree snapshot if needed so TreeSplit recomputes visibleOrder immediately.
  if (isSidePanelZone([OVERVIEW_PANE_ID, 'files'])) {
    $hiddenTreePanes.set(new Set($hiddenTreePanes.get()))
  }
}

Object.assign(window, { setHadesk401State: setFixtureState })
setFixtureState({ mode: 'advanced', panelOpen: false, shell: 'portal', theme: 'dark', wcoWidth: 138 })

createRoot(document.getElementById('root')!).render(<FixtureShell />)
