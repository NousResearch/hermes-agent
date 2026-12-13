import '@/app/redesign/tokens/index.css'
import '@/styles.css'
import '@/app/redesign/portal-shell.css'

import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { closeFilesPane } from '@/app/contrib/close-files-pane'
import { developerToolSizing, installDeveloperToolPanelWidth } from '@/app/redesign/developer-tool-panel'
import { usePortalZoneHeader } from '@/app/redesign/portal-conversation-header'
import { $terminalCollapsedRail, $terminalTakeover, setTerminalTakeover } from '@/app/right-sidebar/store'
import { syncAgentTerminalSnapshot } from '@/app/right-sidebar/terminal/agent-terminal-stream'
import { TerminalPaneChrome } from '@/app/right-sidebar/terminal/chrome'
import { PersistentTerminal, TerminalSlot } from '@/app/right-sidebar/terminal/persistent'
import { TerminalRail } from '@/app/right-sidebar/terminal/rail'
import {
  $terminals,
  createTerminal,
  ensureAgentTerminal,
  forgetRemovedTerminalGateways,
  selectTerminal
} from '@/app/right-sidebar/terminal/terminals'
import { group, split } from '@/components/pane-shell/tree/model'
import { LayoutTreeRoot } from '@/components/pane-shell/tree/renderer'
import { provideZoneHeader } from '@/components/pane-shell/tree/renderer/zone-header-provider'
import { $layoutTree, bindPaneVisibility, bindToolPaneCollapse, setTreePaneHidden } from '@/components/pane-shell/tree/store'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n/context'
import { createBrowserZoom } from '@/lib/browser-zoom'
import { setInterfaceMode } from '@/store/interface-mode'
import { $fileBrowserOpen, setFileBrowserOpen, WORKSPACE_MIN_WIDTH } from '@/store/layout'
import { $overviewOpen, closeOverviewPane, openOverviewPane } from '@/store/overview-pane'
import { $previewTabs, newBrowserTab } from '@/store/preview'
import { $shellChoice } from '@/store/shell-variant'
import { ThemeProvider } from '@/themes/context'

document.documentElement.dataset.shell = 'portal'
document.documentElement.classList.add('dark')
document.documentElement.style.setProperty('--dt-foreground', '#eef0f8')
document.documentElement.style.setProperty('--dt-background', '#0f1024')
document.documentElement.style.setProperty('--dt-card', '#171933')
document.documentElement.style.setProperty('--dt-border', 'rgba(255, 255, 255, 0.14)')

const zoom = createBrowserZoom('/webapp-scaled-terminal-test')

const USER_LINES = Array.from(
  { length: 12 },
  (_, index) => `ROW_${String(index).padStart(2, '0')}: 0123456789 abcdefghij`
)

const AGENT_LINES = Array.from(
  { length: 12 },
  (_, index) => `AGENT_${String(index).padStart(2, '0')}: 0123456789 abcdefghij`
)

const dataListeners = new Map<string, Set<(data: string) => void>>()
let lastPtySize = { cols: 80, rows: 24 }

const terminalApi = {
  attach: async (id: string) => {
    const payload = `${USER_LINES.join('\r\n')}\r\n`
    queueMicrotask(() => {
      dataListeners.get(id)?.forEach(callback => callback(payload))
    })

    return true
  },
  cwd: async () => '/work',
  dispose: async (id: string) => {
    dataListeners.delete(id)

    return true
  },
  onData: (id: string, callback: (data: string) => void) => {
    const set = dataListeners.get(id) ?? new Set()
    set.add(callback)
    dataListeners.set(id, set)

    return () => {
      set.delete(callback)
    }
  },
  onExit: () => () => {},
  resize: async (_id: string, size: { cols: number; rows: number }) => {
    lastPtySize = size

    return true
  },
  start: async (payload: { cols?: number; rows?: number }) => {
    if (payload.cols && payload.rows) {
      lastPtySize = { cols: payload.cols, rows: payload.rows }
    }

    return { id: 'pty-scaled-test', shell: 'bash' }
  },
  write: async () => true
}

Object.assign(window, {
  hermesDesktop: {
    terminal: terminalApi,
    zoom
  },
  setTestZoom: zoom.setPercent,
  getLastPtySize: () => lastPtySize,
  switchToTerminalKind: (kind: 'user' | 'agent') => {
    const match = $terminals.get().find(entry => entry.kind === kind)

    if (match) {
      selectTerminal(match.id)
    }
  }
})

localStorage.clear()
$terminals.set([])
const userId = createTerminal('/work')
// A tab whose gateway left the registry: the Portal rail names its removed host.
createTerminal('/work', { connectionId: 'retired-gateway' })
forgetRemovedTerminalGateways(new Set())
const agentId = ensureAgentTerminal('proc-scaled-1', 'scaled-agent-proc')

if (agentId) {
  syncAgentTerminalSnapshot('proc-scaled-1', `${AGENT_LINES.join('\n')}\n`)
}

selectTerminal(userId)
setTerminalTakeover(true)

const dock = new URLSearchParams(window.location.search).get('dock')

function registerPanelTools() {
  newBrowserTab()
  const browser = `preview-tile:${$previewTabs.get()[0]!.id}`
  const tools = ['files', 'review', browser]
  registry.registerMany(
    tools.map(id => ({
      area: 'panes',
      id,
      data: {
        placement: id === browser ? 'main' : 'right',
        dragCollapseBelow: 'var(--developer-tool-panel-collapse-width, 0px)',
        onDragCollapse: () => setTreePaneHidden(id, true),
        ...developerToolSizing(id === browser ? '22rem' : '10rem')
      },
      title: id === browser ? 'Browser' : id,
      render: () => <div data-test-tool={id}>{id}</div>
    }))
  )
  openOverviewPane()
  setFileBrowserOpen(true)
  bindPaneVisibility('portal-overview', $overviewOpen, closeOverviewPane, openOverviewPane)
  bindPaneVisibility('files', $fileBrowserOpen, closeFilesPane, () => setFileBrowserOpen(true))

  return tools
}

if (dock !== null) {
  setInterfaceMode('advanced')
  $shellChoice.set(true)
  provideZoneHeader(usePortalZoneHeader)
  installDeveloperToolPanelWidth()
  registry.registerMany([
    {
      area: 'panes',
      id: 'workspace',
      data: { placement: 'main', minWidth: WORKSPACE_MIN_WIDTH, uncloseable: true },
      render: () => null
    },
    {
      area: 'panes',
      id: 'terminal',
      title: 'Terminal',
      data: {
        placement: 'bottom',
        height: '20vh',
        maxHeight: '80vh',
        lifecycleKeepAlive: true,
        ...developerToolSizing('var(--terminal-panel-min-width, 0px)')
      },
      render: () => (
        <div className="flex h-full flex-col">
          <TerminalPaneChrome />
        </div>
      )
    },
    {
      area: 'panes',
      id: 'portal-overview',
      data: { placement: 'right', uncloseable: true, ...developerToolSizing('17.5rem') },
      render: () => null
    }
  ])
  const tight = dock === 'tight'

  if (tight) {
    registry.registerMany([
      {
        area: 'panes',
        id: 'sessions',
        data: {
          placement: 'left',
          width: 'var(--sessions-pane-width)',
          minWidth: 'var(--sessions-pane-min-width)',
          maxWidth: 'var(--sessions-pane-max-width)'
        },
        render: () => null
      },
      {
        area: 'panes',
        id: 'preview-tile:browser',
        data: { placement: 'main', ...developerToolSizing('22rem') },
        render: () => null
      }
    ])
  }

  const panelTools = dock === 'tools' ? registerPanelTools() : tight ? ['preview-tile:browser'] : []
  $layoutTree.set(
    split('row', [
      ...(tight ? [group(['sessions'])] : []),
      dock === 'tab' || dock === 'tools'
        ? group(['workspace', 'terminal'], { active: 'workspace', id: 'chat' })
        : split('column', [group(['workspace']), group(['terminal'], { id: 'dock' })]),
      group(['portal-overview', ...panelTools], { id: 'panel' })
    ])
  )
  bindToolPaneCollapse(
    'terminal',
    $terminalTakeover,
    () => setTerminalTakeover(false),
    () => setTerminalTakeover(true),
    $terminalCollapsedRail
  )
}

function ScaledTerminalStage() {
  return (
    <div className="flex h-full w-full bg-background text-foreground">
      <aside aria-label="Sidebar" className="w-[260px] shrink-0 border-r border-border bg-card" />
      <main className="flex min-h-0 min-w-0 flex-1 flex-col">
        <header className="h-[72px] shrink-0 border-b border-border bg-card">
          <TerminalRail />
        </header>
        <TerminalSlot className="relative flex min-h-0 min-w-0 flex-1 flex-col" />
        <footer className="h-[28px] shrink-0 border-t border-border bg-card" />
      </main>
      <PersistentTerminal onAddSelectionToChat={() => undefined} />
    </div>
  )
}

function FixtureApp() {
  return (
    <I18nProvider>
      <ThemeProvider>
        {dock !== null ? (
          <MemoryRouter>
            <RootTooltipProvider>
              <div className="flex h-full">
                {dock === 'tight' && <aside className="shrink-0" style={{ width: 'var(--global-nav-width)' }} />}
                <LayoutTreeRoot titlebar />
                <PersistentTerminal onAddSelectionToChat={() => undefined} />
              </div>
            </RootTooltipProvider>
          </MemoryRouter>
        ) : (
          <ScaledTerminalStage />
        )}
      </ThemeProvider>
    </I18nProvider>
  )
}

createRoot(document.getElementById('root')!).render(<FixtureApp />)
