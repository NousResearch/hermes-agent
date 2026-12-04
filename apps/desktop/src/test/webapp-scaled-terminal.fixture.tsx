import '@/app/redesign/tokens/index.css'
import '@/styles.css'
import '@/app/redesign/portal-shell.css'

import { createRoot } from 'react-dom/client'

import { setTerminalTakeover } from '@/app/right-sidebar/store'
import { syncAgentTerminalSnapshot } from '@/app/right-sidebar/terminal/agent-terminal-stream'
import { PersistentTerminal, TerminalSlot } from '@/app/right-sidebar/terminal/persistent'
import { TerminalRail } from '@/app/right-sidebar/terminal/rail'
import {
  $terminals,
  createTerminal,
  ensureAgentTerminal,
  forgetRemovedTerminalGateways,
  selectTerminal
} from '@/app/right-sidebar/terminal/terminals'
import { I18nProvider } from '@/i18n/context'
import { createBrowserZoom } from '@/lib/browser-zoom'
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
const selectionsAdded: Array<{ label?: string; text: string }> = []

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
  getSelectionsAdded: () => selectionsAdded,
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
// A tab whose gateway left the registry: the rail shows its host badge.
createTerminal('/work', { connectionId: 'retired-gateway' })
forgetRemovedTerminalGateways(new Set())
const agentId = ensureAgentTerminal('proc-scaled-1', 'scaled-agent-proc')

if (agentId) {
  syncAgentTerminalSnapshot('proc-scaled-1', `${AGENT_LINES.join('\n')}\n`)
}

selectTerminal(userId)
setTerminalTakeover(true)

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
      <PersistentTerminal
        onAddSelectionToChat={(text, label) => {
          selectionsAdded.push({ label, text })
        }}
      />
    </div>
  )
}

function FixtureApp() {
  return (
    <I18nProvider>
      <ThemeProvider>
        <ScaledTerminalStage />
      </ThemeProvider>
    </I18nProvider>
  )
}

createRoot(document.getElementById('root')!).render(<FixtureApp />)
