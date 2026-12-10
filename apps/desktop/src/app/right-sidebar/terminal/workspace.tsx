import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { $backgroundStatusBySession } from '@/store/composer-status'

import { seedAgentTerminalCommand, syncAgentTerminalSnapshot } from './agent-terminal-stream'
import { setActiveTerminalId } from './buffer'
import { AgentTerminalInstance, TerminalInstance } from './instance'
import { installTerminalStripFocus } from './reveal-focus'
import { $activeTerminalId, $terminals, ensureAgentTerminal } from './terminals'

interface TerminalWorkspaceProps {
  onAddSelectionToChat: (text: string, label?: string) => void
}

/** The persistent-overlay layer: the stack of live xterm instances (only these
 *  must stay in the fixed overlay, for the WebGL host). Mount/visibility is owned
 *  by PersistentTerminal (latched so shells survive hiding); the tab rail and
 *  new-terminal control live in the pane DOM — see TerminalPaneChrome. */
export function TerminalWorkspace({ onAddSelectionToChat }: TerminalWorkspaceProps) {
  const boot = (window as Window & { __TERMINAL_BOOT__?: Record<string, number> }).__TERMINAL_BOOT__

  if (boot && boot.workspace === undefined) {
    boot.workspace = performance.now()
  }

  const terminals = useStore($terminals)
  const activeId = useStore($activeTerminalId)
  const background = useStore($backgroundStatusBySession)
  // Let the visible shell paint before starting sibling xterms.
  const [restMounted, setRestMounted] = useState(false)
  const initialId = useRef((terminals.find(term => term.id === activeId) ?? terminals[0])?.id)

  useEffect(() => {
    let frame = requestAnimationFrame(() => {
      frame = requestAnimationFrame(() => setRestMounted(true))
    })

    return () => cancelAnimationFrame(frame)
  }, [])

  // Mirror the tab selection into the agent reader (read_terminal reads it).
  useEffect(() => {
    const unsubscribe = $activeTerminalId.subscribe(setActiveTerminalId)

    return () => {
      unsubscribe()
      setActiveTerminalId(null)
    }
  }, [])

  // The pane-strip Terminal tab activates the pane without routing through
  // toggleTerminalPane, so its reveal claims the keyboard itself.
  useEffect(() => {
    installTerminalStripFocus()
  }, [])

  // Surface the agent's background processes as read-only tabs (once each).
  // Live chunks stream via agent.terminal.output; the process-list snapshot also
  // seeds/falls back so the tab never stays blank if the stream races startup.
  useEffect(() => {
    for (const list of Object.values(background)) {
      for (const item of list) {
        ensureAgentTerminal(item.id, item.title)
        seedAgentTerminalCommand(item.id, item.title)
        syncAgentTerminalSnapshot(item.id, item.output ?? '')
      }
    }
  }, [background])

  const first = terminals.find(term => term.id === activeId) ?? terminals[0]

  useEffect(() => {
    if (first && first.id !== initialId.current) {
      setRestMounted(true)
    }
  }, [first])

  // A selection change before the deferred mount must not unmount a live shell.
  const shown = restMounted || !first || first.id !== initialId.current ? terminals : [first]

  return (
    <>
      {shown.map(term =>
        term.kind === 'agent' ? (
          <AgentTerminalInstance active={term.id === activeId} id={term.id} key={term.id} procId={term.procId!} />
        ) : (
          <TerminalInstance
            active={term.id === activeId}
            cwd={term.cwd}
            id={term.id}
            key={term.id}
            onAddSelectionToChat={onAddSelectionToChat}
            restoreCwd={term.restoreCwd}
            reviveBuffer={term.reviveBuffer}
          />
        )
      )}
    </>
  )
}
