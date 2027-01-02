import { useStore } from '@nanostores/react'
import { type ReactNode, useEffect, useMemo, useRef } from 'react'
import { createPortal } from 'react-dom'
import { useNavigate } from 'react-router'

import { sessionTitle } from '@/lib/chat-runtime'
import { formatCombo } from '@/lib/keybinds/combo'
import { cn } from '@/lib/utils'
import { $bindings, bindingsFor } from '@/store/keybinds'
import { $switcherIndex, $switcherOpen, $switcherSessions, closeSwitcher } from '@/store/session-switcher'
import type { SessionInfo } from '@/types/hermes'

import { SessionStatusDot } from './chat/session-status-dot'
import { sessionRowKey } from './chat/sidebar/simplified-session-identity'
import { RevealRowContext, WINDOW_ROWS_AT, WindowedRows } from './chat/sidebar/windowed-rows'
import { HUD_ITEM, HUD_POSITION, HUD_SURFACE, HUD_TEXT } from './floating-hud'
import { openSession } from './open-session'

interface SwitcherRowsProps {
  children: (session: SessionInfo, index: number) => ReactNode
  index: number
  sessions: SessionInfo[]
}

function SwitcherRows({ children, index, sessions }: SwitcherRowsProps) {
  const keys = useMemo(
    () => (sessions.length > WINDOW_ROWS_AT ? sessions.map(session => sessionRowKey(session)) : null),
    [sessions]
  )
  // Wrapping or opening far down the snapshot can select a row with no DOM node to scroll into view.
  const reveal = useMemo(() => (keys ? { key: keys[index] } : null), [index, keys])

  if (!keys) {
    return sessions.map(children)
  }

  return (
    <RevealRowContext.Provider value={reveal}>
      <WindowedRows keys={keys} renderRow={i => children(sessions[i], i)} />
    </RevealRowContext.Provider>
  )
}

// Compact session-switcher HUD — keyboard-driven from `use-keybinds`, rows
// clickable via mousedown (Ctrl+click on macOS). No Dialog: Tab stays global.
export function SessionSwitcher() {
  const open = useStore($switcherOpen)
  const sessions = useStore($switcherSessions)
  const index = useStore($switcherIndex)
  const bindings = useStore($bindings)
  const navigate = useNavigate()

  const activeRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    activeRef.current?.scrollIntoView({ block: 'nearest' })
  }, [index, open])

  if (!open || sessions.length === 0) {
    return null
  }

  const pick = (sessionId: string) => {
    closeSwitcher()
    openSession(sessionId, navigate)
  }

  return createPortal(
    <>
      {/* Transparent click-catcher: click-away closes, but no dim/blur. */}
      <div
        className="fixed inset-0 z-(--z-switcher-backdrop)"
        data-modal-inert=""
        onMouseDown={e => {
          e.preventDefault()
          closeSwitcher()
        }}
      />
      <div
        className={cn(
          HUD_POSITION,
          HUD_SURFACE,
          'dt-portal-scrollbar z-(--z-switcher) max-h-[min(22rem,64vh)] w-[min(19rem,calc(100vw-2rem))] select-none overflow-y-auto p-1'
        )}
        data-modal-inert=""
      >
        <SwitcherRows index={index} sessions={sessions}>
          {(session, i) => {
            const selected = i === index
            const slotCombo = i < 9 ? bindingsFor(`session.slot.${i + 1}`, bindings)[0] : undefined

            return (
              <div
                className={cn(
                  'row-hover flex items-center rounded leading-tight',
                  HUD_ITEM,
                  HUD_TEXT,
                  selected ? 'bg-accent text-accent-foreground' : 'text-(--ui-text-secondary)'
                )}
                key={session.id}
                onMouseDown={e => {
                  e.preventDefault()
                  pick(session.id)
                }}
                ref={selected ? activeRef : undefined}
              >
                <SessionStatusDot className="shrink-0" session={session} storedSessionId={session.id} />
                <span className="min-w-0 flex-1 truncate">{sessionTitle(session)}</span>
                {slotCombo && (
                  <span
                    className={cn(
                      'shrink-0 font-mono text-[0.625rem] tabular-nums',
                      selected ? 'text-accent-foreground/70' : 'text-(--ui-text-quaternary)'
                    )}
                  >
                    {formatCombo(slotCombo)}
                  </span>
                )}
              </div>
            )
          }}
        </SwitcherRows>
      </div>
    </>,
    document.body
  )
}
