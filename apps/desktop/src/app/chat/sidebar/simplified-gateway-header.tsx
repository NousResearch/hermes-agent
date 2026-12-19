import { useStore } from '@nanostores/react'
import { type KeyboardEvent, useId, useRef, useState } from 'react'

import type { AgentSettingsOwner } from '@/app/agent-settings/data'
import { Button } from '@/components/ui/button'
import { Popover, PopoverAnchor, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { RowButton } from '@/components/ui/row-button'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { ChevronDown, MoreHorizontal, Plus } from '@/lib/icons'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import type { MachineState } from '@/store/machine-status'
import { isCloudMachineRow } from '@/store/machine-versions'

import { ActiveMachineStatusPanel, MachineStatusPanel } from '../../redesign/portal-gateway-menu-panel'

import { type NewAgentOffer, useMachineStatusText } from './portal/new-agent-offers'
import { useCaretFlip, useCountFade } from './portal/portal-sidebar-motion'

/** Figma's three machine tones: green online, orange in transition, grey offline. */
const TONE: Record<MachineState, 'online' | 'pending' | 'offline'> = {
  open: 'online',
  connecting: 'pending',
  idle: 'pending',
  closed: 'offline',
  error: 'offline'
}

interface SimplifiedGatewayHeaderProps {
  /** The machine, and where New agent stands for it. */
  machine: NewAgentOffer
  open: boolean
  /** The focused chat belongs to this machine. A stable theme marker: `aria-current` tracks the
   *  window's own connection, which never moves when the focused chat is on another machine. */
  containsFocusedChat?: boolean
  /** Non-hidden agents listed on the machine: the collapsed row's count, never its chats. */
  agentCount?: number
  /** Absent while a search holds the machine open: the row then stands as a disabled disclosure. */
  onToggle?: () => void
  onNewAgent: (owner: AgentSettingsOwner) => void
  /** Machine ordering, preserved from the old right-click menu (HADESK-226). */
  moveDownDisabled?: boolean
  moveUpDisabled?: boolean
  onMove?: (delta: -1 | 1) => void
}

/** Which way the row's dropdown may open: to the right when that space holds the 300px panel,
 *  otherwise above the row with constrained scrolling, so it never covers the agent list under the
 *  machine. */
function preferredMenuSide(rightEdge: number, viewport: number): 'right' | 'top' {
  return viewport - rightEdge < 320 ? 'top' : 'right'
}

/** A machine row (Figma 3048:10832): the connection dot and name, the agent count while folded, then
 *  the reserved status slot, New agent, and the disclosure at the far right. The status slot opens the
 *  machine's one dropdown; the row and the caret only fold its agents. */
export function SimplifiedGatewayHeader({
  machine,
  open,
  containsFocusedChat = false,
  agentCount = 0,
  onToggle,
  onNewAgent,
  moveDownDisabled = false,
  moveUpDisabled = false,
  onMove
}: SimplifiedGatewayHeaderProps) {
  const { connectionId, label, selected, state } = machine
  const { t } = useI18n()
  const copy = t.shell.gatewayMenu
  const statusId = useId()
  const registry = useStore($connectionsRegistry)
  const registered = registry?.connections.find(connection => connection.id === connectionId)
  const [menuOpen, setMenuOpen] = useState(false)
  const [menuSide, setMenuSide] = useState<'right' | 'top'>('right')
  const rowRef = useRef<HTMLDivElement>(null)
  const count = useCountFade(open, agentCount > 0)
  const caretRef = useCaretFlip(open)

  const address =
    registered?.url && URL.canParse(registered.url)
      ? new URL(registered.url).host
      : registered?.host || (selected && isBrowserHostedDesktop() ? window.location.host : '')

  const toggleLabel = open ? copy.collapseAgentsFor(label) : copy.expandAgentsFor(label)
  const menuLabel = copy.deviceActions(label)
  const status = useMachineStatusText()[state]

  // Open the one dropdown and re-decide its side first: right-click and Shift+F10 take the same
  // constrained-viewport path as the ellipsis (never left over the agent list).
  const handleOpenChange = (next: boolean) => {
    setMenuSide(preferredMenuSide(rowRef.current?.getBoundingClientRect().right ?? 0, window.innerWidth))
    setMenuOpen(next)
  }

  const onHeadingKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    // Shift+F10 is the keyboard's context-menu key: same one dropdown, never a second tray.
    if (event.key === 'F10' && event.shiftKey) {
      event.preventDefault()
      handleOpenChange(true)
    }
  }

  const showingCount = agentCount > 0 && count.mounted

  return (
    <Popover modal={false} onOpenChange={handleOpenChange} open={menuOpen}>
      {/* The whole row is the anchor: the panel opens 12px to its right, top-aligned, not 12px from
          the status slot inside it. */}
      <PopoverAnchor asChild>
        <div
          aria-current={selected ? 'true' : undefined}
          aria-label={label}
          // The focused chat's machine, for themes: unlike aria-current (the window's connection),
          // this follows the chat across machines and survives the chat row scrolling out of view.
          data-active-host={containsFocusedChat ? '' : undefined}
          // Keep the status slot narrow until the folded agent count finishes fading out and unmounts,
          // so expanding never reserves both the 88px status slot and the count width on the same frame.
          data-collapsed={!open || showingCount ? 'true' : undefined}
          data-menu-open={menuOpen ? 'true' : undefined}
          data-slot="gateway-heading"
          data-tone={TONE[state]}
          onContextMenu={event => {
            // The heading's own right-click opens the unified dropdown. Agent cards and chat rows sit
            // outside this element and keep their own context menus untouched.
            event.preventDefault()
            handleOpenChange(true)
          }}
          onKeyDown={onHeadingKeyDown}
          ref={rowRef}
          role="group"
        >
          <RowButton
            aria-describedby={statusId}
            // aria-disabled, not disabled: the row stays on the arrow-key walk while it cannot fold.
            aria-disabled={onToggle ? undefined : true}
            aria-expanded={open}
            aria-label={toggleLabel}
            className="portal-machine-row"
            onClick={onToggle}
          >
            {/* A Hermes Cloud machine (synced, or a hand-saved row the sync adopted) says so on its name. */}
            <Tip label={registered && isCloudMachineRow(registered) ? copy.cloudMachine : null}>
              <span className="portal-machine-name">{label}</span>
            </Tip>
            {registered?.org && <span className="portal-machine-tag">{registered.org}</span>}
            {showingCount && (
              <span aria-hidden="true" className="portal-machine-count" ref={count.ref}>
                {t.agents.agentsCount(agentCount)}
              </span>
            )}
          </RowButton>
          <PopoverTrigger asChild>
            <button aria-describedby={statusId} aria-label={menuLabel} className="portal-machine-status" type="button">
              {/* The status text keeps the slot at rest; the ellipsis replaces it on hover, keyboard
                  focus within, or while open. Both reserve the slot, so the count and caret never move. */}
              <span aria-hidden className="portal-status-value">
                {status}
              </span>
              <span aria-hidden className="portal-status-more">
                <MoreHorizontal />
              </span>
            </button>
          </PopoverTrigger>
          {/* The status stays announced when the visible text is swapped for the ellipsis. */}
          <span aria-live="polite" className="sr-only" id={statusId}>
            {status}
          </span>
          {/* A machine that cannot take an agent keeps its button, which says what it waits for. */}
          <Tip label={machine.tip}>
            <Button
              aria-disabled={machine.owner ? undefined : true}
              // The tip says what the row does not; the name also says which machine, as its neighbours do.
              aria-label={`${machine.tip}: ${label}`}
              className="portal-section-action portal-device-add"
              onClick={() => machine.owner && onNewAgent(machine.owner)}
              size="icon-xs"
              variant="ghost"
            >
              <Plus aria-hidden className="size-4" />
            </Button>
          </Tip>
          <button
            aria-disabled={onToggle ? undefined : true}
            aria-expanded={open}
            aria-label={toggleLabel}
            className="portal-device-caret"
            onClick={onToggle}
            type="button"
          >
            <span className="portal-caret-flip" ref={caretRef}>
              <ChevronDown aria-hidden />
            </span>
          </button>
        </div>
      </PopoverAnchor>
      <PopoverContent
        align="start"
        aria-label={menuLabel}
        className="portal-device-menu-popover w-(--portal-device-menu-width) p-0"
        collisionPadding={12}
        side={menuSide}
        sideOffset={12}
        variant="menu"
      >
        {selected ? (
          <ActiveMachineStatusPanel
            address={address}
            moveDownDisabled={moveDownDisabled}
            moveUpDisabled={moveUpDisabled}
            name={label}
            onClose={() => setMenuOpen(false)}
            onMove={onMove}
          />
        ) : (
          <MachineStatusPanel
            address={address}
            connectionId={connectionId}
            label={label}
            moveDownDisabled={moveDownDisabled}
            moveUpDisabled={moveUpDisabled}
            onClose={() => setMenuOpen(false)}
            onMove={onMove}
          />
        )}
      </PopoverContent>
    </Popover>
  )
}
