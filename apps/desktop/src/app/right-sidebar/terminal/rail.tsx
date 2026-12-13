import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'

import { ConnectionGlyph } from '@/app/chat/sidebar/connection-glyph'
import { inDeveloperToolPanel, isChatTool } from '@/app/redesign/developer-tool-panel'
import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { Codicon } from '@/components/ui/codicon'
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuTrigger
} from '@/components/ui/context-menu'
import { Tip, TipHintLabel } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { formatCombo } from '@/lib/keybinds/combo'
import { isMetaClose, middleClickHandlers } from '@/lib/middle-click'
import { cn } from '@/lib/utils'
import { $connectionsRegistry } from '@/store/connections'
import { $bindings } from '@/store/keybinds'
import { $portalShell, usePortalShell } from '@/store/shell-variant'

import { $terminalCollapsedRail, setTerminalTakeover } from '../store'

import { NewTerminalButton } from './rail-new-terminal'
import { toggleTerminalPane } from './reveal-focus'
import { terminalHost, type TerminalHost } from './terminal-gateway'
import {
  $activeTerminalId,
  $terminalHostsMixed,
  $terminals,
  closeAllTerminals,
  closeOtherTerminals,
  closeTerminal,
  selectTerminal,
  type TerminalEntry
} from './terminals'

const RAIL_ACTION =
  'grid size-6 place-items-center rounded text-(--ui-text-tertiary) transition-colors hover:bg-(--chrome-action-hover) hover:text-foreground focus-visible:bg-(--chrome-action-hover) focus-visible:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-sidebar-ring'

// Portal's dock has its own header chevron. Hiding the side panel is a different action.
const $hideIcon = computed([$layoutTree, $portalShell, $terminalCollapsedRail], (tree, portal, keepsRail) => {
  if (portal) {
    return inDeveloperToolPanel('terminal') ? 'layout-sidebar-right-off' : null
  }

  const zone = tree && findGroupOfPane(tree, 'terminal')

  return keepsRail && zone && !zone.minimized && !isChatTool('terminal', zone) ? 'chevron-down' : null
})

/** Thin strip blended into the terminal surface, shown whenever a terminal
 *  exists. Each square is a tab (name + hotkey on hover). The redesign lays tabs
 *  out in a wrapping, horizontally readable row: a long command title either
 *  truncates to its own pill or takes the next row, never pushes its siblings
 *  out of an unscrollable strip. Every redesigned pill carries its own × that
 *  closes only that shell; classic's icon squares close by middle/⌘-click or the
 *  context menu, so none of their pixels is a close target. */
export function TerminalRail() {
  const redesigned = usePortalShell()
  const { t } = useI18n()
  const terminals = useStore($terminals)
  const activeId = useStore($activeTerminalId)
  const hideIcon = useStore($hideIcon)
  const hideLabel = redesigned ? t.titlebar.hideRightSidebar : t.rightSidebar.terminalHide
  const bindings = useStore($bindings)
  const toggleHint = bindings['view.showTerminal']?.[0]

  return (
    <div
      className={cn(
        'group/rail relative z-40 flex shrink-0 items-center border-(--ui-stroke-quaternary) bg-(--ui-terminal-surface-background)',
        redesigned ? 'min-h-10 w-full gap-1 border-b px-2.5 py-1' : 'h-full w-9 flex-col border-l'
      )}
      // The rail sits at the pane's outer edge, under the collapsed sidebars'
      // hover-reveal triggers; mark it so those triggers go pointer-transparent
      // while it's hovered (see the suppression rules in styles.css) and a reach
      // for a tab can't drag in the file-browser/review panel.
      data-suppress-pane-reveal=""
    >
      <ul
        aria-label={t.rightSidebar.terminalsAria}
        aria-orientation={redesigned ? 'horizontal' : 'vertical'}
        className={cn(
          'flex min-h-0 min-w-0 flex-1 items-center gap-0.5 self-stretch overscroll-contain py-1 [-ms-overflow-style:none] [scrollbar-width:none] [&::-webkit-scrollbar]:hidden',
          redesigned
            ? 'max-h-24 flex-wrap content-start overflow-y-auto overflow-x-hidden'
            : 'flex-col overflow-y-auto overflow-x-hidden'
        )}
        role="tablist"
      >
        {terminals.map((term, index) => (
          <TerminalRailItem
            active={term.id === activeId}
            canCloseOthers={terminals.length > 1}
            horizontal={redesigned}
            index={index}
            key={term.id}
            term={term}
            toggleHint={toggleHint}
          />
        ))}
        <NewTerminalButton className={RAIL_ACTION} horizontal={redesigned} />
      </ul>

      {hideIcon && (
        <div className={cn('flex shrink-0 items-center', !redesigned && 'flex-col pb-1.5')}>
          <Tip
            label={<TipHintLabel hint={toggleHint && formatCombo(toggleHint)} text={hideLabel} />}
            placement={redesigned ? 'toolbar' : 'right-rail'}
          >
            <button
              aria-label={hideLabel}
              className={cn(
                RAIL_ACTION,
                !redesigned && 'opacity-0 transition-opacity focus-visible:opacity-100 group-hover/rail:opacity-100'
              )}
              onClick={() => (redesigned ? toggleTerminalPane() : setTerminalTakeover(false))}
              type="button"
            >
              <Codicon name={hideIcon} size="0.8125rem" />
            </button>
          </Tip>
        </div>
      )}
    </div>
  )
}

interface TerminalRailItemProps {
  active: boolean
  canCloseOthers: boolean
  horizontal: boolean
  index: number
  term: TerminalEntry
  toggleHint?: string
}

function TerminalRailItem({ active, canCloseOthers, horizontal, index, term, toggleHint }: TerminalRailItemProps) {
  const { t } = useI18n()
  const registry = useStore($connectionsRegistry)
  const mixed = useStore($terminalHostsMixed)
  const host = terminalHost(term, registry)
  // Where the shell runs. This device stays unlabeled until a tab runs elsewhere.
  const shown = host === 'removed' || (host && (mixed || host.connection.kind !== 'local')) ? host : null
  const hostLabel = shown === 'removed' ? t.rightSidebar.terminalGatewayRemoved : shown?.connection.label
  const label = `${index + 1}. ${term.title}${shown ? ` · ${hostLabel}` : ''}`

  return (
    <ContextMenu>
      <ContextMenuTrigger asChild>
        <li
          className={cn('group/tab relative flex min-w-0', horizontal ? 'max-w-56 shrink-0' : 'w-full justify-center')}
        >
          {/* The vertical rail marks its active tab with an edge bar; the redesign's
              horizontal pills read from their fill alone. */}
          {active && !horizontal && (
            <span
              aria-hidden="true"
              className="absolute inset-y-0.5 right-0 w-0.5 rounded-l-sm bg-(--ui-stroke-primary)"
            />
          )}
          <Tip
            label={<TipHintLabel hint={toggleHint && formatCombo(toggleHint)} text={label} />}
            placement={horizontal ? 'toolbar' : 'right-rail'}
          >
            <button
              aria-label={label}
              aria-selected={active}
              className={cn(
                'relative flex h-7 min-w-0 items-center justify-center transition-colors',
                horizontal ? 'max-w-56 gap-1.5 rounded-[3px] py-0 pl-2.5 pr-7 text-[0.8125rem]' : 'w-7 rounded-md',
                active
                  ? 'bg-(--chrome-action-hover) text-foreground'
                  : 'text-(--ui-text-secondary) hover:bg-(--chrome-action-hover) hover:text-foreground'
              )}
              {...middleClickHandlers(() => closeTerminal(term.id))}
              // ⌘-click closes (the pane-tab gesture); a plain click selects.
              onClick={event => (isMetaClose(event) ? closeTerminal(term.id) : selectTerminal(term.id))}
              role="tab"
              type="button"
            >
              <Codicon
                className={cn('shrink-0', term.kind === 'agent' && !active && 'text-primary')}
                name={term.kind === 'agent' ? 'agent' : 'terminal'}
                size="0.875rem"
              />
              {horizontal && (
                <span className="min-w-0 truncate">
                  {term.title}
                  {/* The machine it runs on, by name: the pill has room the icon rail lacks. */}
                  {hostLabel && <span className="text-(--ui-text-tertiary)"> · {hostLabel}</span>}
                </span>
              )}
              {/* The icon rail's corner badge; the pill names the machine in its text instead. */}
              {!horizontal && <TerminalHostBadge host={shown} />}
            </button>
          </Tip>
          {/* One × per tab in the redesign's horizontal pills: ends THIS shell and
              nothing else. Classic keeps its icon-square tabs gesture-only
              (middle/⌘-click and the context menu), so no pixel of a 28px tab
              can kill a running shell by accident. The close sits beside the tab
              button (a nested button is invalid and a click would select the tab
              before closing it). The context menu keeps Close others / Close all. */}
          <TerminalTabClose horizontal={horizontal} term={term} />
        </li>
      </ContextMenuTrigger>
      <ContextMenuContent>
        <ContextMenuItem onSelect={() => closeTerminal(term.id)}>{t.common.close}</ContextMenuItem>
        <ContextMenuItem disabled={!canCloseOthers} onSelect={() => closeOtherTerminals(term.id)}>
          {t.rightSidebar.terminalCloseOthers}
        </ContextMenuItem>
        <ContextMenuItem onSelect={closeAllTerminals}>{t.rightSidebar.terminalCloseAll}</ContextMenuItem>
        <ContextMenuSeparator />
        <ContextMenuItem onSelect={() => (horizontal ? toggleTerminalPane() : setTerminalTakeover(false))}>
          {t.rightSidebar.terminalHide}
        </ContextMenuItem>
      </ContextMenuContent>
    </ContextMenu>
  )
}

interface TerminalTabCloseProps {
  horizontal: boolean
  term: TerminalEntry
}

/** The redesign pill's ×. Kept out of TerminalRailItem so each component stays
 *  under the code-health complexity budget and the close gesture reads in one
 *  place. Classic renders nothing: its tabs close by gesture or context menu, so
 *  no pixel of the 28px square is a close target. */
function TerminalTabClose({ horizontal, term }: TerminalTabCloseProps) {
  const { t } = useI18n()

  if (!horizontal) {
    return null
  }

  const closeLabel = `${t.common.close} ${term.title}`

  return (
    <Tip label={closeLabel} placement="toolbar">
      <button
        aria-label={closeLabel}
        className="absolute right-1 top-1/2 z-10 grid size-5 -translate-y-1/2 place-items-center rounded text-(--ui-text-secondary) transition-opacity hover:bg-(--chrome-action-hover) hover:text-foreground focus-visible:opacity-100 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-sidebar-ring"
        onClick={event => {
          // Never let the strip's own handlers (select, drag, context menu) read
          // a close as a tab press.
          event.preventDefault()
          event.stopPropagation()
          closeTerminal(term.id)
        }}
        type="button"
      >
        <Codicon name="close" size="0.75rem" />
      </button>
    </Tip>
  )
}

function TerminalHostBadge({ host }: { host: TerminalHost }) {
  if (!host) {
    return null
  }

  return (
    <span
      className="pointer-events-none absolute bottom-0 right-0.5 grid place-items-center rounded-sm bg-(--ui-terminal-surface-background)"
      data-terminal-host={host === 'removed' ? 'removed' : host.connection.id}
    >
      {host === 'removed' ? (
        <Codicon className="text-(--ui-text-quaternary)" name="debug-disconnect" size="0.625rem" />
      ) : (
        <ConnectionGlyph className="size-2.5 [&_svg]:size-2.5" connection={host.connection} />
      )}
    </span>
  )
}
