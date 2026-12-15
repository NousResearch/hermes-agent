import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'

import { ConnectionGlyph } from '@/app/chat/sidebar/connection-glyph'
import { Codicon } from '@/components/ui/codicon'
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuLabel,
  ContextMenuTrigger
} from '@/components/ui/context-menu'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip, TipHintLabel } from '@/components/ui/tooltip'
import type { DesktopRegistryConnection } from '@/global'
import { useI18n } from '@/i18n'
import { formatCombo } from '@/lib/keybinds/combo'
import { cn } from '@/lib/utils'
import { $connectionsRegistry } from '@/store/connections'
import { $bindings } from '@/store/keybinds'
import { $activeGatewayProfile } from '@/store/profile'

import { ProjectCommandItems, useProjectCommands } from './project-command-items'
import { $localGateway, $terminalShellGateways, defaultTerminalGateway, shellGatewayFor } from './terminal-gateway'
import { createTerminal } from './terminals'

type GatewayChoice = Pick<DesktopRegistryConnection, 'id' | 'kind' | 'label'>

// Same {connectionId, profile} record as +, so the SSH tunnel is the active
// profile's. The session's cwd is a path on its own host: a tab on another
// gateway starts in its home instead.
function openOn(choice: GatewayChoice) {
  const gateway = shellGatewayFor(choice.id, $activeGatewayProfile.get(), $connectionsRegistry.get())
  const session = defaultTerminalGateway()
  const sameHost = !session || gateway?.connectionId === session.connectionId

  createTerminal(sameHost ? undefined : '', gateway)
}

/** The rail's new-terminal control. Click opens on the gateway picked in
 *  Sessions; with an SSH gateway registered, the chevron (or a right-click on
 *  +) opens one on any shell-capable gateway, so hosts sit side by side. */
export function NewTerminalButton({ className, horizontal = false }: { className: string; horizontal?: boolean }) {
  const { t } = useI18n()
  const bindings = useStore($bindings)
  const local = useStore($localGateway)
  const sshGateways = useStore($terminalShellGateways)
  const newHint = bindings['view.newTerminal']?.[0]
  const choices: GatewayChoice[] = sshGateways.length ? [...(local ? [local] : []), ...sshGateways] : []
  const project = useProjectCommands()
  const menuLabel = choices.length ? t.rightSidebar.terminalNewOn : t.rightSidebar.projectCommands.menu

  const button = (
    <button
      aria-label={t.rightSidebar.terminalNew}
      className={cn(className, 'size-7 text-(--ui-text-quaternary)')}
      onClick={() => createTerminal()}
      type="button"
    >
      <Codicon name="add" size="0.8125rem" />
    </button>
  )

  // The context-menu trigger (when there is one) sits inside the Tip, right on
  // the button: Tip hands its extra props to the tooltip content, so a trigger
  // wrapped around it never reaches the button.
  const tipped = (trigger: ReactNode) => (
    <Tip
      label={<TipHintLabel hint={newHint && formatCombo(newHint)} text={t.rightSidebar.terminalNew} />}
      placement={horizontal ? "toolbar" : "right-rail"}
    >
      {trigger}
    </Tip>
  )

  if (!choices.length && !project.state) {
    // No menu to open yet: reaching for + re-reads, so a commands file added since shows its chevron.
    return (
      <li
        className={cn("flex justify-center", horizontal ? "shrink-0" : "w-full")}
        data-slot="terminal-new"
        onFocus={project.refresh}
        onPointerEnter={project.refresh}
      >
        {tipped(button)}
      </li>
    )
  }

  const items = (Item: typeof ContextMenuItem | typeof DropdownMenuItem): ReactNode =>
    choices.map(choice => (
      <Item data-terminal-gateway={choice.id} key={choice.id} onSelect={() => openOn(choice)}>
        <ConnectionGlyph connection={choice} />
        {choice.label}
      </Item>
    ))

  return (
    <li className={cn("flex items-center", horizontal ? "shrink-0" : "w-full flex-col")}>
      {choices.length ? (
        <ContextMenu>
          {tipped(<ContextMenuTrigger asChild>{button}</ContextMenuTrigger>)}
          <ContextMenuContent>
            <ContextMenuLabel>{t.rightSidebar.terminalNewOn}</ContextMenuLabel>
            {items(ContextMenuItem)}
          </ContextMenuContent>
        </ContextMenu>
      ) : (
        tipped(button)
      )}
      <DropdownMenu onOpenChange={open => open && project.refresh()}>
        <Tip label={menuLabel} placement={horizontal ? "toolbar" : "right-rail"}>
          <DropdownMenuTrigger asChild>
            <button
              aria-label={menuLabel}
              className={cn(className, 'text-(--ui-text-quaternary)', horizontal ? 'h-7 w-4' : 'h-3.5 w-7')}
              data-slot="terminal-new-on"
              type="button"
            >
              <Codicon name="chevron-down" size="0.625rem" />
            </button>
          </DropdownMenuTrigger>
        </Tip>
        <DropdownMenuContent align="start" side={horizontal ? "bottom" : "left"}>
          {choices.length > 0 && <DropdownMenuLabel>{t.rightSidebar.terminalNewOn}</DropdownMenuLabel>}
          {items(DropdownMenuItem)}
          {project.state && (
            <ProjectCommandItems
              cwd={project.cwd}
              onReviewed={project.refresh}
              separated={choices.length > 0}
              state={project.state}
            />
          )}
        </DropdownMenuContent>
      </DropdownMenu>
    </li>
  )
}
