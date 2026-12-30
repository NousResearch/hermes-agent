import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useMemo } from 'react'

import type { StatusbarItem } from '@/app/shell/statusbar-controls'
import {
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator
} from '@/components/ui/dropdown-menu'
import { $registryVersion, registry } from '@/contrib/registry'
import type { PluginWorkspaceOptions } from '@/contrib/types'
import { useI18n } from '@/i18n'
import { Shield, ShieldOff, Zap } from '@/lib/icons'
import { $frontChatYolo } from '@/lib/yolo-session'
import {
  $approvalModes,
  $approvalModesManaged,
  type ApprovalMode,
  approvalModeIn,
  approvalModeManagedIn,
  approvalModeRead,
  type ApprovalOwner
} from '@/store/approval-mode'
import { $frontContentPane } from '@/store/session-focus'

import { selectApprovalModeForOwner, useApprovalOwnerRequester, useApprovalOwnerSync } from './approval-owner'

const declaresPerProfileApprovals = (paneId: string): boolean =>
  (registry.getArea('panes').find(c => c.id === paneId)?.data as Partial<PluginWorkspaceOptions> | undefined)
    ?.approvalScope === 'per-profile'

// A workspace that declares `approvalScope: 'per-profile'` (a group room) runs several
// independently gated profiles, so the ambient profile's mode neither describes nor controls it.
const $showsPerProfileWorkspace = computed([$frontContentPane, $registryVersion], pane =>
  Boolean(pane && declaresPerProfileApprovals(pane))
)

export function useApprovalModeStatusbarItem(
  // The agent the chip describes and writes: the focused chat's owner, never a bare
  // profile name, which every gateway serving a `default` shares (#166589).
  owner: ApprovalOwner,
  gatewayState: string,
  // Identity of the window's active route: a move between gateways re-reads the mode.
  routeIdentity?: unknown
): StatusbarItem {
  const { t } = useI18n()
  const copy = t.shell.approvalMode
  const modes = useStore($approvalModes)
  const managedModes = useStore($approvalModesManaged)
  const mode = approvalModeIn(modes, owner)
  const yolo = useStore($frontChatYolo)
  const requestGateway = useApprovalOwnerRequester(owner)
  const hasProfileTarget = !useStore($showsPerProfileWorkspace)

  const labels = useMemo<Record<ApprovalMode, string>>(
    () => ({ manual: copy.manual, smart: copy.smart, off: copy.off }),
    [copy.manual, copy.off, copy.smart]
  )

  const descriptions = useMemo<Record<ApprovalMode, string>>(
    () => ({
      manual: copy.manualDescription,
      smart: copy.smartDescription,
      off: copy.offDescription
    }),
    [copy.manualDescription, copy.offDescription, copy.smartDescription]
  )

  // The shell (and this chip) mount before the gateway socket opens at boot, and a sync issued
  // that early rejects with "Hermes gateway unavailable", leaving the chip on its optimistic
  // 'smart' default until some later session event reconciles it. Gate on the open socket and
  // re-run when it opens (or a reconnect lands), the same way useStatusSnapshot does.
  const ownerOpen = useApprovalOwnerSync(owner, gatewayState === 'open', routeIdentity)
  // The safety indicator never shows a mode it has not read: while the owner's gateway is down, or
  // before its first read lands, it says so instead of a cached or assumed mode.
  const read = ownerOpen && approvalModeRead(modes, owner)
  const managed = read && approvalModeManagedIn(managedModes, owner)
  // A sidecar's session info also reports yolo for profile-wide Off, which names itself.
  const showYolo = read && yolo && mode !== 'off'

  if (!hasProfileTarget) {
    return {
      icon: <Shield className="size-3.5 opacity-70" />,
      id: 'approval-mode',
      label: copy.perProfile,
      menuAlign: 'end',
      menuClassName: 'w-72 p-1',
      menuContent: <DropdownMenuLabel className="whitespace-normal">{copy.perProfileDescription}</DropdownMenuLabel>,
      title: copy.perProfileDescription,
      variant: 'menu'
    }
  }

  const menu = (
    <>
      <DropdownMenuLabel>{copy.title}</DropdownMenuLabel>
      {!read && (
        <DropdownMenuLabel className="whitespace-normal font-normal text-(--ui-text-tertiary)">
          {copy.unreadDescription}
        </DropdownMenuLabel>
      )}
      {showYolo && (
        <DropdownMenuLabel className="whitespace-normal font-normal text-(--ui-text-tertiary)">
          {copy.yoloDescription}
        </DropdownMenuLabel>
      )}
      {managed && (
        <DropdownMenuLabel className="whitespace-normal font-normal text-(--ui-text-tertiary)">
          {copy.managedDescription}
        </DropdownMenuLabel>
      )}
      <DropdownMenuSeparator />
      <DropdownMenuRadioGroup
        onValueChange={value => {
          void selectApprovalModeForOwner(requestGateway, owner, value as ApprovalMode, labels, copy)
        }}
        value={read ? mode : ''}
      >
        {(['manual', 'smart', 'off'] as const).map(value => (
          <DropdownMenuRadioItem className="items-start gap-2" disabled={managed} key={value} value={value}>
            <span className="flex min-w-0 flex-col gap-0.5">
              <span className="text-xs text-foreground">{labels[value]}</span>
              <span className="text-[0.6875rem] leading-snug text-(--ui-text-tertiary)">{descriptions[value]}</span>
            </span>
          </DropdownMenuRadioItem>
        ))}
      </DropdownMenuRadioGroup>
    </>
  )

  if (!read) {
    return {
      icon: <Shield className="size-3.5 opacity-40" />,
      id: 'approval-mode',
      label: copy.unread,
      menuAlign: 'end',
      menuClassName: 'w-72 p-1',
      menuContent: menu,
      title: copy.ariaLabel(copy.unread),
      variant: 'menu'
    }
  }

  // The menu stays bound to the profile's mode even when the chat in front overrides the label.
  const bypass = mode === 'off' || showYolo
  const BypassIcon = showYolo ? Zap : ShieldOff
  const title = managed ? `${copy.ariaLabel(labels[mode])} — ${copy.managedDescription}` : copy.ariaLabel(labels[mode])

  return {
    // `approval-mode-off` is the redesign bar's hook: its chip rule restyles every chip alike (portal-status-bar.css).
    className: bypass ? 'approval-mode-off bg-(--chrome-action-hover) text-foreground' : undefined,
    icon: bypass ? <BypassIcon className="size-3.5" /> : <Shield className="size-3.5 opacity-70" />,
    id: 'approval-mode',
    label: showYolo ? 'YOLO' : labels[mode],
    menuAlign: 'end',
    menuClassName: 'w-72 p-1',
    menuContent: menu,
    title: showYolo ? `${t.desktop.yoloSystem(true)} · ${title}` : title,
    variant: 'menu'
  }
}
