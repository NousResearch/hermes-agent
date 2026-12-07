import './portal-status-bar.css'

import { useStore } from '@nanostores/react'
import { createContext, type ReactNode, useContext, useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { useNavigate } from 'react-router'

import {
  STATUSBAR_WAITING,
  StatusbarControls,
  type StatusbarItem,
  StatusbarItemView,
  StatusbarVisibilityRows
} from '@/app/shell/statusbar-controls'
import { ContextMenu, ContextMenuContent, ContextMenuTrigger } from '@/components/ui/context-menu'
import { Tip, TipKeybindLabel } from '@/components/ui/tooltip'
import { $browserShortViewport, $virtualKeyboardOpen } from '@/lib/browser-viewport'
import { requestGatewayForActiveRoute } from '@/store/active-route-request'
import { syncApprovalModeForProfile } from '@/store/approval-mode'
import { $gateway } from '@/store/gateway'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { $portalStatusBarOpen, setPortalStatusBarOpen } from '@/store/portal-status-bar'
import { $activeGatewayProfile } from '@/store/profile'
import { $gatewayState } from '@/store/session'
import { $portalShell } from '@/store/shell-variant'
import { $statusbarHiddenIds } from '@/store/statusbar-prefs'

import { usePortalStatusBarCopy } from './portal-status-bar-copy'

/** The classic statusbar's live readouts that belong on the redesign's bar, in bar order:
 *  workspace first, then turn/cache/usage/resource readouts, then approval mode. */
const CHAT_STATUS_IDS: readonly string[] = [
  'workspace-cwd',
  'running-timer',
  'context-usage',
  'cache-hit-rate',
  'prompt-cache',
  'tokens-per-second',
  'session-timer',
  'plan-usage',
  'system-resources',
  'approval-mode'
]

/** The update pills close the bar, after plugin chips, as on the classic bar: a waiting update has
 *  to be in sight, not two clicks into the Settings menu. */
const TRAILING_STATUS_IDS: readonly string[] = ['version-client', 'version-backend']

/** Items the redesign's own chrome already carries: the popover's header opens the Command Center,
 *  the tool rail the terminal, and the popover's first card is the gateway's health. */
const CARRIED_BY_CHROME = new Set(['command-center', 'gateway-health', 'terminal'])

/** The frame makes room for the open bar off this attribute (portal-status-bar.css). */
const OPEN_ATTRIBUTE = 'data-portal-status-bar'

/** Must match the phone breakpoint in portal-status-bar.css, which takes the whole bar off screen. */
const BAR_HIDDEN_QUERY = '(max-width: 639.98px), (max-height: 30rem)'

/** Whether the responsive CSS has taken the bar off screen: the phone breakpoint, or a browser's
 *  short-viewport or raised-keyboard signal (lib/browser-viewport.ts). The bar's preference can still
 *  say "open" there, so the System popover has to take over everything the bar would have carried. */
function useBarHiddenByViewport(): boolean {
  const short = useStore($browserShortViewport)
  const keyboard = useStore($virtualKeyboardOpen)

  const [hidden, setHidden] = useState(
    () => typeof window.matchMedia === 'function' && window.matchMedia(BAR_HIDDEN_QUERY).matches
  )

  useEffect(() => {
    if (typeof window.matchMedia !== 'function') {
      return
    }

    const query = window.matchMedia(BAR_HIDDEN_QUERY)
    const sync = () => setHidden(query.matches)

    sync()
    query.addEventListener('change', sync)

    return () => query.removeEventListener('change', sync)
  }, [])

  return hidden || short || keyboard
}

/** The classic approval pill fetches its mode from the statusbar surface, which the redesign only
 *  mounts while the bar is open. Read it here while the bar is collapsed, so the System popover's
 *  pill never sits on its optimistic default. */
function useCollapsedApprovalModeSync(portal: boolean, barOpen: boolean): void {
  const profile = useStore($activeGatewayProfile)
  const gatewayState = useStore($gatewayState)
  // The active socket is part of the route: a switch to another gateway re-reads the mode.
  const routeIdentity = useStore($gateway)

  useEffect(() => {
    if (!portal || barOpen || gatewayState !== 'open') {
      return
    }

    void syncApprovalModeForProfile(
      (method, params) => requestGatewayForActiveRoute(profile, method, params),
      profile
    ).catch(() => undefined)
  }, [gatewayState, profile, portal, barOpen, routeIdentity])
}

const onBar = (item: StatusbarItem, contributed: ReadonlySet<string>) =>
  CHAT_STATUS_IDS.includes(item.id) || TRAILING_STATUS_IDS.includes(item.id) || contributed.has(item.id)

/** The classic bar's hide rule: a readout the user switched off stays off. An item without a
 *  toggle is never listed there and always shows; locked ones (the update pills) cannot be hidden. */
export function statusBarItems(
  items: readonly StatusbarItem[],
  contributed: ReadonlySet<string>,
  hiddenIds: readonly string[] = []
): StatusbarItem[] {
  const shown = items.filter(
    item =>
      !item.hidden &&
      (item.lockedVisible || !item.toggleLabel || !hiddenIds.includes(item.id)) &&
      item.label !== STATUSBAR_WAITING
  )

  return [
    ...CHAT_STATUS_IDS.flatMap(id => shown.filter(item => item.id === id)),
    ...shown.filter(item => contributed.has(item.id) && !CHAT_STATUS_IDS.includes(item.id)),
    ...TRAILING_STATUS_IDS.flatMap(id => shown.filter(item => item.id === id))
  ]
}

/** Everything else the classic bar held; the bar's own items too while it is collapsed, so
 *  collapsing it never strands a readout. */
export function systemStatusItems(
  items: readonly StatusbarItem[],
  contributed: ReadonlySet<string>,
  barOpen: boolean
): StatusbarItem[] {
  return items.filter(item => !CARRIED_BY_CHROME.has(item.id) && !(barOpen && onBar(item, contributed)))
}

/** Whether the open bar's frame owns the right-click menu root. The frame must stay the trigger —
 *  chips, the gaps between them and the toggle are one target, and the bar can end up with no
 *  chips at all — while the strip is the only place that knows what can be toggled, so it renders
 *  the menu's content. */
const PortalStatusBarMenuContext = createContext(false)

/** The bar's frame, mounted once by the rail: the chips it is handed while open, and its toggle.
 *  Portalled to the body so it stands in the canvas under the workspace frame on every page. */
export function PortalStatusBar({ children }: { children?: ReactNode }) {
  const portal = useStore($portalShell)
  const advanced = useStore($showsAdvancedChrome)
  const open = useStore($portalStatusBarOpen)
  const shown = portal && advanced
  const effectiveOpen = shown && open
  const copy = usePortalStatusBarCopy()
  const label = open ? copy.collapse : copy.open

  useCollapsedApprovalModeSync(portal, effectiveOpen)

  useEffect(() => {
    const root = document.documentElement

    root.toggleAttribute(OPEN_ATTRIBUTE, effectiveOpen)

    return () => root.removeAttribute(OPEN_ATTRIBUTE)
  }, [effectiveOpen])

  if (!shown) {
    return null
  }
  const frame = (
    <div data-open={open || undefined} data-slot="portal-status-bar">
      <PortalStatusBarMenuContext.Provider value={open}>{children}</PortalStatusBarMenuContext.Provider>
      <Tip label={<TipKeybindLabel actionId="view.toggleStatusbar" text={label} />}>
        <button
          aria-expanded={open}
          aria-label={label}
          data-slot="portal-status-bar-toggle"
          onClick={() => setPortalStatusBarOpen(!open)}
          type="button"
        >
          <span aria-hidden />
        </button>
      </Tip>
    </div>
  )

  return createPortal(
    // Collapsed, the bar is just its toggle: there is no strip to publish what the menu would
    // edit, so the menu waits for the bar to open. Open, the whole frame is the target.
    open ? (
      <ContextMenu>
        <ContextMenuTrigger asChild>{frame}</ContextMenuTrigger>
      </ContextMenu>
    ) : (
      frame
    ),
    document.body
  )
}

/** The open bar's chips, rendered where the status data lives. */
export function PortalStatusBarItems(props: { contributed: ReadonlySet<string>; items: readonly StatusbarItem[] }) {
  const navigate = useNavigate()
  const hiddenIds = useStore($statusbarHiddenIds)
  const inFrameMenu = useContext(PortalStatusBarMenuContext)

  // `statusBarItems` has already dropped hidden readouts, so the menu lists the raw candidates
  // instead: a hidden one has to be there to be switched back on. Waiting readouts stay listed
  // too — their toggle does not depend on a value having arrived.
  const toggleItems = props.items.filter(item => !item.hidden && item.toggleLabel && onBar(item, props.contributed))

  const menu = (
    <ContextMenuContent className="w-52">
      <StatusbarVisibilityRows hiddenIds={hiddenIds} items={toggleItems} />
    </ContextMenuContent>
  )

  const chips = (
    <div data-slot="portal-status-bar-items">
      {statusBarItems(props.items, props.contributed, hiddenIds).map(item => (
        <StatusbarItemView item={item} key={item.id} navigate={navigate} />
      ))}
      {inFrameMenu && menu}
    </div>
  )

  // In the bar the frame is the target, so its toggle and empty space reach the menu even when
  // every chip is hidden. Standalone (a test, another surface) the strip is its own target.
  return inFrameMenu ? (
    chips
  ) : (
    <ContextMenu>
      <ContextMenuTrigger asChild>{chips}</ContextMenuTrigger>
      {menu}
    </ContextMenu>
  )
}

/** The System popover's rows under the machine card: what the classic bar held that the open status
 *  bar does not show. While the preference is open but the responsive CSS has taken the bar off
 *  screen, the bar's own items join them: there is no other pointer path to that readout. */
export function PortalSystemStatus(props: { contributed: ReadonlySet<string>; items: readonly StatusbarItem[] }) {
  const advanced = useStore($showsAdvancedChrome)
  const open = useStore($portalStatusBarOpen)
  const hiddenByViewport = useBarHiddenByViewport()

  return (
    <div data-slot="portal-system-status">
      <StatusbarControls
        items={systemStatusItems(props.items, props.contributed, advanced && open && !hiddenByViewport)}
        sidebar
      />
    </div>
  )
}
