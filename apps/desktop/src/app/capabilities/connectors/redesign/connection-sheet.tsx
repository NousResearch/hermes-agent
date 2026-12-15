import './connections.css'

import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { Sheet, SheetContent } from '@/components/ui/sheet'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { useRootAttribute } from '@/lib/root-attribute'
import { notify, readableError } from '@/store/notifications'

import type { McpServersController } from '../../mcp/use-mcp-servers'
import { $accountOperations, type AccountOperation, accountOperationFor, retryable } from '../data/account-operations'
import { accountName, distinctAccountNames, memberRevision } from '../data/join'
import type { WriteOutcome } from '../data/mutations'
import { type HostedConnectorsView, useConnectorTools } from '../data/queries'
import { localServerName } from '../derive'
import { type PendingRename, renameLinkTarget } from '../hosted-dialog'
import type { AccountRow, ConnectorCardModel } from '../types'

import {
  AccountSection,
  AvailabilitySection,
  canReauthenticateLocal,
  DisconnectModal,
  HeaderMenu,
  SheetBanner,
  type SheetBannerState,
  SheetHeader,
  ToolPermissionsCard,
  useLocalTools
} from './connection-sheet-parts'
import { useConnectionsCopy } from './connections-copy'

const NO_ACCOUNTS: readonly AccountRow[] = []

function canEditSheetTools(
  localMode: boolean,
  agentControls: boolean,
  hostedConnected: boolean,
  hosted: HostedConnectorsView
): boolean {
  if (localMode) {
    return agentControls
  }

  return hostedConnected && agentControls && !hosted.rulesFailed && memberRevision(hosted.policy) !== undefined
}

export interface ConnectionSheetProps {
  agentControls: boolean
  card: ConnectorCardModel
  controller: McpServersController
  hosted: HostedConnectorsView
  /** Opens the drawer on its disconnect confirmation (the Tools page's own Disconnect action). */
  initialDisconnect?: boolean
  onClose: () => void
  onConnect: (alias?: string) => Promise<WriteOutcome | void>
  /** Signs out the accounts the confirmation named; a retry repeats that same set. */
  onDisconnectApp: (connectionIds: readonly string[]) => Promise<WriteOutcome>
  /** The tools page opened the drawer's confirmation; clearing it keeps the parent key in sync. */
  onDisconnectDismiss?: () => void
  /** "Remove one account instead": the disconnect request is done, but the drawer stays open on its accounts. */
  onDisconnectChooseOne?: () => void
  onExitComplete?: () => void
  onGiveUp: (opId: string) => void
  onOpenPlugins?: (plugin: string) => void
  onOpenToolsPage: (card: ConnectorCardModel) => void
  onReconnect: (account?: AccountRow) => void
  onRemoveAccount: (account: AccountRow) => Promise<WriteOutcome>
  onRemoveLocalServer: () => void
  onRenameAccount: (connectionId: string, alias: string) => Promise<WriteOutcome>
  onRenameOpened?: () => void
  /** Sends a failed sign-in's own request again, so the backend mints a fresh link on that operation. */
  onRetry?: (operation: AccountOperation) => void
  onStopWaiting?: (card: ConnectorCardModel) => void
  onToggleForMe?: (next: boolean) => void
  open?: boolean
  pendingRename?: PendingRename | null
  profile: ProfileScope
  /** A sign-in request for this app is in flight; Try again stays disabled until it settles. */
  retrying?: boolean
  togglePending: boolean
}

export function ConnectionSheet({
  agentControls,
  card,
  controller,
  hosted,
  initialDisconnect = false,
  onClose,
  onConnect,
  onDisconnectApp,
  onDisconnectDismiss,
  onDisconnectChooseOne,
  onExitComplete,
  onGiveUp,
  onOpenPlugins,
  onOpenToolsPage,
  onReconnect,
  onRemoveAccount,
  onRemoveLocalServer,
  onRenameAccount,
  onRenameOpened,
  onRetry,
  onStopWaiting,
  onToggleForMe,
  open = true,
  pendingRename = null,
  profile,
  retrying = false,
  togglePending
}: ConnectionSheetProps) {
  const copy = useConnectionsCopy()
  const { t } = useI18n()
  // The drawer owns the window while it is open: its scrim covers the whole window and the band's
  // fixed chrome stands down, exactly as it does under a shell sheet (portal-shell.css,
  // data-portal-sheet). The drawer's own header keeps the top-right corner — close, and its menu
  // when connected — so no app-level tool (the Layout editor) reads as the drawer's own actions.
  useRootAttribute('data-connection-sheet', true)
  const sheet = useRef<HTMLDivElement | null>(null)
  const operations = useStore($accountOperations)
  const hostedWay = card.ways.hosted
  const local = card.ways.local
  const accounts = hostedWay?.accounts ?? NO_ACCOUNTS
  const operation = accountOperationFor(operations, card.slug, profile)
  const hostedConnected = hostedWay?.connected === true
  const localInstalled = local !== null
  const localMode = !hostedConnected && localInstalled
  const tools = useConnectorTools(
    profile,
    hostedWay === null || localMode ? null : card.slug,
    hosted.listSlugs.has(card.slug)
  )
  const localTools = useLocalTools(controller, card, localMode)
  const connected = hostedConnected || localInstalled
  // A sign-in whose every app failed or expired waits on no browser: the account card shows why instead.
  // Read `operation` before `retryable`: its type guard narrows `operation` to never on the false branch.
  const waiting =
    !hostedConnected &&
    (hostedWay?.state === 'connecting' || (operation !== null && !operation.settled)) &&
    !retryable(operation)

  const [banner, setBanner] = useState<SheetBannerState | null>(null)
  const [busy, setBusy] = useState(false)
  const [disconnectOpen, setDisconnectOpen] = useState(initialDisconnect)
  const [renameAccountId, setRenameAccountId] = useState<null | string>(null)
  const [handledRename, setHandledRename] = useState<null | string>(null)
  // The newest app-wide disconnect attempt. Choosing another way out, or the drawer going away, moves it
  // on, so an older attempt's answer neither paints a banner nor closes the drawer.
  const disconnectAttempt = useRef(0)
  const disconnectBanner = useRef<SheetBannerState | null>(null)

  useEffect(
    () => () => {
      disconnectAttempt.current += 1
    },
    []
  )

  const dropDisconnectIntent = () => {
    const stale = disconnectBanner.current
    disconnectAttempt.current += 1
    disconnectBanner.current = null
    setBanner(current => (current !== null && current === stale ? null : current))
  }

  // A Tools page Disconnect request can arrive while the sheet is already mounted: open on the
  // flip to true, with no `key` churn and no remount.
  useEffect(() => {
    if (initialDisconnect) {
      setDisconnectOpen(true)
    }
  }, [initialDisconnect])

  const closeDisconnect = useCallback(() => {
    setDisconnectOpen(false)
    onDisconnectDismiss?.()
    sheet.current?.focus()
  }, [onDisconnectDismiss])

  const renameTarget = useMemo(
    () => renameLinkTarget(pendingRename, card.slug, accounts, hosted.accountsLoaded),
    [accounts, card.slug, hosted.accountsLoaded, pendingRename]
  )

  useEffect(() => {
    if (pendingRename?.slug !== card.slug || handledRename === pendingRename.connectionId) {
      return
    }

    if (renameTarget === 'gone') {
      setHandledRename(pendingRename.connectionId)
      notify({ kind: 'info', message: t.connectorsPage.accounts.renameGone })
      onRenameOpened?.()

      return
    }

    if (renameTarget) {
      setHandledRename(pendingRename.connectionId)
      setRenameAccountId(renameTarget.connection_id)
      onRenameOpened?.()
    }
  }, [card.slug, handledRename, onRenameOpened, pendingRename, renameTarget, t.connectorsPage.accounts.renameGone])

  const connect = async (alias?: string) => {
    if (busy) {
      return
    }

    setBanner(null)
    setBusy(true)

    try {
      const outcome = await onConnect(alias)

      if (outcome && !outcome.ok) {
        setBanner({
          kind: 'error',
          retry: () => void connect(alias),
          text: readableError(outcome.error, copy.errors.connectBody).message
        })
      }
    } finally {
      setBusy(false)
    }
  }

  const removeAccount = async (account: AccountRow) => {
    if (busy) {
      return
    }

    const name = accountName(account)
    setBanner(null)
    setBusy(true)

    try {
      const outcome = await onRemoveAccount(account)

      if (!outcome.ok) {
        setBanner({
          kind: 'error',
          retry: () => void removeAccount(account),
          text: copy.sheet.removeFailed(name)
        })

        return
      }

      setBanner({ kind: 'success', text: copy.sheet.removedSuccess(name) })
    } finally {
      setBusy(false)
    }
  }

  const disconnectApp = async (connectionIds: readonly string[]) => {
    if (busy) {
      return
    }

    const attempt = ++disconnectAttempt.current
    setBanner(null)
    setDisconnectOpen(false)
    setBusy(true)

    try {
      const outcome = await onDisconnectApp(connectionIds)

      if (attempt !== disconnectAttempt.current) {
        return
      }

      if (!outcome.ok) {
        const failure: SheetBannerState = {
          kind: 'error',
          retry: () => void disconnectApp(connectionIds),
          text: copy.sheet.disconnectFailed(card.name)
        }

        disconnectBanner.current = failure
        setBanner(failure)

        return
      }
    } finally {
      setBusy(false)
    }

    if (attempt === disconnectAttempt.current) {
      onClose()
    }
  }

  const serverName = localServerName(card)
  const refreshTools = () => {
    if (hostedConnected) {
      tools.refresh()

      return
    }

    void controller.runProbe(serverName, { refresh: true })
  }

  const canReconnectLocal = localMode && canReauthenticateLocal(controller.servers[serverName], local)
  const reconnect = () => {
    if (hostedConnected) {
      onReconnect(accounts.length === 1 ? accounts[0] : undefined)

      return
    }

    void controller.authenticate(serverName)
  }
  const toolsEditable = canEditSheetTools(localMode, agentControls, hostedConnected, hosted)
  const plugin = card.plugin
  const openPlugins = plugin && onOpenPlugins ? () => onOpenPlugins(plugin) : undefined
  const menu = connected ? (
    <HeaderMenu
      canReconnect={canReconnectLocal}
      disabled={busy}
      kind={hostedConnected ? 'hosted' : 'local'}
      onDisconnect={() => setDisconnectOpen(true)}
      onOpenPlugins={openPlugins}
      onReconnect={reconnect}
      onRefreshTools={refreshTools}
      onRemoveLocal={card.plugin === undefined ? onRemoveLocalServer : undefined}
    />
  ) : null

  return (
    <Sheet
      onOpenChange={next => {
        if (!next) {
          onClose()
        }
      }}
      open={open}
    >
      <SheetContent
        aria-describedby={undefined}
        aria-label={card.name}
        className="conn-sheet gap-0 p-0 outline-none sm:max-w-none"
        data-page-surface=""
        data-slot="connection-sheet"
        onEscapeKeyDown={event => {
          if (disconnectOpen) {
            event.preventDefault()
            closeDisconnect()
          }
        }}
        onExitComplete={onExitComplete}
        ref={sheet}
        showCloseButton={false}
        side="right"
      >
        <div aria-hidden={disconnectOpen || undefined} className="flex min-h-0 flex-1 flex-col" inert={disconnectOpen}>
          <SheetHeader card={card} connected={connected} menu={menu} onClose={onClose} />

          <div className="conn-sheet-body min-h-0 flex-1 overflow-y-auto px-6 pb-6" data-sheet-scroll="">
            {banner ? <SheetBanner banner={banner} busy={busy} onDismiss={() => setBanner(null)} /> : null}

            <div className="grid grid-cols-[minmax(0,1fr)] gap-3" data-sheet-reveal="children">
              <AvailabilitySection
                agentControls={agentControls}
                hostedWay={hostedWay}
                local={local}
                onServerEnabledChange={next => void controller.setServerEnabled(localServerName(card), next)}
                onToggleForMe={onToggleForMe}
                plugin={card.plugin}
                togglePending={togglePending}
              />

              <AccountSection
                accounts={accounts}
                appName={card.name}
                busy={busy}
                card={card}
                hostedConnected={hostedConnected}
                key={`account-${card.slug}`}
                local={local}
                localInstalled={localInstalled}
                onAdd={connect}
                onAuthenticate={() => void controller.authenticate(serverName)}
                onGiveUp={onGiveUp}
                onOpenPlugins={onOpenPlugins}
                onRemove={account => void removeAccount(account)}
                onRename={onRenameAccount}
                onRenamed={alias => setBanner({ kind: 'success', text: copy.toast.renamed(alias) })}
                onRetry={onRetry}
                onStopWaiting={onStopWaiting}
                operation={operation}
                renameAccountId={renameAccountId}
                retrying={retrying}
                waiting={waiting}
              />

              <ToolPermissionsCard
                card={card}
                connected={connected}
                disabledTools={hostedWay?.disabledTools}
                editable={toolsEditable}
                key={`tools-${card.slug}`}
                localTools={localMode ? localTools : undefined}
                onError={message => setBanner({ kind: 'error', text: message })}
                onOpen={() => onOpenToolsPage(card)}
                policy={hosted.policy}
                profile={profile}
                tools={tools}
              />
            </div>
          </div>
        </div>

        {disconnectOpen ? (
          <DisconnectModal
            accountNames={distinctAccountNames(accounts, copy.sheet.numberedAccount)}
            appName={card.name}
            busy={busy}
            onCancel={closeDisconnect}
            onChooseOne={() => {
              // Not closeDisconnect: a Tools page request would return to Tools and close this drawer.
              setDisconnectOpen(false)
              // The failed app-wide attempt is no longer what the user wants: its Try again must not linger.
              dropDisconnectIntent()
              onDisconnectChooseOne?.()
              sheet.current?.focus()
              // The Accounts card lists a Remove for each one.
              requestAnimationFrame(() => {
                document
                  .querySelector<HTMLElement>('[data-slot="connection-sheet"] .conn-card-accounts')
                  ?.scrollIntoView({ block: 'center' })
              })
            }}
            onConfirm={() => void disconnectApp(accounts.map(account => account.connection_id))}
            showKeeps
          />
        ) : null}
      </SheetContent>
    </Sheet>
  )
}
