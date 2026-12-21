import './connections.css'

import { useStore } from '@nanostores/react'
import { type ReactNode, useEffect, useMemo, useState } from 'react'

import { useSheetExitPayload } from '@/components/ui/sheet'
import type { ProfileScope } from '@/hermes'
import { $interfaceMode } from '@/store/interface-mode'

import type { McpServersController } from '../../mcp/use-mcp-servers'
import type { AccountOperation } from '../data/account-operations'
import { $awareness, awarenessFor, useAwarenessOwner } from '../data/awareness'
import type { WriteOutcome } from '../data/mutations'
import type { ProviderAppsView } from '../data/provider-apps'
import type { HostedConnectorsView } from '../data/queries'
import { cardKey, localServerName } from '../derive'
import type { PendingRename } from '../hosted-dialog'
import type { AccountRow, ConnectorCardModel } from '../types'

import { AwarenessPanel } from './awareness-panel'
import { ConnectionsCategoryDetail } from './category-detail'
import { ConnectionSheet } from './connection-sheet'
import { ConnectionToolsPage } from './connection-tools-page'
import { ConnectionsDirectoryRedesign } from './connections-directory'
import { type ConnectionsFilterState, EMPTY_CONNECTIONS_FILTER } from './filter-logic'
import { ProviderConnectionSheet } from './provider-sheet'
import { cardCtaKind, type ConnectionCategoryId, type ConnectionInterfaceMode } from './taxonomy'

export interface ConnectionsViewProps {
  addDisabled?: boolean
  agentControls: boolean
  busyKey?: null | string
  cards: readonly ConnectorCardModel[]
  controller: McpServersController
  hosted: HostedConnectorsView
  hostedFailed?: boolean
  loading?: boolean
  notices?: ReactNode
  onAddServer?: () => void
  onCloseCard: () => void
  onConnect: (card: ConnectorCardModel, alias?: string) => Promise<WriteOutcome | void>
  /** Signs out exactly the accounts the confirmation named, by id. */
  onDisconnectApp: (card: ConnectorCardModel, connectionIds: readonly string[]) => Promise<WriteOutcome>
  onGiveUp: (opId: string) => void
  onOpenCard: (card: ConnectorCardModel) => void
  onOpenPlugins?: (plugin: string) => void
  onPrefetch?: (card: ConnectorCardModel) => void
  onReconnect: (card: ConnectorCardModel, account?: AccountRow) => void
  onRemoveAccount: (card: ConnectorCardModel, account: AccountRow) => Promise<WriteOutcome>
  onRemoveLocalServer: (card: ConnectorCardModel) => void
  onRenameAccount: (connectionId: string, alias: string) => Promise<WriteOutcome>
  onRenameOpened?: () => void
  onRetryHosted?: () => void
  /** Sends an app's failed sign-in request again. */
  onRetrySignIn?: (card: ConnectorCardModel, operation: AccountOperation) => void
  /** Stops a connect the drawer is waiting on when no account operation is tracked. */
  onStopWaiting?: (card: ConnectorCardModel) => void
  /** A category See-All page or an app's Tools page owns the page header while open. */
  onSubviewChange?: (inSubview: boolean) => void
  onToggleForMe?: (card: ConnectorCardModel, next: boolean) => void
  onVerb: (card: ConnectorCardModel) => void
  /** The app drawer this page opens; the parent keys it, so route links and sign-ins can open it. */
  openCard: ConnectorCardModel | null
  pendingRename?: PendingRename | null
  profile: ProfileScope
  /** Model provider rows behind the provider apps (ChatGPT), by provider id. */
  /** Model provider apps (ChatGPT): their rows, failed state and the pinned owner their drawer acts on. */
  providerApps?: Pick<ProviderAppsView, 'failed' | 'owner' | 'providers'>
  togglePendingKey?: null | string
}

/**
 * The portal shell's Connections page: the directory, a category's See-All page,
 * and one app's Tools page share one filter and one drill-down. The page takes
 * its Simple/Advanced ordering from the window's interface mode, and defers
 * every connect, install and account write to the Connectors tab that owns them.
 */
export function ConnectionsView({
  addDisabled = false,
  agentControls,
  busyKey = null,
  cards,
  controller,
  hosted,
  hostedFailed = false,
  loading = false,
  notices,
  onAddServer,
  onCloseCard,
  onConnect,
  onDisconnectApp,
  onGiveUp,
  onOpenCard,
  onOpenPlugins,
  onPrefetch,
  onReconnect,
  onRemoveAccount,
  onRemoveLocalServer,
  onRenameAccount,
  onRenameOpened,
  onRetryHosted,
  onRetrySignIn,
  onStopWaiting,
  onSubviewChange,
  onToggleForMe,
  onVerb,
  openCard,
  pendingRename = null,
  profile,
  providerApps,
  togglePendingKey = null
}: ConnectionsViewProps) {
  const interfaceMode = useStore($interfaceMode)
  const awareness = awarenessFor(useStore($awareness), useAwarenessOwner(profile)).status
  // Local servers Awareness watches: their row says "In use for watching", as their sheet does.
  const watched = useMemo(() => {
    const keys = new Set((awareness?.accounts ?? []).map(entry => entry.key))

    return new Set(
      cards.filter(card => card.ways.local !== null && keys.has(`mcp:${localServerName(card)}`)).map(cardKey)
    )
  }, [awareness, cards])
  const mode: ConnectionInterfaceMode = interfaceMode === 'advanced' ? 'advanced' : 'simple'
  const [filter, setFilter] = useState<ConnectionsFilterState>(EMPTY_CONNECTIONS_FILTER)
  const [activeCategory, setActiveCategory] = useState<ConnectionCategoryId | null>(null)
  const [toolsCardKey, setToolsCardKey] = useState<null | string>(null)
  // Set only by the Tools page's Disconnect action, so the drawer opens its own confirmation.
  const [disconnectKey, setDisconnectKey] = useState<null | string>(null)
  // The Tools page a Disconnect request came from: canceling it goes straight back there.
  const [disconnectOriginToolsKey, setDisconnectOriginToolsKey] = useState<null | string>(null)

  const toolsCard = useMemo(
    () => (toolsCardKey === null ? null : (cards.find(card => cardKey(card) === toolsCardKey) ?? null)),
    [cards, toolsCardKey]
  )
  const inSubview = activeCategory !== null || toolsCard !== null
  const wantsDisconnect = openCard !== null && disconnectKey !== null && disconnectKey === cardKey(openCard)
  const sheetOpen = toolsCard === null && openCard !== null
  const { payload: activeSheet, release: releaseSheet } = useSheetExitPayload(
    sheetOpen ? { card: openCard, wantsDisconnect } : null
  )

  useEffect(() => {
    onSubviewChange?.(inSubview)
  }, [inSubview, onSubviewChange])

  useEffect(() => () => onSubviewChange?.(false), [onSubviewChange])

  useEffect(() => {
    setActiveCategory(null)
    setToolsCardKey(null)
    setDisconnectKey(null)
    setDisconnectOriginToolsKey(null)
    releaseSheet()
  }, [profile, releaseSheet])

  useEffect(() => {
    if (openCard === null && disconnectKey !== null) {
      setDisconnectKey(null)
      setDisconnectOriginToolsKey(null)
    }
  }, [disconnectKey, openCard])

  const openSheet = (card: ConnectorCardModel) => {
    setDisconnectKey(null)
    setDisconnectOriginToolsKey(null)
    onOpenCard(card)
  }

  const closeSheet = () => {
    setDisconnectKey(null)
    setDisconnectOriginToolsKey(null)
    onCloseCard()
  }

  // Cancel or Escape on the Disconnect modal: a Tools page request returns to that same page.
  const dismissDisconnect = () => {
    setDisconnectKey(null)
    const origin = disconnectOriginToolsKey
    setDisconnectOriginToolsKey(null)

    if (origin !== null) {
      setToolsCardKey(origin)
      onCloseCard()
    }
  }

  // "Remove one account instead": stay in the app drawer, whatever page asked for the disconnect.
  const settleDisconnectInSheet = () => {
    setDisconnectKey(null)
    setDisconnectOriginToolsKey(null)
  }

  const openDisconnect = (card: ConnectorCardModel) => {
    setDisconnectOriginToolsKey(toolsCardKey)
    setToolsCardKey(null)
    setDisconnectKey(cardKey(card))
    onOpenCard(card)
  }

  const openToolsPage = (card: ConnectorCardModel) => {
    setToolsCardKey(cardKey(card))
    closeSheet()
  }

  // A local server is removed, not disconnected through the hosted account door.
  const disconnectFromTools = (card: ConnectorCardModel) => {
    if (card.ways.hosted === null) {
      onRemoveLocalServer(card)

      return
    }

    openDisconnect(card)
  }

  const handleCta = (card: ConnectorCardModel) => {
    if (cardCtaKind(card) === 'manage') {
      openSheet(card)

      return
    }

    // Connect starts the operation and opens the drawer itself.
    onVerb(card)
  }

  // A model provider's app (ChatGPT) opens its own drawer: an account and models, no tools.
  const sheetProvider = activeSheet?.card.provider

  return (
    <>
      {toolsCard !== null ? (
        <ConnectionToolsPage
          agentControls={agentControls}
          card={toolsCard}
          controller={controller}
          hosted={hosted}
          key={cardKey(toolsCard)}
          onBack={() => setToolsCardKey(null)}
          onDisconnect={() => disconnectFromTools(toolsCard)}
          onOpenApp={() => {
            // The app's sheet owns the screen again: drop the tools page before it opens.
            setToolsCardKey(null)
            openSheet(toolsCard)
          }}
          onOpenPlugins={onOpenPlugins}
          onReconnect={() => onReconnect(toolsCard)}
          onRemoveLocalServer={() => onRemoveLocalServer(toolsCard)}
          profile={profile}
        />
      ) : activeCategory !== null ? (
        <ConnectionsCategoryDetail
          busyKey={busyKey}
          cards={cards}
          category={activeCategory}
          filter={filter}
          mode={mode}
          onBack={() => setActiveCategory(null)}
          onCtaClick={handleCta}
          onFilterChange={setFilter}
          onOpenCard={openSheet}
          onPrefetch={onPrefetch}
          watched={watched}
        />
      ) : (
        <ConnectionsDirectoryRedesign
          addDisabled={addDisabled}
          busyKey={busyKey}
          cards={cards}
          filter={filter}
          footer={<AwarenessPanel cards={cards} profile={profile} />}
          hideHeader
          hostedFailed={hostedFailed}
          loading={loading}
          mode={mode}
          notices={notices}
          onAddServer={onAddServer}
          onCtaClick={handleCta}
          onFilterChange={setFilter}
          onOpenCard={openSheet}
          onPrefetch={onPrefetch}
          onRetryHosted={onRetryHosted}
          onSelectCategory={setActiveCategory}
          watched={watched}
        />
      )}

      {activeSheet !== null && sheetProvider !== undefined ? (
        <ProviderConnectionSheet
          agentControls={agentControls}
          card={activeSheet.card}
          key={cardKey(activeSheet.card)}
          onClose={closeSheet}
          onExitComplete={releaseSheet}
          open={sheetOpen}
          profile={providerApps?.owner ?? profile}
          provider={providerApps?.providers.get(sheetProvider)}
          stale={providerApps?.failed ?? false}
        />
      ) : activeSheet !== null ? (
        <ConnectionSheet
          agentControls={agentControls}
          card={activeSheet.card}
          controller={controller}
          hosted={hosted}
          initialDisconnect={activeSheet.wantsDisconnect}
          key={cardKey(activeSheet.card)}
          onClose={closeSheet}
          onConnect={alias => onConnect(activeSheet.card, alias)}
          onDisconnectApp={connectionIds => onDisconnectApp(activeSheet.card, connectionIds)}
          onDisconnectChooseOne={settleDisconnectInSheet}
          onDisconnectDismiss={dismissDisconnect}
          onExitComplete={releaseSheet}
          onGiveUp={onGiveUp}
          onOpenPlugins={onOpenPlugins}
          onOpenToolsPage={openToolsPage}
          onReconnect={account => onReconnect(activeSheet.card, account)}
          onRemoveAccount={account => onRemoveAccount(activeSheet.card, account)}
          onRemoveLocalServer={() => onRemoveLocalServer(activeSheet.card)}
          onRenameAccount={onRenameAccount}
          onRenameOpened={onRenameOpened}
          onRetry={onRetrySignIn === undefined ? undefined : operation => onRetrySignIn(activeSheet.card, operation)}
          onStopWaiting={onStopWaiting}
          onToggleForMe={onToggleForMe === undefined ? undefined : next => onToggleForMe(activeSheet.card, next)}
          open={sheetOpen}
          pendingRename={pendingRename}
          profile={profile}
          retrying={busyKey === cardKey(activeSheet.card)}
          togglePending={togglePendingKey === activeSheet.card.slug}
        />
      ) : null}
    </>
  )
}
