import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { capabilityScoped } from '@/api/client'
import { Button } from '@/components/ui/button'
import type { HermesGateway, ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { $freeTierStatus } from '@/store/free-tier'
import { $freeTierSignIn, $openAppWindows } from '@/store/free-tier-sign-in'
import { notifyError } from '@/store/notifications'

import { installBundledEntry } from '../mcp/install-catalog-entry'
import { useMcpServers } from '../mcp/use-mcp-servers'
import { AgentCapabilityBanner } from '../ui/agent-capability'
import { useAgentCapabilityCopy } from '../ui/agent-capability-copy'

import { AddServerDialog } from './add-dialog'
import { AgentConnectors } from './agent-connectors'
import { ConnectorsDirectory } from './connectors-directory'
import { $abandonedConnects } from './data/account-operations'
import { claimRouteLink } from './data/deep-link'
import { useHostedActions } from './data/hosted-actions'
import { accountsFor, joinBundledEntries, joinLocalServers } from './data/join'
import { invalidateConnectors } from './data/keys'
import { useRenameAccount, type WriteOutcome } from './data/mutations'
import { seedLocalServers, startConnectorPersistence, storeLocalServers } from './data/persist'
import { prefetchConnectorTools, usePrefetchConnectedTools } from './data/prefetch'
import { useHostedConnectors, usePluginServers } from './data/queries'
import { asConnectorError } from './data/rpc'
import {
  cardKey,
  deriveCards,
  EMPTY_CONNECTORS_FILTER,
  forgetAbandoned,
  hostedCardKey,
  localServerName
} from './derive'
import { DisconnectConfirm, type Disconnecting } from './disconnect-confirm'
import { HostedConnectorDialog, type PendingRename } from './hosted-dialog'
import { HostedNotice } from './hosted-notice'
import { LocalConnectorDialog } from './local-dialog'
import { RemoveServerConfirm } from './local-slots'
import { ConnectionsView } from './redesign/connections-view'
import { openToolsList, resetOpenedTools } from './tools-summary'
import type { AccountRow, ConnectorCardModel, ConnectorsFilter } from './types'

const toolsListKey = (card: ConnectorCardModel) => (card.residency === 'local' ? localServerName(card) : card.slug)

export interface ConnectorsTabProps {
  gateway: HermesGateway | null
  profile: ProfileScope
  agentControls?: boolean
  /** The agent whose connectors these are, where the page can show more than one agent's. */
  ownerLabel?: string
  agentLayout?: boolean
  /** The portal shell's redesigned Connections page rather than the classic directory. */
  redesignLayout?: boolean
  /** The redesigned page entered a category See-All or an app's Tools page. */
  onSubviewChange?: (inSubview: boolean) => void
}

export function ConnectorsTab({
  gateway,
  profile,
  agentControls = true,
  agentLayout = false,
  ownerLabel,
  redesignLayout = false,
  onSubviewChange
}: ConnectorsTabProps) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const copy = t.connectorsPage
  const agentCopy = useAgentCapabilityCopy()

  const hosted = useHostedConnectors(profile)
  const pluginServers = usePluginServers(profile)
  const mcp = useMcpServers({ gateway, pluginServers, profile })
  const abandoned = useStore($abandonedConnects)
  const freeTier = useStore($freeTierStatus)

  const [filter, setFilter] = useState<ConnectorsFilter>(EMPTY_CONNECTORS_FILTER)
  const [openKey, setOpenKey] = useState<null | string>(null)

  const hostedActions = useHostedActions(profile, hosted.accounts, {
    onStarted: card => setOpenKey(cardKey(card))
  })

  const { connectAccount, connector, remover, retry, startConnect, switcher, write } = hostedActions
  const renamer = useRenameAccount(profile)

  const [addOpen, setAddOpen] = useState(false)
  const [removeServer, setRemoveServer] = useState<null | ConnectorCardModel>(null)
  const [disconnecting, setDisconnecting] = useState<Disconnecting | null>(null)
  const [pendingRename, setPendingRename] = useState<null | PendingRename>(null)
  const renameOpened = useCallback(() => setPendingRename(null), [])
  const [installing, setInstalling] = useState<null | string>(null)

  const local = useMemo(
    () =>
      joinLocalServers({
        catalog: mcp.catalog,
        servers: mcp.servers,
        status: mcp.statuses,
        toolCounts: mcp.toolCounts,
        usage: mcp.usageByServer
      }),
    [mcp.catalog, mcp.servers, mcp.statuses, mcp.toolCounts, mcp.usageByServer]
  )

  const bundled = useMemo(() => joinBundledEntries(mcp.availableCatalog), [mcp.availableCatalog])

  const lastKnownServers = useMemo(() => seedLocalServers(profile), [profile])

  const servers = useMemo(
    () => [...(mcp.configLoading ? lastKnownServers : local), ...pluginServers],
    [lastKnownServers, local, mcp.configLoading, pluginServers]
  )

  useEffect(() => {
    if (!mcp.configLoading) {
      storeLocalServers(profile, local)
    }
  }, [local, mcp.configLoading, profile])

  const cards = useMemo(
    () =>
      deriveCards({
        bundled,
        hosted: forgetAbandoned(hosted.rows, new Set(abandoned)),
        local: servers,
        titles: hosted.titles
      }),
    [abandoned, bundled, hosted.rows, hosted.titles, servers]
  )

  useEffect(startConnectorPersistence, [])

  useEffect(() => {
    resetOpenedTools()
    $abandonedConnects.set([])
  }, [profile])

  usePrefetchConnectedTools(profile, cards)

  const openCard = useMemo(() => cards.find(card => cardKey(card) === openKey) ?? null, [cards, openKey])

  useYieldToSignIn(openCard !== null, setOpenKey)

  useOpenFromRoute(cards, profile, setOpenKey, setPendingRename)

  const bundledEntry = (card: ConnectorCardModel) =>
    mcp.availableCatalog.find(candidate => candidate.name === card.ways.local?.entryName) ?? null

  const startInstall = async (card: ConnectorCardModel, env: Record<string, string>) => {
    const entry = bundledEntry(card)

    if (!entry) {
      return
    }

    setInstalling(cardKey(card))

    try {
      await installBundledEntry(entry, env, profile)
      await mcp.onCatalogInstalled()
      setOpenKey(cardKey(card))
    } catch (error) {
      notifyError(error, t.settings.mcp.catalogInstallFailed(card.name))
    } finally {
      setInstalling(null)
    }
  }

  const runVerb = (card: ConnectorCardModel) => {
    if (!agentControls && card.verb === 'turnBackOn') {
      setOpenKey(cardKey(card))

      return
    }

    if (hostedActions.runHostedVerb(card)) {
      return
    }

    switch (card.verb) {
      case 'authenticate':
        void mcp.authenticate(localServerName(card))

        return

      case 'install':
        if (card.ways.local?.entryName && card.ways.local.needsEnv !== true) {
          void startInstall(card, {})

          return
        }

        break

      default:
        break
    }

    setOpenKey(cardKey(card))
  }

  const busySlug = hostedActions.busySlug
  const busyKey = installing ?? (busySlug === null ? null : hostedCardKey(busySlug))

  const loading = (hosted.phase === 'loading' || mcp.configLoading || mcp.catalogLoading) && cards.length === 0
  const notices = <HostedNotice hasGuest={freeTier?.has_guest === true} phase={hosted.phase} />

  const onServerToggle = agentControls
    ? (card: ConnectorCardModel, next: boolean) => {
        if (card.plugin === undefined) {
          void mcp.setServerEnabled(localServerName(card), next)
        }
      }
    : undefined

  const redesigned = redesignLayout && !agentLayout

  // The app-level disconnect speaks for every active account the summary names, one after another.
  const disconnectApp = async (card: ConnectorCardModel): Promise<WriteOutcome> => {
    const accounts = accountsFor(hosted.accounts, card.slug)

    if (accounts.length === 0) {
      return {
        error: asConnectorError(new Error(copy.page.disconnectNoAccount)),
        ok: false
      }
    }

    for (const account of accounts) {
      const outcome = await remover.disconnect(account.connection_id)

      if (!outcome.ok) {
        return outcome
      }
    }

    return { ok: true }
  }

  const { pathname, search } = useLocation()

  const openPluginSettings = useCallback(
    (plugin: string) => {
      const params = new URLSearchParams(search)
      params.set('tab', 'plugins')
      params.set('plugin', plugin)
      const { connectionId, profile: explicitProfile } = capabilityScoped(profile)

      if (explicitProfile) {
        params.set('agentProfile', explicitProfile)
      }

      if (connectionId) {
        params.set('connection', connectionId)
      }

      const targetPath = pathname === '/connections' ? '/capabilities' : pathname
      navigate({ pathname: targetPath, search: `?${params.toString()}` })
    },
    [navigate, pathname, profile, search]
  )

  return (
    <div
      className={
        agentLayout ? 'agent-capability-list' : 'capabilities-page flex h-full min-h-0 flex-col gap-3 pt-5 pb-2'
      }
    >
      {agentLayout ? (
        <>
          <AgentCapabilityBanner
            action={
              <Button onClick={() => navigate('/capabilities?tab=connectors')} variant="outline">
                {agentCopy.connectors.browse}
              </Button>
            }
            description={agentCopy.connectors.bannerBody}
            title={agentCopy.connectors.bannerTitle}
          />
          <AgentConnectors
            addDisabled={mcp.profilePending}
            busyKey={busyKey}
            cards={cards}
            filter={filter}
            hostedFailed={hosted.phase === 'failed'}
            loading={loading}
            notices={notices}
            onAddServer={() => setAddOpen(true)}
            onFilterChange={setFilter}
            onOpen={card => setOpenKey(cardKey(card))}
            onPrefetch={card => prefetchConnectorTools(profile, card)}
            onRetryHosted={hosted.refetch}
            onServerToggle={onServerToggle}
            onVerb={runVerb}
            selectedKey={openKey}
          />
        </>
      ) : redesigned ? (
        <ConnectionsView
          addDisabled={mcp.profilePending}
          agentControls={agentControls}
          busyKey={busyKey}
          cards={cards}
          controller={mcp}
          hosted={hosted}
          hostedFailed={hosted.phase === 'failed'}
          installFieldsFor={card => bundledEntry(card)?.required_env}
          installingKey={installing}
          loading={loading}
          notices={notices}
          onAddServer={() => setAddOpen(true)}
          onCloseCard={() => setOpenKey(null)}
          onConnect={(card, alias) =>
            connectAccount(card, false, alias === undefined ? undefined : { alias })
          }
          onDisconnectApp={disconnectApp}
          onGiveUp={opId => void write(connector.giveUp(opId))}
          onInstall={(card, env) => void startInstall(card, env)}
          onOpenCard={card => setOpenKey(cardKey(card))}
          onOpenPlugins={openPluginSettings}
          onPrefetch={card => prefetchConnectorTools(profile, card)}
          onReconnect={(card, account) => void startConnect(card, true, account)}
          onRemoveAccount={(_, account) => remover.disconnect(account.connection_id)}
          onRemoveLocalServer={setRemoveServer}
          onRenameAccount={renamer.rename}
          onRenameOpened={renameOpened}
          onRetryHosted={hosted.refetch}
          onStopWaiting={card => {
            void hostedActions.runHostedVerb({ ...card, verb: 'stopWaiting' })
          }}
          onSubviewChange={onSubviewChange}
          onToggleForMe={(card, next) => void write(switcher.setEnabled(card.slug, next))}
          onVerb={runVerb}
          openCard={openCard}
          pendingRename={pendingRename}
          profile={profile}
          togglePendingKey={switcher.pending}
        />
      ) : (
        <ConnectorsDirectory
          addYourOwn={
            <Button disabled={mcp.profilePending} onClick={() => setAddOpen(true)} size="xs" variant="outline">
              {copy.add.action}
            </Button>
          }
          busyKey={busyKey}
          cards={cards}
          filter={filter}
          hostedFailed={hosted.phase === 'failed'}
          loading={loading}
          notices={notices}
          onFilterChange={setFilter}
          onOpen={card => setOpenKey(cardKey(card))}
          onPrefetch={card => prefetchConnectorTools(profile, card)}
          onRetryHosted={hosted.refetch}
          onServerToggle={onServerToggle}
          onVerb={runVerb}
          owner={ownerLabel ? t.skills.plugins.halfAgentIn(ownerLabel) : undefined}
          selectedKey={openKey}
        />
      )}

      {!redesigned && openCard && openCard.ways.hosted === null ? (
        <LocalConnectorDialog
          agentControls={agentControls}
          card={openCard}
          controller={mcp}
          installFields={bundledEntry(openCard)?.required_env}
          installing={installing === cardKey(openCard)}
          onClose={() => setOpenKey(null)}
          onConnect={() => void startConnect(openCard, false)}
          onInstall={env => void startInstall(openCard, env)}
          onReconnect={() => void startConnect(openCard, true)}
          onRemoveServer={() => setRemoveServer(openCard)}
          profile={profile}
        />
      ) : null}

      {!redesigned && openCard?.ways.hosted ? (
        <HostedConnectorDialog
          accountActions={{
            add: async alias => {
              const outcome = await connectAccount(openCard, false, { alias })

              return outcome.ok ? { ok: true } : outcome
            },
            pendingRename,
            reconnect: (account: AccountRow) => void startConnect(openCard, true, account),
            reconnecting: connector.pending === openCard.slug,
            retry: operation => retry(openCard, operation),
            remove: (account: AccountRow) => setDisconnecting({ account, card: openCard }),
            rename: renamer.rename,
            renameOpened
          }}
          agentControls={agentControls}
          card={openCard}
          controller={mcp}
          hosted={hosted}
          installFields={bundledEntry(openCard)?.required_env}
          installing={installing === cardKey(openCard)}
          onClose={() => {
            setOpenKey(null)
            setPendingRename(null)
          }}
          onConnect={() => void startConnect(openCard, false)}
          onDisconnect={() => setDisconnecting({ card: openCard })}
          onGiveUp={opId => void write(connector.giveUp(opId))}
          onInstall={env => void startInstall(openCard, env)}
          onReconnect={() => void startConnect(openCard, true)}
          onRemoveServer={() => setRemoveServer(openCard)}
          onToggleForMe={agentControls ? next => void write(switcher.setEnabled(openCard.slug, next)) : undefined}
          onVerb={() => runVerb(openCard)}
          profile={profile}
          togglePending={switcher.pending === openCard.slug}
        />
      ) : null}

      <AddServerDialog controller={mcp} onOpenChange={setAddOpen} open={addOpen} profile={profile} />

      <RemoveServerConfirm
        card={removeServer}
        controller={mcp}
        onClose={() => setRemoveServer(null)}
        onRemoved={() => setOpenKey(null)}
      />

      {redesigned ? null : (
        <DisconnectConfirm
          accounts={hosted.accounts}
          disconnect={remover.disconnect}
          onClose={() => setDisconnecting(null)}
          onDisconnected={() => setOpenKey(null)}
          target={disconnecting}
        />
      )}
    </div>
  )
}

/** An open app window holds the sign-in offer back, and closes when a sign-in starts, so the two
 *  never stack. The window's state is stale after a sign-in anyway. */
export function useYieldToSignIn(open: boolean, setOpenKey: (key: null) => void): void {
  useEffect(() => {
    if (!open) {
      return
    }

    $openAppWindows.set($openAppWindows.get() + 1)

    const stop = $freeTierSignIn.subscribe(state => {
      if (state.status !== 'closed') {
        setOpenKey(null)
      }
    })

    return () => {
      stop()
      $openAppWindows.set($openAppWindows.get() - 1)
    }
  }, [open, setOpenKey])
}

function useOpenFromRoute(
  cards: readonly ConnectorCardModel[],
  scope: ProfileScope,
  open: (key: string) => void,
  rename: (target: PendingRename) => void
): void {
  const { hash, key: locationKey, pathname, search } = useLocation()
  const navigate = useNavigate()

  useEffect(() => {
    const params = new URLSearchParams(search)
    const server = params.get('server')
    const slug = params.get('connector')

    if (!server && !slug) {
      return
    }

    const target = server
      ? cards.find(card => card.residency === 'local' && card.slug === server)
      : cards.find(card => card.slug === slug)

    // A tab for another profile leaves the link to the page once it takes the link's scope, and of two
    // mounted pages (one docked) only one acts on it.
    if (!target || !claimRouteLink(locationKey, params, scope)) {
      return
    }

    if (params.get('tool')) {
      openToolsList(toolsListKey(target))
    }

    const connectionId = params.get('rename')

    if (connectionId) {
      // The cached list can predate an account connected since; the editor decides on a fresh read.
      invalidateConnectors(scope, 'accounts')
      rename({ connectionId, slug: target.slug })
    }

    open(cardKey(target))
    params.delete('server')
    params.delete('connector')
    params.delete('tool')
    params.delete('rename')
    params.delete('profile')
    params.delete('connection')

    const query = params.toString()
    navigate({ hash, pathname, search: query ? `?${query}` : '' }, { replace: true })
  }, [cards, hash, locationKey, navigate, open, pathname, rename, scope, search])
}
