import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { profileScopeKey } from '@/api/client'
import { runInTerminal, terminalReaches } from '@/app/right-sidebar/terminal/run-in-terminal'
import { DiscardChangesDialog } from '@/components/chat/discard-changes'
import {
  FEATURED_ID,
  FeaturedProviderRow,
  FireworksProviderRow,
  LocalModelsProviderRow,
  OpenRouterProviderRow,
  ProviderRow,
  providerTitle,
  sortProviders
} from '@/components/onboarding'
import { connectedAccountEmail, providerSignedIn } from '@/components/onboarding/providers'
import { Button } from '@/components/ui/button'
import { RowButton } from '@/components/ui/row-button'
import { SearchField } from '@/components/ui/search-field'
import { Tip } from '@/components/ui/tooltip'
import { disconnectOAuthProvider, listOAuthProviders, type ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import {
  handleExternalAnchorAuxClick,
  handleExternalAnchorClick,
  hasExternalOpener,
  openExternalLink
} from '@/lib/external-open'
import { Check, ChevronDown, ChevronRight, KeyRound, Loader2, Terminal, Trash2 } from '@/lib/icons'
import { queryClient } from '@/lib/query-client'
import { normalize } from '@/lib/text'
import { cn } from '@/lib/utils'
import { confirm } from '@/store/confirm'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { activeGatewayConnectionId } from '@/store/gateway'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { notify, notifyError } from '@/store/notifications'
import { $desktopOnboarding, startManualLocalEndpoint, startManualProviderOAuth } from '@/store/onboarding'
import { requestRoute } from '@/store/recovery-requests'
import { $settingsRequestProfile, setSettingsScope } from '@/store/settings-scope'
import { usePortalShell } from '@/store/shell-variant'
import type { EnvVarInfo, OAuthProvider } from '@/types/hermes'

import { CliLoginAccounts } from './cli-login-accounts'
import { isKeyVar, type KeyRowProps, ProviderKeyRows } from './credential-key-ui'
import { CustomEndpointsSettings } from './custom-endpoints-settings'
import { SettingsCategoryHeading, useEnvCredentials } from './env-credentials'
import { providerGroup, providerMeta } from './helpers'
import { LocalModelsSettings } from './local-models-settings'
import { SettingsContent, SettingsSkeleton } from './primitives'
import {
  SettingsProfileScope,
  settingsScopeProfile,
  SettingsTargetNote,
  useCredentialScope,
  useSettingsOwner,
  useSettingsRequestScope
} from './profile-scope'
import { pinnedProviderSettingsRoute } from './provider-settings-route'
import {
  SettingsAddRow,
  SettingsCard,
  SettingsCardSkeleton,
  SettingsEmptyRow,
  SettingsGroup,
  SettingsOverview
} from './settings-card'
import { useSettingsPagesCopy } from './settings-pages-copy'
import { SettingsSubviewTabs } from './settings-subview-tabs'
import { hasUnsavedProviderEdits } from './unsaved-provider-edits'
import { openEnclosingDisclosures, useDeepLinkHighlight } from './use-deep-link-highlight'

type RemoveMode = 'disconnect' | 'sign_out'

/** The machine whose providers this page edits: an embedded agent page's owner, else the active
 *  gateway. A disconnect command runs in a terminal on that machine and nowhere else. */
function useSettingsMachine(): { connectionId: string; profile: null | string | undefined } {
  const scope = useSettingsRequestScope(useStore($settingsRequestProfile))
  const owned = typeof scope === 'object' && scope ? scope.connectionId : undefined

  return {
    connectionId: owned || activeGatewayConnectionId() || LOCAL_CONNECTION_ID,
    profile: settingsScopeProfile(scope)
  }
}

// The embedded terminal (and thus the "run disconnect command" path) exists only in the Electron
// desktop shell, and only for a machine it can open a shell on.
function useCanRunInTerminal(): boolean {
  const machine = useSettingsMachine()
  const registry = useStore($connectionsRegistry)

  return typeof window !== 'undefined' && terminalReaches(machine.connectionId, machine.profile, registry)
}

// Parallel group headers ("Connected", "Other providers") so the expanded list
// reads as its own section instead of bleeding into the connected group.
function GroupLabel({ children }: { children: ReactNode }) {
  return (
    <p className="mt-3 px-0.5 text-[length:var(--conversation-caption-font-size)] font-medium text-(--ui-text-tertiary)">
      {children}
    </p>
  )
}

// Sub-views surfaced as a sidebar subnav: account sign-in vs raw API keys.
export const PROVIDER_VIEWS = ['accounts', 'keys', 'custom-endpoints', 'local'] as const

export type ProviderView = (typeof PROVIDER_VIEWS)[number]

/** Views with their own pane: never the API-keys fallback when OAuth returns nothing. */
const OWN_PANE_VIEW: Partial<Record<ProviderView, true>> = { 'custom-endpoints': true, local: true }

// Group the env catalog by provider — one ListRow per vendor plus optional
// advanced overrides (base URL, region, etc.). Groups without a key field are
// skipped.
//
// Grouping key precedence:
//   1. Backend `provider_label` / `provider` (from the unified provider catalog
//      in hermes_cli/provider_catalog.py) — the SAME provider identity
//      `hermes model` uses. This is authoritative: a provider tagged by the
//      backend always renders a card, even with no PROVIDER_GROUPS row.
//   2. Desktop prefix match (`providerGroup`) — legacy fallback for provider
//      env vars that predate the backend tagging.
// Only entries that resolve to neither (the "Other" bucket) are skipped.
const providerKeyElementId = (name: string) => `provider-key-${name.replace(/\W+/g, '-')}`

/** Presentation overlay (priority, blurb, docs) for a provider key group. When a plugin renames
 *  a provider, inherit priority/fallback copy from the env-key prefix group while keeping the
 *  backend/plugin's own description and docs URL. */
function resolveKeyGroupMeta(name: string, primary: [string, EnvVarInfo]) {
  const exactMeta = providerMeta(name)
  const prefixMeta = exactMeta ? undefined : providerMeta(providerGroup(primary[0]))

  return {
    description: exactMeta?.description ?? (primary[1].description || prefixMeta?.description),
    docsUrl: exactMeta?.docsUrl ?? (primary[1].url || prefixMeta?.docsUrl || undefined),
    priority: exactMeta?.priority ?? prefixMeta?.priority ?? 99
  }
}

function buildProviderKeyGroups(vars: Record<string, EnvVarInfo>): ProviderKeyGroup[] {
  const buckets = new Map<string, [string, EnvVarInfo][]>()

  for (const [key, info] of Object.entries(vars)) {
    if (info.category !== 'provider') {
      continue
    }

    // A shared credential (for example DASHSCOPE_API_KEY) can belong to more
    // than one built-in route. Expand its provider profiles into card-scoped
    // rows while keeping the same env-var key for save/remove operations.
    const scopedInfos = info.provider_profiles?.length
      ? info.provider_profiles.map(profile => ({
          ...info,
          description: profile.description || info.description,
          provider: profile.provider,
          provider_label: profile.provider_label,
          provider_primary: profile.primary,
          url: profile.url ?? info.url
        }))
      : [info]

    for (const scopedInfo of scopedInfos) {
      // Prefer the backend-supplied provider label/id so the Keys tab groups by
      // the same identity the CLI picker uses; fall back to the prefix guess.
      const name = scopedInfo.provider_label?.trim() || scopedInfo.provider?.trim() || providerGroup(key)

      if (name === 'Other') {
        continue
      }

      buckets.set(name, [...(buckets.get(name) ?? []), [key, scopedInfo]])
    }
  }

  const groups: ProviderKeyGroup[] = []

  for (const [name, entries] of buckets) {
    const primary =
      entries.find(([k, i]) => i.provider_primary && isKeyVar(k, i)) ??
      entries.find(([k, i]) => !i.advanced && isKeyVar(k, i)) ??
      entries.find(([k, i]) => isKeyVar(k, i))

    if (!primary) {
      continue
    }

    const { description, docsUrl, priority } = resolveKeyGroupMeta(name, primary)

    groups.push({
      // Advanced = the provider's non-key knobs (base URL, region, deployment).
      // Skip redundant alias key vars (e.g. ANTHROPIC_TOKEN vs ANTHROPIC_API_KEY)
      // so we never render a second "Paste key" input — unless one is already
      // set, in which case keep it visible so it stays clearable.
      advanced: entries
        .filter(([k, i]) => k !== primary[0] && (!isKeyVar(k, i) || i.is_set))
        .sort(([a], [b]) => a.localeCompare(b)),
      allKeys: entries.map(([k]) => k),
      description,
      docsUrl,
      hasAnySet: entries.some(([, i]) => i.is_set),
      name,
      primary,
      priority
    })
  }

  return groups.sort((a, b) => a.priority - b.priority || a.name.localeCompare(b.name))
}

// Deliberately a near-1:1 replica of the first-run onboarding picker
// (`Picker` in desktop-onboarding-overlay): same recommended card, same
// always-visible Local models row, same provider rows, same "Other
// providers" disclosure (Fireworks and OpenRouter quick-key rows live
// inside it on both surfaces), and the same bottom-right "I have an API
// key" affordance. The leaf cards are the exact shared components, so
// the two surfaces stay visually identical. Selecting a provider hands
// off to the shared onboarding overlay, which runs that provider's real
// sign-in flow; the key affordances open the API-key catalog below.
interface PortalOAuthPickerProps {
  collapsible: boolean
  connected: OAuthProvider[]
  disconnecting: null | string
  /** The caller already renders the group heading (Agent Settings' Accounts section). */
  embedded?: boolean
  expiredRows: ReactNode
  featured: null | OAuthProvider
  onOpenKeys: (envKey?: string) => void
  onRemove: (provider: OAuthProvider, mode?: RemoveMode) => void
  onTerminalDisconnect: (provider: OAuthProvider) => void
  onWantApiKey: (envKey?: string) => void
  onWantLocalModels: () => void
  others: OAuthProvider[]
  profile?: ProfileScope
  setShowAll: (update: (showAll: boolean) => boolean) => void
  showAll: boolean
  showOthers: boolean
}

/** The redesign's Accounts view (895:21016): the onboarding rows on the one card. */
function PortalOAuthPicker({
  collapsible,
  connected,
  disconnecting,
  embedded = false,
  expiredRows,
  featured,
  onOpenKeys,
  onRemove,
  onTerminalDisconnect,
  onWantApiKey,
  onWantLocalModels,
  others,
  profile,
  setShowAll,
  showAll,
  showOthers
}: PortalOAuthPickerProps) {
  const { t } = useI18n()
  const p = t.settings.providers
  const select = (provider: OAuthProvider) => {
    if (provider.flow === 'api_key') {
      onWantApiKey(provider.env_key)

      return
    }

    startManualProviderOAuth(provider.id, profile)
  }

  const card = (
    <SettingsCard className="portal-provider-list">
      {featured && (
        <div className="portal-provider-row">
          <FeaturedProviderRow onSelect={select} provider={featured} />
        </div>
      )}
      {$localModelsEnabled.get() && (
        <div className="portal-provider-row">
          <LocalModelsProviderRow onClick={onWantLocalModels} />
        </div>
      )}
      {expiredRows}
      {connected.length > 0 && (
        <div className="portal-provider-row portal-provider-row-label">
          <span>{p.connected}</span>
        </div>
      )}
      {connected.map(provider => (
        <div className="portal-provider-row" key={provider.id}>
          <ConnectedProviderRow
            disconnecting={disconnecting === provider.id}
            onOpenKeys={onOpenKeys}
            onRemove={onRemove}
            onSelect={select}
            onTerminalDisconnect={onTerminalDisconnect}
            profile={profile}
            provider={provider}
          />
        </div>
      ))}
      {showOthers && (
        <>
          {connected.length > 0 && (
            <div className="portal-provider-row portal-provider-row-label">
              <span>{p.otherProviders}</span>
            </div>
          )}
          {others.map(provider => (
            <div className="portal-provider-row" key={provider.id}>
              <OtherProviderRow onSelect={select} profile={profile} provider={provider} />
            </div>
          ))}
          <div className="portal-provider-row">
            <FireworksProviderRow onClick={() => onWantApiKey('FIREWORKS_API_KEY')} />
          </div>
          <div className="portal-provider-row">
            <OpenRouterProviderRow onClick={() => onWantApiKey('OPENROUTER_API_KEY')} />
          </div>
        </>
      )}
      {collapsible && (
        <div className="portal-provider-row portal-provider-row-action">
          <Button
            className="py-1 text-[length:var(--conversation-caption-font-size)]"
            onClick={() => setShowAll(value => !value)}
            size="inline"
            type="button"
            variant="text"
          >
            {showAll ? p.collapse : connected.length > 0 ? p.connectAnother : p.otherProviders}
            <ChevronDown className={cn('size-3.5 transition', showAll && 'rotate-180')} />
          </Button>
        </div>
      )}
    </SettingsCard>
  )

  if (embedded) {
    return card
  }

  return (
    <SettingsGroup
      description={p.intro}
      meta={
        <Button onClick={() => onWantApiKey()} size="inline" type="button" variant="textStrong">
          {p.haveApiKey}
        </Button>
      }
      title={p.connectAccount}
    >
      {card}
    </SettingsGroup>
  )
}

function OAuthPicker({
  disconnecting,
  embedded = false,
  onCheckAgain,
  onOpenKeys,
  onRemove,
  onTerminalDisconnect,
  onWantApiKey,
  onWantLocalModels,
  providers,
  profile
}: {
  disconnecting: null | string
  embedded?: boolean
  onCheckAgain: () => Promise<void>
  onOpenKeys: (envKey?: string) => void
  onRemove: (provider: OAuthProvider, mode?: RemoveMode) => void
  onTerminalDisconnect: (provider: OAuthProvider) => void
  onWantApiKey: (envKey?: string) => void
  onWantLocalModels: () => void
  providers: OAuthProvider[]
  profile?: ProfileScope
}) {
  const { t } = useI18n()
  const p = t.settings.providers
  const redesign = usePortalShell()
  const [showAll, setShowAll] = useState(false)
  const ordered = useMemo(() => sortProviders(providers), [providers])

  if (ordered.length === 0) {
    return null
  }

  const select = (p: OAuthProvider) => {
    if (p.flow === 'api_key') {
      onWantApiKey(p.env_key)

      return
    }

    startManualProviderOAuth(p.id, profile)
  }

  // The free tier holds a token but no account: it is never "connected"; the featured Nous row
  // names it (Nous · free tier) and offers the sign-in that keeps its connectors.
  const isConnected = providerSignedIn
  // A known expired account needs a visible recovery, never a Connected badge or a hidden first sign-in.
  const expiredRows = ordered.filter(p => p.status?.expired === true).map(provider => (
    <ExpiredAccountRow key={provider.id} onSelect={select} provider={provider} />
  ))
  // A failed check says nothing about the login, so it is never listed as signed out.
  const uncheckedRows = ordered.filter(p => p.status?.check_failed === true).map(provider => (
    <UncheckedAccountRow key={provider.id} onCheck={onCheckAgain} provider={provider} />
  ))
  const active = ordered.filter(p => p.status?.expired !== true && p.status?.check_failed !== true)
  const featured = active.find(p => p.id === FEATURED_ID && !isConnected(p)) ?? null
  const rest = featured ? active.filter(p => p.id !== FEATURED_ID) : active
  // Keep connected accounts grouped and always visible; only the unconnected
  // providers hide behind the disclosure, so the page leads with what's set up.
  // Both lists preserve `sortProviders` order (curated priority, then name).
  const connected = rest.filter(isConnected)
  const others = rest.filter(p => !isConnected(p))
  const collapsible = others.length > 0
  const showOthers = !collapsible || showAll

  if (redesign) {
    return (
      <PortalOAuthPicker
        collapsible={collapsible}
        connected={connected}
        disconnecting={disconnecting}
        embedded={embedded}
        expiredRows={[...expiredRows, ...uncheckedRows]}
        featured={featured}
        onOpenKeys={onOpenKeys}
        onRemove={onRemove}
        onTerminalDisconnect={onTerminalDisconnect}
        onWantApiKey={onWantApiKey}
        onWantLocalModels={onWantLocalModels}
        others={others}
        profile={profile}
        setShowAll={setShowAll}
        showAll={showAll}
        showOthers={showOthers}
      />
    )
  }

  return (
    <section className="mb-5 grid gap-2">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3">
        <SettingsCategoryHeading icon={KeyRound} title={p.connectAccount} />
        <Button
          className="text-[length:var(--conversation-caption-font-size)]"
          onClick={() => onWantApiKey()}
          size="inline"
          type="button"
          variant="textStrong"
        >
          {p.haveApiKey}
        </Button>
      </div>
      <p className="-mt-2 mb-1 text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-tertiary)">
        {p.intro}
      </p>
      {featured && <FeaturedProviderRow onSelect={select} provider={featured} />}
      {/* Slot #2 — the no-account path, matching onboarding. Behind the
          --local launch flag like every local-models surface. */}
      {$localModelsEnabled.get() && <LocalModelsProviderRow onClick={onWantLocalModels} />}
      {expiredRows}
      {uncheckedRows}
      {connected.length > 0 && (
        <>
          <GroupLabel>{p.connected}</GroupLabel>
          {connected.map(p => (
            <ConnectedProviderRow
              disconnecting={disconnecting === p.id}
              key={p.id}
              onOpenKeys={onOpenKeys}
              onRemove={onRemove}
              onSelect={select}
              onTerminalDisconnect={onTerminalDisconnect}
              profile={profile}
              provider={p}
            />
          ))}
        </>
      )}
      {showOthers && (
        <>
          {connected.length > 0 && <GroupLabel>{p.otherProviders}</GroupLabel>}
          {others.map(p => (
            <OtherProviderRow key={p.id} onSelect={select} profile={profile} provider={p} />
          ))}
          <FireworksProviderRow onClick={() => onWantApiKey('FIREWORKS_API_KEY')} />
          <OpenRouterProviderRow onClick={() => onWantApiKey('OPENROUTER_API_KEY')} />
        </>
      )}
      {collapsible && (
        <Button
          className="py-1 text-[length:var(--conversation-caption-font-size)]"
          onClick={() => setShowAll(v => !v)}
          size="inline"
          type="button"
          variant="text"
        >
          {showAll ? p.collapse : connected.length > 0 ? p.connectAnother : p.otherProviders}
          <ChevronDown className={cn('size-3.5 transition', showAll && 'rotate-180')} />
        </Button>
      )}
    </section>
  )
}

function UncheckedAccountRow({ onCheck, provider }: { onCheck: () => Promise<void>; provider: OAuthProvider }) {
  const { t } = useI18n()
  const redesign = usePortalShell()
  const [checking, setChecking] = useState(false)

  const check = () => {
    setChecking(true)
    void onCheck()
      .catch(error => notifyError(error, t.settings.providers.signInCheckFailed))
      .finally(() => setChecking(false))
  }

  return (
    <div className={redesign ? 'portal-provider-row' : 'px-3'}>
      <div className="flex flex-wrap items-center justify-between gap-3 py-2.5">
        <div className="min-w-0">
          <div className="text-[length:var(--conversation-text-font-size)] font-semibold">{providerTitle(provider)}</div>
          <p className="mt-1 text-xs font-medium text-ds-warning">{t.settings.providers.signInCheckFailed}</p>
          {provider.status.error && (
            <p className="mt-1 text-xs leading-5 wrap-anywhere text-muted-foreground">{provider.status.error}</p>
          )}
        </div>
        <Button disabled={checking} onClick={check} size="sm" type="button" variant="outline">
          {t.common.retry}
        </Button>
      </div>
    </div>
  )
}

function ExpiredAccountRow({ onSelect, provider }: { onSelect: (provider: OAuthProvider) => void; provider: OAuthProvider }) {
  const { t } = useI18n()
  const email = connectedAccountEmail(provider)
  const redesign = usePortalShell()

  return (
    <div className={redesign ? 'portal-provider-row' : 'px-3'}>
      <div className="flex flex-wrap items-center justify-between gap-3 py-2.5">
        <div className="min-w-0">
          <div className="text-[length:var(--conversation-text-font-size)] font-semibold">{provider.name}</div>
          <p className="mt-1 text-xs font-medium">
            <span className="text-ds-warning">{t.shell.modelMenu.sessionExpired}</span>
            {email && <span className="ms-2 wrap-anywhere">{email}</span>}
          </p>
          {provider.subtitle && <p className="mt-1 text-xs leading-5 text-muted-foreground">{provider.subtitle}</p>}
          {provider.plan_notice && <p className="text-xs leading-5 text-muted-foreground">{provider.plan_notice}</p>}
        </div>
        <Button onClick={() => onSelect(provider)} size="sm" type="button" variant="outline">
          {provider.sign_in_label || t.shell.modelMenu.poolUnavailable}
        </Button>
      </div>
    </div>
  )
}

/** A provider not connected here. A CLI provider that pools accounts still lists the ones it holds (all signed
 *  out, say), so each keeps its Sign in again and Remove. */
function OtherProviderRow({
  onSelect,
  profile,
  provider
}: {
  onSelect: (provider: OAuthProvider) => void
  profile?: ProfileScope
  provider: OAuthProvider
}) {
  const redesign = usePortalShell()

  if (!provider.cli_login?.accounts) {
    return <ProviderRow onSelect={onSelect} provider={provider} />
  }

  return (
    <div>
      <ProviderRow onSelect={onSelect} provider={provider} />
      <div className={cn(!redesign && 'px-3')}>
        <CliLoginAccounts hideWhenEmpty profile={profile} provider={provider} />
      </div>
    </div>
  )
}

function ProviderAccountFooter({
  canDisconnect,
  disconnecting,
  onRemove,
  provider
}: {
  canDisconnect: boolean
  disconnecting: boolean
  onRemove: (provider: OAuthProvider, mode?: RemoveMode) => void
  provider: OAuthProvider
}) {
  const { t } = useI18n()
  const copy = t.settings.providers
  const redesign = usePortalShell()
  const split = canDisconnect && Boolean(provider.split_sign_out)
  const links = provider.links?.filter(link => link.url && link.label) ?? []

  if (!split && links.length === 0) {
    return null
  }

  return (
    <div
      className={cn(
        'flex flex-wrap items-center gap-x-3 gap-y-1.5 pb-2.5 text-[0.68rem] leading-4 text-muted-foreground/80',
        !redesign && 'px-3'
      )}
    >
      {split ? (
        <>
          <Button
            className="text-[0.68rem] leading-4"
            disabled={disconnecting}
            onClick={() => onRemove(provider, 'sign_out')}
            size="inline"
            type="button"
            variant="text"
          >
            {provider.sign_out_label || copy.signOutLocal}
          </Button>
          <Button
            className="text-[0.68rem] leading-4 text-destructive hover:text-destructive/80"
            disabled={disconnecting}
            onClick={() => onRemove(provider, 'disconnect')}
            size="inline"
            type="button"
            variant="text"
          >
            {provider.disconnect_label || copy.disconnectAccount}
          </Button>
        </>
      ) : null}
      {links.map(link => (
        <a
          className="underline underline-offset-2 hover:text-foreground"
          href={link.url}
          key={link.url}
          onAuxClick={event => handleExternalAnchorAuxClick(event, link.url)}
          onClick={event => handleExternalAnchorClick(event, link.url)}
          rel="noopener noreferrer"
          target="_blank"
        >
          {link.label}
        </a>
      ))}
    </div>
  )
}

/** Whether the backend's `_oauth_provider_disconnect_hint` lands on its inherited rung. That ladder
 *  names an external-flow login (the `anthropic` card aside) or an env-var key first, so a row can
 *  read as inherited and still carry a different, correct hint the row must keep. */
function readsAsInheritedLogin(provider: OAuthProvider): boolean {
  if (provider.flow === 'external' && provider.id !== 'anthropic') {
    return false
  }

  if (provider.status?.source === 'env_var') {
    return false
  }

  return Boolean(provider.status?.inherited)
}

/** The sign-in that gives the current profile a login of its own, worded as the backend's
 *  inherited-login hint words it; the row keeps the command and says the rest in the UI language. */
const inheritedLoginCommand = (providerId: string) => `hermes -p <profile> auth add ${providerId}`

/** What a connected provider row shows and does, from what the backend says it supports. */
function connectedRowModel(
  provider: OAuthProvider,
  canRunInTerminal: boolean,
  copy: ReturnType<typeof useI18n>['t']['settings']['providers'],
  onboarding: ReturnType<typeof useI18n>['t']['onboarding'],
  title: string
) {
  // A CLI the app signs in itself opens the sign-in card, not a terminal.
  const Trail = provider.flow === 'external' && !provider.cli_login ? Terminal : ChevronRight
  // Hermes can clear this provider's creds via the API — except a login the default profile owns
  // (never deleted from here whatever the backend says) or API-key flows managed on Keys.
  const canDisconnect =
    (provider.disconnectable ?? (provider.flow !== 'external' && provider.flow !== 'api_key')) &&
    !provider.status?.inherited
  // External (CLI-managed) provider Hermes can't clear via the API, but ships a
  // command we can run in the embedded terminal (Electron shell only).
  const terminalDisconnect = !canDisconnect && Boolean(provider.disconnect_command) && canRunInTerminal
  // An API-key-configured account is managed on the Keys page.
  const keyConfigured = provider.status?.source === 'env_var' || provider.flow === 'api_key'
  // A login the default profile owns is named by the backend as English prose; the row says it in
  // the UI language instead. Otherwise the backend's own hint, then a static one when it sends none.
  const inheritedHint = readsAsInheritedLogin(provider)
    ? copy.removeInherited(title, inheritedLoginCommand(provider.id))
    : null
  const hint =
    inheritedHint ||
    provider.disconnect_hint?.trim() ||
    (provider.flow === 'external' ? copy.removeExternalGeneric(title) : copy.removeKeyManaged(title))
  // The accounts list below carries its own Remove; "remove it there" would contradict it.
  const showHint = !canDisconnect && !terminalDisconnect && !provider.cli_login?.accounts
  const subtitle =
    provider.subtitle ||
    provider.description ||
    (provider.cli_login ? onboarding.cliSignIn.rowSubtitle : onboarding.flowSubtitles[provider.flow])

  return { canDisconnect, hint, inherited: inheritedHint !== null, keyConfigured, showHint, subtitle, terminalDisconnect, Trail }
}

/** Shows the default profile's accounts, on the machine this page is for. A key or endpoint typed on this page and
 *  not saved goes with the page, so that asks first. */
function OpenDefaultProfileAccounts() {
  const { t } = useI18n()
  const owner = useSettingsOwner()
  const [asking, setAsking] = useState(false)

  const open = () =>
    owner ? requestRoute(pinnedProviderSettingsRoute({ ...owner, profile: 'default' })) : setSettingsScope('default')

  return (
    <>
      <Button
        className="text-[0.68rem] leading-4"
        onClick={() => (hasUnsavedProviderEdits() ? setAsking(true) : open())}
        size="inline"
        type="button"
        variant="textStrong"
      >
        {t.settings.providers.openDefaultProfile}
      </Button>
      <DiscardChangesDialog
        label={t.settings.nav.providers}
        onClose={() => setAsking(false)}
        onDiscard={open}
        open={asking}
      />
    </>
  )
}

function ConnectedProviderRow({
  disconnecting,
  onOpenKeys,
  onRemove,
  onSelect,
  onTerminalDisconnect,
  profile,
  provider
}: {
  disconnecting: boolean
  onOpenKeys: (envKey?: string) => void
  onRemove: (provider: OAuthProvider, mode?: RemoveMode) => void
  onSelect: (provider: OAuthProvider) => void
  onTerminalDisconnect: (provider: OAuthProvider) => void
  profile?: ProfileScope
  provider: OAuthProvider
}) {
  const { t } = useI18n()
  const copy = t.settings.providers
  const title = providerTitle(provider)
  const canRunInTerminal = useCanRunInTerminal()
  const connectedEmail = connectedAccountEmail(provider)
  const { canDisconnect, hint, inherited, keyConfigured, showHint, subtitle, terminalDisconnect, Trail } =
    connectedRowModel(provider, canRunInTerminal, copy, t.onboarding, title)

  const open = () => {
    if (terminalDisconnect) {
      onTerminalDisconnect(provider)

      return
    }

    if (keyConfigured) {
      onOpenKeys(provider.env_key)

      return
    }

    onSelect(provider)
  }
  const openLabel = keyConfigured ? `${t.settings.nav.providerApiKeys} ${title}` : `${copy.connectAccount} ${title}`
  // In the redesign the row is a row of the Accounts card: a full-bleed hover band on the card's
  // text edge, not a rounded, self-padded box inset inside the borderless card.
  const redesign = usePortalShell()

  return (
    <div
      className={cn(
        'group transition-colors',
        redesign ? 'portal-row-bleed-hover' : 'rounded-[6px] hover:bg-(--ui-control-hover-background)'
      )}
    >
      <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-1">
        <RowButton className={cn('min-w-0 text-left', redesign ? 'px-0 py-2.5' : 'px-3 py-2.5')} onClick={open}>
          <div className="flex min-w-0 items-center gap-2">
            <span className="truncate text-[length:var(--conversation-text-font-size)] font-semibold">{title}</span>
            <span className="inline-flex shrink-0 items-center gap-1 bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary">
              <Check className="size-3" />
              {copy.connected}
            </span>
          </div>
          {connectedEmail ? (
            <p className="mt-0.5 truncate text-xs font-medium text-foreground/85">{connectedEmail}</p>
          ) : null}
          <p className="mt-1 text-xs leading-5 text-muted-foreground">{subtitle}</p>
          {showHint && <p className="mt-0.5 text-[0.68rem] leading-5 text-muted-foreground/70">{hint}</p>}
        </RowButton>
        <div className="flex items-center gap-1 pr-2">
          {terminalDisconnect ? (
            <Button
              aria-label={`${copy.disconnect} ${title} in terminal`}
              onClick={() => onTerminalDisconnect(provider)}
              size="icon-xs"
              type="button"
              variant="ghost"
            >
              <Terminal className="size-4" />
            </Button>
          ) : (
            <Button aria-label={openLabel} onClick={open} size="icon-xs" type="button" variant="ghost">
              <Trail className="size-4 text-muted-foreground transition group-hover:text-foreground" />
            </Button>
          )}
          {canDisconnect && !provider.split_sign_out && (
            <Button
              aria-label={`${t.common.remove} ${title}`}
              disabled={disconnecting}
              onClick={() => onRemove(provider)}
              size="icon-xs"
              type="button"
              variant="ghost"
            >
              {disconnecting ? <Loader2 className="size-3 animate-spin" /> : <Trash2 className="size-3" />}
            </Button>
          )}
          {terminalDisconnect && (
            <Tip label={copy.disconnectInTerminal}>
              <Button
                aria-label={`${copy.disconnect} ${title}`}
                onClick={() => onTerminalDisconnect(provider)}
                size="icon-xs"
                type="button"
                variant="ghost"
              >
                <Trash2 className="size-3" />
              </Button>
            </Tip>
          )}
        </div>
      </div>
      <ProviderAccountFooter
        canDisconnect={canDisconnect}
        disconnecting={disconnecting}
        onRemove={onRemove}
        provider={provider}
      />
      {inherited && (
        <div className={cn('pb-2.5', !redesign && 'px-3')}>
          <OpenDefaultProfileAccounts />
        </div>
      )}
      {provider.cli_login?.accounts ? (
        <div className={cn(!redesign && 'px-3')}>
          <CliLoginAccounts profile={profile} provider={provider} />
        </div>
      ) : null}
    </div>
  )
}

function NoProviderKeys() {
  const { t } = useI18n()

  return (
    <div className="grid min-h-32 place-items-center px-4 py-8 text-center text-[length:var(--conversation-caption-font-size)] text-muted-foreground">
      {t.settings.providers.noProviderKeys}
    </div>
  )
}

// Surfaces the "Local / custom endpoint" entry point directly in the API-keys
// tab so users can add any OpenAI-compatible endpoint (Zyphra, vLLM, Ollama…)
// from the GUI. The composer pill and the providers "have an API key" affordance
// both dead-end on the env-var-driven key catalog, which never lists a custom
// endpoint — so without this row there is no reachable Desktop path to it.
// The whole row is the button so the click target and a11y focus match the
// visible area (the chevron + gutter are inside the button, not beside it).
// Pass reason: null — the onboarding overlay renders an unmapped reason string
// verbatim as a banner (see ReasonNotice in onboarding/index.tsx), and we don't
// want a raw identifier like "providers-keys-tab" showing as literal text.
function LocalEndpointRow({ onOpen }: { onOpen: (reason: null | string) => void }) {
  const { t } = useI18n()
  const redesign = usePortalShell()
  const copy = t.settings.providers.localEndpoint

  return (
    <RowButton
      className={cn(
        'group grid grid-cols-[minmax(0,1fr)_auto] items-center gap-1 text-left transition-colors',
        redesign
          ? 'portal-row-bleed-hover w-full py-2.5'
          : 'w-full rounded-[6px] px-3 py-2.5 hover:bg-(--ui-control-hover-background)'
      )}
      onClick={() => onOpen(null)}
    >
      <div className="flex min-w-0 flex-col gap-0.5">
        <span className="truncate text-[length:var(--conversation-text-font-size)] font-semibold">{copy.title}</span>
        <span className="truncate text-[length:var(--conversation-caption-font-size)] leading-5 text-muted-foreground">
          {copy.description}
        </span>
      </div>
      <ChevronRight className="size-4 text-muted-foreground transition group-hover:text-foreground" />
    </RowButton>
  )
}

/** OAuth providers for the owner: best-effort (a failed read just hides the panel), re-read when
 *  the onboarding overlay that owns sign-in closes. `settled` once the first read has answered. */
function useOAuthProviders(requestScope: Parameters<typeof listOAuthProviders>[0], onboardingActive: boolean) {
  const [providers, setProviders] = useState<OAuthProvider[]>([])
  const [settled, setSettled] = useState(false)
  // Monotonic read sequence: only the newest answer may land. Saving a key and then clearing it
  // fires two reads, and the older one resolving last would otherwise put `logged_in: true` back
  // on a card whose credential is already gone.
  const refreshSeqRef = useRef(0)

  const refresh = useCallback(async () => {
    const seq = ++refreshSeqRef.current
    const result = await listOAuthProviders(requestScope)

    if (seq === refreshSeqRef.current) {
      setProviders(result.providers)
    }
  }, [requestScope])

  useEffect(() => {
    let cancelled = false

    void (async () => {
      if (onboardingActive) {
        return
      }

      try {
        // The initial read shares the refresh loader, so it is ordered against any later read too.
        await refresh()
      } catch {
        // Ignore — the OAuth panel just won't render.
      } finally {
        if (!cancelled) {
          setSettled(true)
        }
      }
    })()

    return () => void (cancelled = true)
  }, [onboardingActive, refresh])

  return { providers, refresh, settled }
}

/** The redesign's accounts view keeps its placeholder until the first list read has answered either
 *  way, so the providers arriving never grow the card under the reader. */
function awaitingAccounts(view: ProviderView, redesign: boolean, settled: boolean) {
  return redesign && view === 'accounts' && !settled
}

/** The loading view: the redesign's cards at the loaded view's shape (accounts' three rows, API
 *  keys' row and "+ Add key"), classic's list skeleton. */
function ProvidersSkeleton({ view }: { view: ProviderView }) {
  if (!usePortalShell()) {
    return <SettingsSkeleton search sections={[{ rows: 6 }]} />
  }

  return (
    <SettingsContent>
      <SettingsProfileScope className="mb-5" />
      {view === 'keys' ? <SettingsCardSkeleton addRow rows={1} /> : <SettingsCardSkeleton rows={3} />}
    </SettingsContent>
  )
}

/** Pinned to one agent without an agent page around it (classic): say which, where the selector would be. */
function PinnedOwnerNote() {
  const owner = useSettingsOwner()

  return owner ? (
    <SettingsTargetNote className="mb-5" connectionId={owner.connectionId} profile={owner.profile} />
  ) : null
}

/** Imperative counterpart to `?key=` deep links when Accounts and API keys share one page
 *  (Agent Settings › Providers & Keys): expand, scroll to, highlight, and focus the requested
 *  provider card once its env catalog is loaded. */
function useFocusEnvKey(
  request: null | ProviderKeyFocusRequest | undefined,
  apiKeysShown: boolean,
  keyGroupByEnv: Map<string, string>,
  onResolve: (groupName: string) => void
) {
  const handledTokenRef = useRef<null | number>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- one-shot focus-token latch avoids re-rendering after focusing the input, not an atom mirror
  useEffect(() => {
    if (!request || !apiKeysShown || handledTokenRef.current === request.token) {
      return
    }

    const groupName = keyGroupByEnv.get(request.envKey)

    if (!groupName) {
      return
    }

    onResolve(groupName)

    let cancelled = false
    let attempts = 0
    let timer = 0

    const attempt = () => {
      if (cancelled) {
        return
      }

      const element = document.getElementById(providerKeyElementId(groupName))

      if (element) {
        handledTokenRef.current = request.token
        openEnclosingDisclosures(element)
        element.scrollIntoView({ behavior: 'smooth', block: 'center' })
        const input = element.querySelector<HTMLInputElement>('input[data-slot="input"]:not([readonly])')

        if (input) {
          input.focus({ preventScroll: true })
        } else {
          if (!element.hasAttribute('tabindex')) {
            element.tabIndex = -1
          }

          element.focus({ preventScroll: true })
        }

        element.classList.add('setting-field-highlight')
        window.setTimeout(() => element.classList.remove('setting-field-highlight'), 1600)

        return
      }

      if (attempts++ < 20) {
        timer = window.setTimeout(attempt, 80)
      }
    }

    timer = window.setTimeout(attempt, 80)

    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [apiKeysShown, keyGroupByEnv, onResolve, request])
}

/** One mount per (machine, agent): typed keys, open rows and the accounts list never carry over to another one. */
export function ProvidersSettings(props: ProvidersSettingsProps) {
  return <ScopedProvidersSettings key={profileScopeKey(useCredentialScope(useStore($settingsRequestProfile)))} {...props} />
}

function ScopedProvidersSettings({
  embedded = false,
  focusEnvKey = null,
  onClose,
  onConfigSaved,
  onMainModelChanged,
  onOpenApiKey,
  onViewChange,
  showViewSwitcher = false,
  view
}: ProvidersSettingsProps) {
  const { t } = useI18n()
  const redesign = usePortalShell()
  const scopeProfile = useStore($settingsRequestProfile)
  const requestScope = useCredentialScope(scopeProfile)
  const settingsMachine = useSettingsMachine()
  // The onboarding overlay owns the OAuth flow. Watch its `manual` flag so we
  // re-read connection state when the user finishes (or dismisses) a sign-in
  // they launched from this page — otherwise the cards keep their stale status.
  const onboardingActive = useStore($desktopOnboarding).manual
  const oauth = useOAuthProviders(requestScope, onboardingActive)
  const oauthProviders = oauth.providers
  // Saving an env key can flip an account card's `logged_in` (env-backed
  // providers report through the same list), so let the credential writes
  // re-read it instead of leaving Accounts stale until the page remounts.
  const { rowProps, vars } = useEnvCredentials(scopeProfile, { onCredentialsChanged: oauth.refresh })
  const [openProvider, setOpenProvider] = useState<null | string>(null)
  const [disconnecting, setDisconnecting] = useState<null | string>(null)
  // Free-text filter for the API-keys view (provider name / env-var key / desc).
  const [keyQuery, setKeyQuery] = useState('')

  const keyGroupByEnv = useMemo(() => {
    const byEnv = new Map<string, string>()

    for (const group of vars ? buildProviderKeyGroups(vars) : []) {
      for (const key of group.allKeys) {
        byEnv.set(key, group.name)
      }
    }

    return byEnv
  }, [vars])

  const apiKeysShown = view === 'keys' || (oauthProviders.length === 0 && !OWN_PANE_VIEW[view])

  const resolveKeyGroup = useCallback((groupName: string) => {
    setKeyQuery('')
    setOpenProvider(groupName)
  }, [])

  // Deep link from a rejected-key error card (?pview=keys&key=<ENV_KEY>):
  // clear the filter, expand that provider's card and scroll to it.
  useDeepLinkHighlight({
    elementId: key => providerKeyElementId(keyGroupByEnv.get(key) ?? ''),
    onResolve: key => {
      setKeyQuery('')
      setOpenProvider(keyGroupByEnv.get(key) ?? null)
    },
    param: 'key',
    ready: key => apiKeysShown && keyGroupByEnv.has(key)
  })

  useFocusEnvKey(focusEnvKey, apiKeysShown, keyGroupByEnv, resolveKeyGroup)

  const refreshOAuthProviders = oauth.refresh

  // External (CLI-managed) providers can't be cleared via the API by design —
  // Hermes never deletes creds another tool owns behind a silent API call.
  // Instead we run the documented removal command in the embedded terminal so
  // the user sees exactly what executes, then return them to chat to watch it.
  async function handleTerminalDisconnect(provider: OAuthProvider) {
    const command = provider.disconnect_command

    if (!command) {
      return
    }

    const name = providerTitle(provider)

    const ok = await confirm({
      confirmLabel: t.settings.providers.disconnect,
      destructive: true,
      title: t.settings.providers.removeTerminalConfirm(name, command)
    })

    if (!ok) {
      return
    }

    // A shell on the settings' own machine runs it, never the tab in front on another one.
    if (!runInTerminal(command, settingsMachine.connectionId, settingsMachine.profile)) {
      return
    }

    // Leave the settings overlay so the terminal pane (chat-only) is visible.
    onClose()
    notify({
      kind: 'info',
      title: t.settings.providers.disconnect,
      message: t.settings.providers.removeTerminalRunning(name)
    })
  }

  function notifyAccountRemoved(
    provider: OAuthProvider,
    name: string,
    result: Awaited<ReturnType<typeof disconnectOAuthProvider>>
  ) {
    const copy = t.settings.providers

    // A remote revocation failure only applies to a real disconnect; a
    // local sign-out never attempts revocation, so it stays a success.
    const revokeFailed =
      result.revoked === false &&
      result.mode !== 'sign_out' &&
      (result.mode === 'disconnect' || Boolean(provider.split_sign_out))

    if (!revokeFailed) {
      notify({
        durationMs: 3_000,
        kind: 'success',
        message: copy.removedMessage(name),
        title: copy.removedTitle
      })

      return
    }

    const connectionsUrl = result.connections_url || provider.connections_url || ''

    notify({
      action: connectionsUrl
        ? {
            label: provider.connections_label || copy.manageConnections,
            onClick: () =>
              hasExternalOpener()
                ? openExternalLink(connectionsUrl)
                : window.open(connectionsUrl, '_blank', 'noopener,noreferrer')
          }
        : undefined,
      detail: result.revoke_error || undefined,
      durationMs: 10_000,
      kind: 'warning',
      message: connectionsUrl ? copy.revokeFailedMessageWithUrl(name, connectionsUrl) : copy.revokeFailedMessage(name),
      title: copy.revokeFailedTitle
    })
  }

  async function handleRemoveAccount(provider: OAuthProvider, mode?: RemoveMode) {
    const name = providerTitle(provider)
    const copy = t.settings.providers
    const signOut = mode === 'sign_out'
    const label = signOut
      ? provider.sign_out_label || copy.signOutLocal
      : provider.disconnect_label || copy.disconnectAccount

    const ok = await confirm(
      mode
        ? {
            confirmLabel: label,
            description: signOut
              ? provider.sign_out_confirm || copy.signOutConfirm
              : provider.disconnect_confirm || copy.disconnectConfirm,
            destructive: true,
            title: `${label}?`
          }
        : { confirmLabel: copy.disconnect, destructive: true, title: copy.removeConfirm(name) }
    )

    if (!ok) {
      return
    }

    setDisconnecting(provider.id)

    try {
      const result = mode
        ? await disconnectOAuthProvider(provider.id, requestScope, { mode })
        : await disconnectOAuthProvider(provider.id, requestScope)

      if (!result?.ok) {
        notifyError(new Error('No stored credentials were removed'), copy.failedRemove(name))

        return
      }

      notifyAccountRemoved(provider, name, result)
      // The model picker caches its catalog per agent: drop the signed-out provider's models now.
      void queryClient.invalidateQueries({ queryKey: ['model-options'] })
      await refreshOAuthProviders().catch(() => undefined)
    } catch (err) {
      notifyError(err, copy.failedRemove(name))
    } finally {
      setDisconnecting(null)
    }
  }

  if (!vars || awaitingAccounts(view, redesign, oauth.settled)) {
    return <ProvidersSkeleton view={view} />
  }

  const hasOauth = oauthProviders.length > 0
  // The sidebar subnav owns the Accounts/API-keys split now; with no OAuth
  // providers there's nothing for the "Accounts" view to show, so fall to keys.
  const showApiKeys = view === 'keys' || (!hasOauth && !OWN_PANE_VIEW[view])

  const keyGroups = buildProviderKeyGroups(vars)
  const viewSwitcher =
    redesign && showViewSwitcher ? (
      <SettingsSubviewTabs
        label={t.settings.nav.providers}
        onChange={onViewChange}
        tabs={[
          { id: 'accounts', label: t.settings.nav.providerAccounts },
          { id: 'keys', label: t.settings.nav.providerApiKeys },
          { id: 'custom-endpoints', label: t.settings.nav.providerCustomEndpoints },
          ...($localModelsEnabled.get() ? [{ id: 'local' as const, label: t.settings.nav.providerLocalModels }] : [])
        ]}
        value={view}
      />
    ) : null

  const viewTabs = (
    <>
      {viewSwitcher}
      {!embedded && <PinnedOwnerNote />}
    </>
  )

  if (showApiKeys && redesign) {
    return (
      <RedesignProviderKeys
        header={viewTabs}
        keyGroups={keyGroups}
        onLocalEndpoint={() => startManualLocalEndpoint(null, requestScope)}
        onQueryChange={setKeyQuery}
        onToggle={name => setOpenProvider(prev => (prev === name ? null : name))}
        openProvider={openProvider}
        query={keyQuery}
        rowProps={rowProps}
      />
    )
  }

  if (showApiKeys) {
    const q = normalize(keyQuery)

    const visibleGroups = q ? keyGroups.filter(group => matchesKeyQuery(group, q)) : keyGroups

    return (
      <SettingsContent>
        {viewTabs}
        <SettingsProfileScope className="mb-5" />
        <LocalEndpointRow onOpen={reason => startManualLocalEndpoint(reason, requestScope)} />
        {keyGroups.length > 0 ? (
          <div className="grid gap-3">
            <SearchField
              aria-label={t.settings.providers.searchKeys}
              containerClassName="w-full"
              escapeClears
              onChange={setKeyQuery}
              placeholder={t.settings.providers.searchKeys}
              value={keyQuery}
            />
            {visibleGroups.length > 0 ? (
              <div className="grid gap-2">
                {visibleGroups.map(group => (
                  <div className="scroll-mt-6 rounded-[6px]" id={providerKeyElementId(group.name)} key={group.name}>
                    <ProviderKeyRows
                      expanded={openProvider === group.name}
                      group={group}
                      onExpand={() => setOpenProvider(group.name)}
                      onToggle={() => setOpenProvider(prev => (prev === group.name ? null : group.name))}
                      rowProps={rowProps}
                    />
                  </div>
                ))}
              </div>
            ) : (
              <div className="grid min-h-24 place-items-center px-4 py-6 text-center text-[length:var(--conversation-caption-font-size)] text-muted-foreground">
                {t.settings.providers.noKeysMatch}
              </div>
            )}
          </div>
        ) : (
          <NoProviderKeys />
        )}
      </SettingsContent>
    )
  }

  if (view === 'custom-endpoints') {
    return (
      <CustomEndpointsSettings
        header={viewTabs}
        onConfigSaved={onConfigSaved}
        onMainModelChanged={onMainModelChanged}
      />
    )
  }

  if (view === 'local') {
    // Strict --local gate: without the launch flag the pane doesn't render
    // even when local models are configured — a stale ?pview=local deep link
    // (or an old shortcut) lands on the accounts view instead.
    return $localModelsEnabled.get() ? <LocalModelsSettings header={viewSwitcher} /> : null
  }

  return (
    <SettingsContent>
      {viewTabs}
      <SettingsProfileScope className="mb-5" />
      <OAuthPicker
        disconnecting={disconnecting}
        embedded={embedded}
        onCheckAgain={oauth.refresh}
        onOpenKeys={envKey => (envKey && onOpenApiKey ? onOpenApiKey(envKey) : onViewChange('keys'))}
        onRemove={(provider, mode) => void handleRemoveAccount(provider, mode)}
        onTerminalDisconnect={provider => void handleTerminalDisconnect(provider)}
        onWantApiKey={envKey => (envKey && onOpenApiKey ? onOpenApiKey(envKey) : onViewChange('keys'))}
        onWantLocalModels={() => onViewChange('local')}
        profile={requestScope}
        providers={oauthProviders}
      />
    </SettingsContent>
  )
}

function matchesKeyQuery(group: ProviderKeyGroup, q: string): boolean {
  const haystack = [group.name, group.description ?? '', ...group.allKeys]

  return haystack.some(s => s.toLowerCase().includes(q))
}

interface RedesignProviderKeysProps {
  header?: ReactNode
  keyGroups: ProviderKeyGroup[]
  openProvider: null | string
  query: string
  rowProps: KeyRowProps
  onLocalEndpoint: () => void
  onQueryChange: (query: string) => void
  onToggle: (name: string) => void
}

/** API keys in the redesign (895:21016): the providers that have a key, as one card ending in
 *  "+ Add key", which opens the searchable list of every other provider (and the custom endpoint). */
function RedesignProviderKeys({
  header,
  keyGroups,
  openProvider,
  query,
  rowProps,
  onLocalEndpoint,
  onQueryChange,
  onToggle
}: RedesignProviderKeysProps) {
  const { t } = useI18n()
  const pages = useSettingsPagesCopy()
  const [adding, setAdding] = useState(false)
  const set = keyGroups.filter(group => group.hasAnySet)
  const q = normalize(query)
  const others = keyGroups.filter(group => !group.hasAnySet && (!q || matchesKeyQuery(group, q)))
  // A deep link (?key=) or search hit on a provider without a key opens the list it lives in.
  const showOthers = adding || keyGroups.some(group => !group.hasAnySet && group.name === openProvider)

  const rows = (groups: ProviderKeyGroup[]) =>
    groups.map(group => (
      <div className="scroll-mt-6" id={providerKeyElementId(group.name)} key={group.name}>
        <ProviderKeyRows
          expanded={openProvider === group.name}
          group={group}
          onExpand={() => openProvider !== group.name && onToggle(group.name)}
          onToggle={() => onToggle(group.name)}
          rowProps={rowProps}
        />
      </div>
    ))

  return (
    <SettingsContent>
      {header}
      <SettingsProfileScope className="mb-5" />
      <SettingsOverview>
        <SettingsCard className="provider-keys-card">
          {set.length === 0 && <SettingsEmptyRow title={t.settings.providers.noProviderKeys} />}
          {rows(set)}
          <SettingsAddRow aria-expanded={showOthers} onClick={() => setAdding(!showOthers)}>
            {pages.providers.addKey}
          </SettingsAddRow>
        </SettingsCard>
        {showOthers && (
          <div className="grid gap-3">
            <SearchField
              aria-label={t.settings.providers.searchKeys}
              containerClassName="w-full"
              escapeClears
              onChange={onQueryChange}
              placeholder={t.settings.providers.searchKeys}
              value={query}
            />
            <SettingsCard className="provider-keys-card">
              <LocalEndpointRow onOpen={onLocalEndpoint} />
              {others.length > 0 ? rows(others) : <SettingsEmptyRow title={t.settings.providers.noKeysMatch} />}
            </SettingsCard>
          </div>
        )}
      </SettingsOverview>
    </SettingsContent>
  )
}

interface ProviderKeyGroup {
  advanced: [string, EnvVarInfo][]
  allKeys: string[]
  description?: string
  docsUrl?: string
  hasAnySet: boolean
  name: string
  primary: [string, EnvVarInfo]
  priority: number
}

export interface ProviderKeyFocusRequest {
  envKey: string
  token: number
}

interface ProvidersSettingsProps {
  /** The caller already renders the group heading (Agent Settings' Accounts section). */
  embedded?: boolean
  /** Imperatively expand, scroll to, and focus one provider's API-key card when Keys is mounted. */
  focusEnvKey?: null | ProviderKeyFocusRequest
  onClose: () => void
  onConfigSaved?: () => void
  onMainModelChanged?: (provider: string, model: string) => void
  /** Jump straight to a specific provider's API-key card (falls back to `onViewChange('keys')`). */
  onOpenApiKey?: (envKey: string) => void
  onViewChange: (view: ProviderView) => void
  /** Standalone redesign page: the visible stand-in for the hidden sidebar's provider sub-nav. */
  showViewSwitcher?: boolean
  view: ProviderView
}
