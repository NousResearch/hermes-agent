import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'
import { useCallback, useEffect, useMemo, useState } from 'react'

import { runInTerminal } from '@/app/right-sidebar/store'
import {
  FEATURED_ID,
  FeaturedProviderRow,
  FireworksProviderRow,
  GOOGLE_ACCOUNT_CONNECTIONS_URL,
  GOOGLE_AI_PLANS_URL,
  GOOGLE_UNPAID_TERMS_URL,
  GOOGLE_USER_GUIDE_URL,
  isGoogleAccountProvider,
  LocalModelsProviderRow,
  OpenRouterProviderRow,
  ProviderRow,
  providerTitle,
  sortProviders
} from '@/components/onboarding'
import { Button } from '@/components/ui/button'
import { RowButton } from '@/components/ui/row-button'
import { SearchField } from '@/components/ui/search-field'
import { Tip } from '@/components/ui/tooltip'
import { disconnectOAuthProvider, listOAuthProviders } from '@/hermes'
import { useI18n } from '@/i18n'
import { Check, ChevronDown, ChevronRight, KeyRound, Loader2, Terminal, Trash2 } from '@/lib/icons'
import { normalize } from '@/lib/text'
import { cn } from '@/lib/utils'
import { confirm } from '@/store/confirm'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { notify, notifyError } from '@/store/notifications'
import { $desktopOnboarding, startManualLocalEndpoint, startManualProviderOAuth } from '@/store/onboarding'
import { $settingsRequestProfile } from '@/store/settings-scope'
import type { EnvVarInfo, OAuthProvider } from '@/types/hermes'

import { isKeyVar, ProviderKeyRows } from './credential-key-ui'
import { CustomEndpointsSettings } from './custom-endpoints-settings'
import { SettingsCategoryHeading, useEnvCredentials } from './env-credentials'
import { providerGroup, providerMeta, providerPriority } from './helpers'
import { LocalModelsSettings } from './local-models-settings'
import { SettingsContent, SettingsSkeleton } from './primitives'
import { SettingsProfileScope } from './profile-scope'
import { useDeepLinkHighlight } from './use-deep-link-highlight'

// The embedded terminal (and thus the "run disconnect command" path) only
// exists in the Electron desktop shell, not the web dashboard.
const canRunInTerminal = () => typeof window !== 'undefined' && Boolean(window.hermesDesktop?.terminal)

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

    // Presentation overlay (priority, blurb, docs) is keyed by the prefix-based
    // group name; when the backend introduced this provider it may have no
    // overlay entry, so fall back to the backend/env metadata for display.
    const meta = providerMeta(name)

    groups.push({
      // Advanced = the provider's non-key knobs (base URL, region, deployment).
      // Skip redundant alias key vars (e.g. ANTHROPIC_TOKEN vs ANTHROPIC_API_KEY)
      // so we never render a second "Paste key" input — unless one is already
      // set, in which case keep it visible so it stays clearable.
      advanced: entries
        .filter(([k, i]) => k !== primary[0] && (!isKeyVar(k, i) || i.is_set))
        .sort(([a], [b]) => a.localeCompare(b)),
      description: meta?.description ?? primary[1].description,
      docsUrl: meta?.docsUrl ?? primary[1].url ?? undefined,
      hasAnySet: entries.some(([, i]) => i.is_set),
      name,
      primary,
      priority: providerPriority(name)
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
function OAuthPicker({
  disconnecting,
  onDisconnect,
  onSignOutLocal,
  onTerminalDisconnect,
  onWantApiKey,
  onWantLocalModels,
  providers,
  profile
}: {
  disconnecting: null | string
  onDisconnect: (provider: OAuthProvider) => void
  onSignOutLocal: (provider: OAuthProvider) => void
  onTerminalDisconnect: (provider: OAuthProvider) => void
  onWantApiKey: () => void
  onWantLocalModels: () => void
  providers: OAuthProvider[]
  profile?: string
}) {
  const { t } = useI18n()
  const p = t.settings.providers
  const [showAll, setShowAll] = useState(false)
  const ordered = useMemo(() => sortProviders(providers), [providers])

  if (ordered.length === 0) {
    return null
  }

  const select = (p: OAuthProvider) => startManualProviderOAuth(p.id, profile)

  // The free tier holds a token but no account: it is never "connected"; the featured Nous row
  // names it (Nous · free tier) and offers the sign-in that keeps its connectors.
  const isConnected = (p: OAuthProvider) => Boolean(p.status?.logged_in) && p.status?.free_tier !== true
  const featured = ordered.find(p => p.id === FEATURED_ID && !isConnected(p)) ?? null
  const rest = featured ? ordered.filter(p => p.id !== FEATURED_ID) : ordered
  // Keep connected accounts grouped and always visible; only the unconnected
  // providers hide behind the disclosure, so the page leads with what's set up.
  // Both lists preserve `sortProviders` order (curated priority, then name).
  const connected = rest.filter(isConnected)
  const others = rest.filter(p => !isConnected(p))
  const collapsible = others.length > 0
  const showOthers = !collapsible || showAll

  return (
    <section className="mb-5 grid gap-2">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3">
        <SettingsCategoryHeading icon={KeyRound} title={p.connectAccount} />
        <Button
          className="text-[length:var(--conversation-caption-font-size)]"
          onClick={onWantApiKey}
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
      {connected.length > 0 && (
        <>
          <GroupLabel>{p.connected}</GroupLabel>
          {connected.map(p => (
            <ConnectedProviderRow
              disconnecting={disconnecting === p.id}
              key={p.id}
              onDisconnect={onDisconnect}
              onSelect={select}
              onSignOutLocal={onSignOutLocal}
              onTerminalDisconnect={onTerminalDisconnect}
              provider={p}
            />
          ))}
        </>
      )}
      {showOthers && (
        <>
          {connected.length > 0 && <GroupLabel>{p.otherProviders}</GroupLabel>}
          {others.map(p => (
            <ProviderRow key={p.id} onSelect={select} provider={p} />
          ))}
          <FireworksProviderRow onClick={onWantApiKey} />
          <OpenRouterProviderRow onClick={onWantApiKey} />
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

function resolveConnectedGoogleEmail(provider: OAuthProvider, isGoogle: boolean): string | null {
  if (!isGoogle) {
    return null
  }

  const direct = provider.status?.email?.trim() || provider.status?.account_email?.trim()

  if (direct) {
    return direct
  }

  const label = provider.status?.source_label?.trim()

  return label && label.includes('@') ? label : null
}

function GoogleConnectedFooter({
  canDisconnect,
  disconnecting,
  onDisconnect,
  onSignOutLocal,
  provider
}: {
  canDisconnect: boolean
  disconnecting: boolean
  onDisconnect: (provider: OAuthProvider) => void
  onSignOutLocal: (provider: OAuthProvider) => void
  provider: OAuthProvider
}) {
  const { t } = useI18n()
  const googleCopy = t.onboarding.googleUltra

  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 px-3 pb-2.5 text-[0.68rem] leading-4 text-muted-foreground/80">
      {canDisconnect ? (
        <>
          <Button
            className="text-[0.68rem] leading-4"
            disabled={disconnecting}
            onClick={() => onSignOutLocal(provider)}
            size="inline"
            type="button"
            variant="text"
          >
            {googleCopy.signOutLocal}
          </Button>
          <Button
            className="text-[0.68rem] leading-4 text-destructive hover:text-destructive/80"
            disabled={disconnecting}
            onClick={() => onDisconnect(provider)}
            size="inline"
            type="button"
            variant="text"
          >
            {googleCopy.disconnectAccount}
          </Button>
        </>
      ) : null}
      <a
        className="underline underline-offset-2 hover:text-foreground"
        href={GOOGLE_ACCOUNT_CONNECTIONS_URL}
        rel="noopener noreferrer"
        target="_blank"
      >
        {googleCopy.accountConnections}
      </a>
      <a
        className="underline underline-offset-2 hover:text-foreground"
        href={GOOGLE_AI_PLANS_URL}
        rel="noopener noreferrer"
        target="_blank"
      >
        {googleCopy.aiPlans}
      </a>
      <a
        className="underline underline-offset-2 hover:text-foreground"
        href={GOOGLE_USER_GUIDE_URL}
        rel="noopener noreferrer"
        target="_blank"
      >
        {googleCopy.userGuide}
      </a>
      <a
        className="underline underline-offset-2 hover:text-foreground"
        href={GOOGLE_UNPAID_TERMS_URL}
        rel="noopener noreferrer"
        target="_blank"
      >
        {googleCopy.unpaidTermsLink}
      </a>
    </div>
  )
}

function ConnectedProviderRow({
  disconnecting,
  onDisconnect,
  onSelect,
  onSignOutLocal,
  onTerminalDisconnect,
  provider
}: {
  disconnecting: boolean
  onDisconnect: (provider: OAuthProvider) => void
  onSelect: (provider: OAuthProvider) => void
  onSignOutLocal: (provider: OAuthProvider) => void
  onTerminalDisconnect: (provider: OAuthProvider) => void
  provider: OAuthProvider
}) {
  const { t } = useI18n()
  const copy = t.settings.providers
  const googleCopy = t.onboarding.googleUltra
  const isGoogle = isGoogleAccountProvider(provider)
  const title = providerTitle(provider)
  const connectedEmail = resolveConnectedGoogleEmail(provider, isGoogle)
  const Trail = provider.flow === 'external' ? Terminal : ChevronRight
  // Hermes can clear this provider's creds via the API.
  const canDisconnect = provider.disconnectable ?? provider.flow !== 'external'
  // External (CLI-managed) provider Hermes can't clear via the API, but ships a
  // command we can run in the embedded terminal (Electron shell only).
  const terminalDisconnect = !canDisconnect && Boolean(provider.disconnect_command) && canRunInTerminal()
  // Only fall back to a static "remove it elsewhere" hint when we offer no button.
  const showHint = !canDisconnect && !terminalDisconnect

  return (
    <div className="group rounded-[6px] transition-colors hover:bg-(--ui-control-hover-background)">
      <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-1">
        <RowButton
          className="min-w-0 px-3 py-2.5 text-left"
          onClick={() => (terminalDisconnect ? onTerminalDisconnect(provider) : onSelect(provider))}
        >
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
          <p className="mt-1 text-xs leading-5 text-muted-foreground">
            {isGoogle ? googleCopy.usingPlan : t.onboarding.flowSubtitles[provider.flow]}
          </p>
          {showHint && (
            <p className="mt-0.5 truncate text-[0.68rem] leading-5 text-muted-foreground/70">
              {provider.flow === 'external' ? copy.removeExternalGeneric(title) : copy.removeKeyManaged(title)}
            </p>
          )}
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
            <Trail className="size-4 text-muted-foreground transition group-hover:text-foreground" />
          )}
          {canDisconnect && !isGoogle && (
            <Button
              aria-label={`${t.common.remove} ${title}`}
              disabled={disconnecting}
              onClick={() => onDisconnect(provider)}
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
      {isGoogle ? (
        <GoogleConnectedFooter
          canDisconnect={canDisconnect}
          disconnecting={disconnecting}
          onDisconnect={onDisconnect}
          onSignOutLocal={onSignOutLocal}
          provider={provider}
        />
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
  const copy = t.settings.providers.localEndpoint

  return (
    <RowButton
      className="group grid grid-cols-[minmax(0,1fr)_auto] items-center gap-1 rounded-[6px] px-3 py-2.5 text-left transition-colors hover:bg-(--ui-control-hover-background)"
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

export function ProvidersSettings({
  onClose,
  onConfigSaved,
  onMainModelChanged,
  onViewChange,
  view
}: ProvidersSettingsProps) {
  const { t } = useI18n()
  const scopeProfile = useStore($settingsRequestProfile)
  const { rowProps, vars } = useEnvCredentials(scopeProfile)
  const [oauthProviders, setOauthProviders] = useState<OAuthProvider[]>([])
  const [openProvider, setOpenProvider] = useState<null | string>(null)
  const [disconnecting, setDisconnecting] = useState<null | string>(null)
  // Free-text filter for the API-keys view (provider name / env-var key / desc).
  const [keyQuery, setKeyQuery] = useState('')
  // The onboarding overlay owns the OAuth flow. Watch its `manual` flag so we
  // re-read connection state when the user finishes (or dismisses) a sign-in
  // they launched from this page — otherwise the cards keep their stale status.
  const onboardingActive = useStore($desktopOnboarding).manual

  const keyGroupByEnv = useMemo(() => {
    const byEnv = new Map<string, string>()

    for (const group of vars ? buildProviderKeyGroups(vars) : []) {
      for (const [key] of [group.primary, ...group.advanced]) {
        byEnv.set(key, group.name)
      }
    }

    return byEnv
  }, [vars])

  const apiKeysShown = view === 'keys' || (oauthProviders.length === 0 && view !== 'custom-endpoints')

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

  const refreshOAuthProviders = useCallback(async () => {
    // OAuth providers are best-effort — a failure here just hides the panel.
    const { providers } = await listOAuthProviders(scopeProfile)
    setOauthProviders(providers)
  }, [scopeProfile])

  useEffect(() => {
    let cancelled = false

    void (async () => {
      if (onboardingActive) {
        return
      }

      try {
        const { providers } = await listOAuthProviders(scopeProfile)

        if (!cancelled) {
          setOauthProviders(providers)
        }
      } catch {
        // Ignore — the OAuth panel just won't render.
      }
    })()

    return () => void (cancelled = true)
  }, [onboardingActive, scopeProfile])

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

    // Leave the settings overlay so the terminal pane (chat-only) is visible.
    onClose()
    runInTerminal(command)
    notify({
      kind: 'info',
      title: t.settings.providers.disconnect,
      message: t.settings.providers.removeTerminalRunning(name)
    })
  }

  async function handleSignOutLocal(provider: OAuthProvider) {
    const name = providerTitle(provider)
    const googleCopy = t.onboarding.googleUltra

    const ok = await confirm({
      confirmLabel: googleCopy.signOutLocal,
      description: googleCopy.signOutConfirm,
      destructive: true,
      title: `${googleCopy.signOutLocal}?`
    })

    if (!ok) {
      return
    }

    setDisconnecting(provider.id)

    try {
      const result = await disconnectOAuthProvider(provider.id, scopeProfile, { mode: 'sign_out' })

      if (!result?.ok) {
        notifyError(new Error('No stored credentials were removed'), t.settings.providers.failedRemove(name))

        return
      }

      notify({
        durationMs: 3_000,
        kind: 'success',
        title: t.settings.providers.removedTitle,
        message: t.settings.providers.removedMessage(name)
      })
      await refreshOAuthProviders().catch(() => undefined)
    } catch (err) {
      notifyError(err, t.settings.providers.failedRemove(name))
    } finally {
      setDisconnecting(null)
    }
  }

  async function handleDisconnect(provider: OAuthProvider) {
    const name = providerTitle(provider)
    const isGoogle = isGoogleAccountProvider(provider)
    const googleCopy = t.onboarding.googleUltra

    const ok = await confirm({
      confirmLabel: isGoogle ? googleCopy.disconnectAccount : t.settings.providers.disconnect,
      description: isGoogle ? googleCopy.disconnectConfirm : undefined,
      destructive: true,
      title: isGoogle ? `${googleCopy.disconnectAccount}?` : t.settings.providers.removeConfirm(name)
    })

    if (!ok) {
      return
    }

    setDisconnecting(provider.id)

    try {
      const result = isGoogle
        ? await disconnectOAuthProvider(provider.id, scopeProfile, { mode: 'disconnect' })
        : await disconnectOAuthProvider(provider.id, scopeProfile)

      if (!result?.ok) {
        notifyError(new Error('No stored credentials were removed'), t.settings.providers.failedRemove(name))

        return
      }

      // A remote revocation failure only applies to a real disconnect; a
      // local sign-out never attempts revocation, so it stays a success.
      const revokeFailed =
        result.revoked === false && result.mode !== 'sign_out' && (result.mode === 'disconnect' || isGoogle)

      if (revokeFailed) {
        const connectionsUrl = result.connections_url || (isGoogle ? GOOGLE_ACCOUNT_CONNECTIONS_URL : '')

        notify({
          action: connectionsUrl
            ? {
                label: isGoogle ? googleCopy.accountConnections : t.settings.providers.manageConnections,
                onClick: () => window.open(connectionsUrl, '_blank', 'noopener,noreferrer')
              }
            : undefined,
          detail: result.revoke_error || undefined,
          durationMs: 10_000,
          kind: 'warning',
          message: connectionsUrl
            ? t.settings.providers.revokeFailedMessageWithUrl(name, connectionsUrl)
            : t.settings.providers.revokeFailedMessage(name),
          title: t.settings.providers.revokeFailedTitle
        })
      } else {
        notify({
          durationMs: 3_000,
          kind: 'success',
          title: t.settings.providers.removedTitle,
          message: t.settings.providers.removedMessage(name)
        })
      }

      await refreshOAuthProviders().catch(() => undefined)
    } catch (err) {
      notifyError(err, t.settings.providers.failedRemove(name))
    } finally {
      setDisconnecting(null)
    }
  }

  if (!vars) {
    return <SettingsSkeleton search sections={[{ rows: 6 }]} />
  }

  const hasOauth = oauthProviders.length > 0
  // The sidebar subnav owns the Accounts/API-keys split now; with no OAuth
  // providers there's nothing for the "Accounts" view to show, so fall to keys.
  const showApiKeys = view === 'keys' || (!hasOauth && view !== 'custom-endpoints')

  const keyGroups = buildProviderKeyGroups(vars)

  if (showApiKeys) {
    const q = normalize(keyQuery)

    const visibleGroups = q
      ? keyGroups.filter(group => {
          const haystack = [group.name, group.description ?? '', group.primary[0], ...group.advanced.map(([k]) => k)]

          return haystack.some(s => s.toLowerCase().includes(q))
        })
      : keyGroups

    return (
      <SettingsContent>
        <SettingsProfileScope className="mb-5" />
        <LocalEndpointRow onOpen={reason => startManualLocalEndpoint(reason, scopeProfile)} />
        {keyGroups.length > 0 ? (
          <div className="grid gap-3">
            <SearchField
              aria-label={t.settings.providers.searchKeys}
              containerClassName="w-full"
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
    return <CustomEndpointsSettings onConfigSaved={onConfigSaved} onMainModelChanged={onMainModelChanged} />
  }

  if (view === 'local') {
    // Strict --local gate: without the launch flag the pane doesn't render
    // even when local models are configured — a stale ?pview=local deep link
    // (or an old shortcut) lands on the accounts view instead.
    return $localModelsEnabled.get() ? <LocalModelsSettings /> : null
  }

  return (
    <SettingsContent>
      <SettingsProfileScope className="mb-5" />
      <OAuthPicker
        disconnecting={disconnecting}
        onDisconnect={provider => void handleDisconnect(provider)}
        onSignOutLocal={provider => void handleSignOutLocal(provider)}
        onTerminalDisconnect={provider => void handleTerminalDisconnect(provider)}
        onWantApiKey={() => onViewChange('keys')}
        onWantLocalModels={() => onViewChange('local')}
        profile={scopeProfile}
        providers={oauthProviders}
      />
    </SettingsContent>
  )
}

interface ProviderKeyGroup {
  advanced: [string, EnvVarInfo][]
  description?: string
  docsUrl?: string
  hasAnySet: boolean
  name: string
  primary: [string, EnvVarInfo]
  priority: number
}

interface ProvidersSettingsProps {
  onClose: () => void
  onConfigSaved?: () => void
  onMainModelChanged?: (provider: string, model: string) => void
  onViewChange: (view: ProviderView) => void
  view: ProviderView
}
