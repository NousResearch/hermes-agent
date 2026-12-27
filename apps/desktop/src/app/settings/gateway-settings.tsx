import { isGatewayReauthRequired } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { AgentUserDeviceSetting } from '@/app/agent-settings/user-device-setting'
import { RemoteSetupFields } from '@/components/remote-setup/fields'
import { useRemoteSetup } from '@/components/remote-setup/use-remote-setup'
import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import type { DesktopConnectionConfigInput } from '@/global'
import { useI18n } from '@/i18n'
import { reestablishCloudAgentSession } from '@/lib/cloud-agent-session'
import { hostHas } from '@/lib/host-capabilities'
import { AlertCircle, FileText, Globe, Loader2 } from '@/lib/icons'
import { coerceRemoteUrlScheme } from '@/lib/remote-url'
import { cn } from '@/lib/utils'
import {
  $activeConnectionId,
  $connectionsRegistry,
  refreshConnectionsRegistry,
  selectConnection
} from '@/store/connections'
import { managedUpdatesSupported } from '@/store/managed-updates'
import { notify, notifyError, readableError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { requestRoute } from '@/store/recovery-requests'
import { $connection } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'

import { CloudModePanel } from './cloud-mode-panel'
import { CloudSignInPendingRow } from './cloud-sign-in-pending'
import { ConnectionsRegistrySection } from './connections-registry'
import { CONTROL_TEXT } from './constants'
import { GatewayAutostartSetting, useGatewayAutostartShown } from './gateway-autostart-setting'
import { type GatewayMode, GatewayModeSection } from './gateway-mode-section'
import { KeychainEncryptionSetting, useKeychainEncryption } from './keychain-encryption-setting'
import { ManagedUpdatesSection } from './managed-updates-section'
import { EmptyState, ListRow, Pill, SettingsContent, SettingsSkeleton } from './primitives'
import { SettingsCard, SettingsLinkRow, SettingsOverview, SettingsPageDescription } from './settings-card'
import { SETTING_IDS, settingElementId } from './settings-manifest'
import { useSettingsPagesCopy } from './settings-pages-copy'
import { enrichSelectedSshHost, selectSshHost } from './ssh-host-selection'
import { useSettingDeepLink } from './use-setting-deep-link'
import { useWebAccessAvailable } from './web-access-settings'
import { WebappGatewaySettings } from './webapp-gateway-settings'

type Mode = GatewayMode
type AuthMode = 'oauth' | 'token'

export interface GatewaySettingsState {
  envOverride: boolean
  mode: Mode
  remoteAuthMode: AuthMode
  remoteOauthConnected: boolean
  remoteTokenPreview: string | null
  remoteTokenSet: boolean
  // Whether OS-keychain-backed encryption (Electron safeStorage) is available.
  // Default true so we never gate on a value we haven't hydrated yet.
  secureTokenStorage: boolean
  // Whether the currently-persisted remote token is stored as plain text on
  // disk (opted-in on a machine without secure storage). Drives the warning banner.
  remoteTokenPlainText: boolean
  remoteUrl: string
  cloudOrg: string
  sshHost: string
  sshUser: string
  sshPort: number | null
  sshKeyPath: string
  sshRemoteHermesPath: string
  sshRemoteProfile: string
}

const SSH_HOST_CUSTOM = '__custom__'

const EMPTY_STATE: GatewaySettingsState = {
  envOverride: false,
  mode: 'local',
  remoteAuthMode: 'token',
  remoteOauthConnected: false,
  remoteTokenPreview: null,
  remoteTokenSet: false,
  secureTokenStorage: true,
  remoteTokenPlainText: false,
  remoteUrl: '',
  cloudOrg: '',
  sshHost: '',
  sshUser: '',
  sshPort: null,
  sshKeyPath: '',
  sshRemoteHermesPath: '',
  sshRemoteProfile: ''
}

export function normalizeGatewaySettingsState(
  config: Partial<GatewaySettingsState> | null | undefined,
  remoteOnly = false
): GatewaySettingsState {
  const entries = config && typeof config === 'object' ? Object.entries(config) : []
  const defined = Object.fromEntries(entries.filter(([, value]) => value != null))
  const state = { ...EMPTY_STATE, ...defined }

  if (remoteOnly && state.mode === 'local') {
    state.mode = 'cloud'
  }

  return state
}

export function savedCloudConnectionUrl(config: Pick<GatewaySettingsState, 'mode' | 'remoteUrl'>): string {
  return config.mode === 'cloud' ? config.remoteUrl.trim().replace(/\/+$/, '').toLowerCase() : ''
}

interface GatewaySettingsProps {
  embedded?: boolean
  subpage?: string
}

export function GatewaySettings({ embedded = false, subpage }: GatewaySettingsProps = {}) {
  const redesign = usePortalShell()
  useSettingDeepLink('gateway', page => subpage === undefined || page === subpage)

  if (!hostHas('gatewayManagement')) {
    return <WebappGatewaySettings embedded={embedded} />
  }

  // Recovery always keeps the complete connection form, regardless of a
  // settings destination. Other tasks never mount that form or its probes.
  if (!embedded && subpage === 'devices') {
    return (
      <SettingsContent>
        <SettingsOverview>
          <ConnectionsRegistrySection />
        </SettingsOverview>
      </SettingsContent>
    )
  }

  if (!embedded && subpage === 'managed-updates') {
    return <GatewayManagedUpdates />
  }

  // The redesign lands on `connection` and shows the whole page there (856:5142).
  return (
    <GatewayConnectionSettings
      embedded={embedded}
      standalone={subpage !== undefined && !(redesign && subpage === 'connection')}
    />
  )
}

function GatewayManagedUpdates() {
  const { t } = useI18n()
  const registry = useStore($connectionsRegistry)
  const [loading, setLoading] = useState(true)
  const [failed, setFailed] = useState(false)
  const supported = managedUpdatesSupported()

  useEffect(() => {
    if (!supported) {
      return
    }

    let active = true
    void refreshConnectionsRegistry()
      .catch(() => {
        if (active) {
          setFailed(true)
        }
      })
      .finally(() => {
        if (active) {
          setLoading(false)
        }
      })

    return () => {
      active = false
    }
  }, [supported])

  if (supported && loading) {
    return <SettingsSkeleton sections={[{ heading: true, rows: 3 }]} />
  }

  const hasSsh = registry?.connections.some(connection => connection.kind === 'ssh')

  return (
    <SettingsContent>
      {supported && !failed && hasSsh ? (
        <ManagedUpdatesSection />
      ) : (
        <EmptyState
          description={
            !supported
              ? t.settings.subpages.gatewayManagedUpdatesUnavailable
              : failed
                ? t.settings.gateway.failedLoad
                : t.settings.subpages.gatewayManagedUpdatesEmpty
          }
          title={t.settings.managedUpdates.title}
        />
      )}
    </SettingsContent>
  )
}

interface GatewayConnectionActionsProps {
  embedded: boolean
  envOverride: boolean
  mode: Mode
  onSave: (apply: boolean) => void
  onTestRemote: () => void
  onTestSsh: () => void
  redesign: boolean
  remoteCanTest: boolean
  remoteTesting: boolean
  saving: boolean
  sshHost: string
  testing: boolean
}

/** Test/Save under the connection form. Cloud connects from the agent picker, so it has none. */
function GatewayConnectionActions({
  embedded,
  envOverride,
  mode,
  onSave,
  onTestRemote,
  onTestSsh,
  redesign,
  remoteCanTest,
  remoteTesting,
  saving,
  sshHost,
  testing
}: GatewayConnectionActionsProps) {
  const { t } = useI18n()
  const g = t.settings.gateway

  return (
    <div className={cn('flex flex-wrap items-center justify-end gap-4', !redesign && 'mt-6')}>
      {mode === 'remote' ? (
        <Button
          className="mr-auto"
          disabled={envOverride || saving || remoteTesting || !remoteCanTest}
          onClick={onTestRemote}
          size="sm"
          variant="text"
        >
          {remoteTesting ? <Loader2 className="animate-spin" /> : null}
          {g.testRemote}
        </Button>
      ) : mode === 'ssh' ? (
        <Button className="mr-auto" disabled={testing || !sshHost.trim()} onClick={onTestSsh} size="sm" variant="text">
          {testing ? <Loader2 className="animate-spin" /> : null}
          {g.sshTestConnection}
        </Button>
      ) : null}
      {embedded ? null : (
        <Button disabled={envOverride || saving} onClick={() => onSave(false)} size="sm" variant="textStrong">
          {g.saveForRestart}
        </Button>
      )}
      <Button disabled={envOverride || saving} onClick={() => onSave(true)} size="sm">
        {saving ? <Loader2 className="animate-spin" /> : null}
        {g.saveAndReconnect}
      </Button>
    </div>
  )
}

// `embedded` trims the page chrome for reuse inside the boot-failure recovery
// card: the outer title/intro, the "Save for next restart" action, and the
// Diagnostics row are redundant there (the card owns its header + a single
// reconnect action), so only the connection controls render.
function GatewayConnectionSettings({ embedded, standalone }: { embedded: boolean; standalone: boolean }) {
  const { t } = useI18n()
  const g = t.settings.gateway
  const pages = useSettingsPagesCopy()
  const redesign = usePortalShell()
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [testing, setTesting] = useState(false)
  const [state, setState] = useState<GatewaySettingsState>(EMPTY_STATE)

  const remote = useRemoteSetup({
    host: 'settings',
    enabled: !loading && state.mode === 'remote',
    beforeOAuthLogin: async (payload: DesktopConnectionConfigInput): Promise<void> => {
      await window.hermesDesktop.saveConnectionConfig(payload)
    },
    onNotice: notify
  })

  const [lastTest, setLastTest] = useState<null | string>(null)
  const [sshHostSuggestions, setSshHostSuggestions] = useState<string[]>([])
  const [sshCustomHost, setSshCustomHost] = useState(false)
  const sshResolveSeq = useRef(0)
  const sshTestSeq = useRef(0)
  const saveSeq = useRef(0)
  const saveOwner = useRef<number | null>(null)
  const signingSeq = useRef(0)
  const contextSeq = useRef(0)
  const registry = useStore($connectionsRegistry)
  const activeConnectionId = useStore($activeConnectionId)

  useEffect(() => {
    void refreshConnectionsRegistry().catch(err => notifyError(err, g.failedLoad))
  }, [g.failedLoad])

  // Read here rather than in the row, so the flag is in hand by the time the
  // loading skeleton gives way and the toggle paints its real state.
  const keychainEncryption = useKeychainEncryption()

  const acceptSavedConfig = (config: GatewaySettingsState): void => {
    const normalized = normalizeGatewaySettingsState(config, window.hermesDesktop?.remoteOnlyBackend)

    // A saved sign-in can still hold the token of the gateway saved before it, and an env-owned remote
    // takes its token from the environment: neither is a token for this address.
    const ownsToken = normalized.remoteAuthMode === 'token' && !normalized.envOverride

    setState(normalized)
    remote.reset({
      url: normalized.remoteUrl,
      authMode: normalized.remoteAuthMode,
      oauthConnected: normalized.remoteOauthConnected,
      tokenSet: ownsToken && normalized.remoteTokenSet,
      tokenPreview: ownsToken ? normalized.remoteTokenPreview : null
    })
  }

  // When set, the plain-text opt-in dialog is open; `apply` remembers whether
  // the gated action was Save-for-restart (false) or Save-and-reconnect (true)
  // so confirm resumes the right one.
  const [plainTextConfirm, setPlainTextConfirm] = useState<null | { apply: boolean }>(null)

  // --- Hermes Cloud (cloud mode) state ---
  // Accounts and machines live on the gateway (CloudModePanel); this page keeps only the saved-row
  // switch and its re-auth: a pending browser sign-in and which row is mid-connect.
  const [cloudBrowserPending, setCloudBrowserPending] = useState(false)
  const [cloudConnectingId, setCloudConnectingId] = useState<null | string>(null)

  useEffect(() => {
    let cancelled = false
    const desktop = window.hermesDesktop

    if (!desktop?.getConnectionConfig) {
      setLoading(false)

      return () => void (cancelled = true)
    }

    setLoading(true)

    desktop
      .getConnectionConfig(null)
      .then(config => {
        if (cancelled) {
          return
        }

        acceptSavedConfig(config)
      })
      .catch(err => notifyError(err, g.failedLoad))
      .finally(() => {
        if (!cancelled) {
          setLoading(false)
        }
      })

    return () => void (cancelled = true)
    // eslint-disable-next-line react-hooks/exhaustive-deps -- load once on mount; copy is stable
  }, [])

  // Debounced probe of the entered remote URL. Only runs in remote mode with a
  // syntactically plausible URL. The probe result drives whether we render the
  // OAuth login button or the session-token entry box. The effective auth mode
  // prefers a fresh probe result over the saved value.
  const trimmedUrl = coerceRemoteUrlScheme(state.remoteUrl)

  // A saved cloud connection's gateway session can lapse while the app sits
  // on a local-primary device — the dial then rejects with a reauth-shaped
  // error whose copy points here ("Open Settings → Gateway and sign in
  // again"), yet nothing else in Settings re-authenticates a cloud row. Run
  // the one recovery that exists for this state — drop the lapsed bearer,
  // ensure the portal session (browser sign-in, with Copy link / Cancel while
  // pending), exchange for the agent — then retry the switch once. A cancelled
  // browser sign-in ends quietly; everything else stays a plain failed switch.
  const selectSavedCloudWithReauth = async (id: string, dashboardUrl?: string) => {
    try {
      await selectConnection(id)
    } catch (error) {
      if (!isGatewayReauthRequired(error)) {
        throw error
      }

      const desktop = window.hermesDesktop

      // Cloud registry URLs are the persisted agent dashboardUrl. Keep saved
      // rows usable without discovery, but never run the cascade against ''.
      if (!desktop?.cloud || !dashboardUrl) {
        throw error
      }

      const outcome = await reestablishCloudAgentSession(desktop, dashboardUrl, {
        onBrowserSignIn: setCloudBrowserPending
      })

      if (outcome === 'cancelled') {
        return
      }

      if (outcome !== 'connected') {
        notify({
          kind: 'warning',
          title: t.boot.failure.signInIncompleteTitle,
          message: t.boot.failure.browserSignInIncompleteMessage
        })

        throw error
      }

      await selectConnection(id)
    }
  }

  const activateSavedCloud = async (id: string, dashboardUrl?: string) => {
    setCloudConnectingId(id)

    try {
      await selectSavedCloudWithReauth(id, dashboardUrl)
    } catch (err) {
      notifyError(err, g.cloudConnectFailed)
    } finally {
      setCloudConnectingId(null)
    }
  }

  useEffect(() => {
    // One-directional: a saved host that isn't in the suggestions must render
    // the free-text input (rehydration). Never force custom OFF here — that
    // instantly snapped the just-clicked-Custom (empty-host) input back to the
    // dropdown, making a raw-IP host impossible to type. The way back to the
    // dropdown is the input's onBlur (empty host + suggestions).
    if (state.sshHost && !sshHostSuggestions.includes(state.sshHost)) {
      setSshCustomHost(true)
    }
  }, [state.sshHost, sshHostSuggestions])

  useEffect(() => {
    if (state.mode !== 'ssh' || !window.hermesDesktop?.sshConfigHosts) {
      return
    }

    let cancelled = false
    void window.hermesDesktop
      .sshConfigHosts()
      .then(result => {
        if (!cancelled) {
          setSshHostSuggestions(result.hosts)
        }
      })
      .catch(() => {
        if (!cancelled) {
          setSshHostSuggestions([])
        }
      })

    return () => void (cancelled = true)
  }, [state.mode])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- monotonic request-sequence counters, not an atom mirror
  useEffect(() => {
    contextSeq.current += 1
    sshTestSeq.current += 1
    saveSeq.current += 1
    signingSeq.current += 1
    setLastTest(null)
  }, [
    state.mode,
    remote.credentials.url,
    remote.credentials.token,
    remote.credentials.authMode,
    state.sshHost,
    state.sshUser,
    state.sshPort,
    state.sshKeyPath,
    state.sshRemoteHermesPath,
    state.sshRemoteProfile
  ])

  const payload = (allowPlainTextToken?: boolean): DesktopConnectionConfigInput => ({
    ...(state.mode === 'remote'
      ? remote.payload
      : {
          mode: state.mode,
          remoteAuthMode: state.remoteAuthMode,
          remoteUrl: coerceRemoteUrlScheme(state.remoteUrl),
          sshHost: state.sshHost.trim(),
          // Send an explicit '' for cleared fields. Main merges with `??`, so
          // `undefined` means "inherit the saved value" and a cleared Identity
          // file (or User) could never be removed once saved: the form kept
          // refilling the stale path, and the stale key path made the v1 SSH
          // route's identity differ from the registered gateway's, leaving
          // the window unscoped.
          sshUser: state.sshUser.trim(),
          sshPort: state.sshPort,
          sshKeyPath: state.sshKeyPath.trim(),
          sshRemoteHermesPath: state.sshRemoteHermesPath.trim(),
          // A blank clears an existing remote-profile mapping.
          sshRemoteProfile: state.sshRemoteProfile.trim()
        }),
    ...(allowPlainTextToken ? { allowPlainTextToken: true } : {})
  })

  // A pending Save/Apply would write a NEW token to disk in plain text when
  // we're on a remote-like connection using token auth, the user typed a token,
  // and this machine has no OS keyring (safeStorage unavailable). In that case
  // we must get an explicit opt-in before persisting.
  const wouldPersistPlainTextToken =
    state.mode === 'remote' &&
    remote.credentials.authMode === 'token' &&
    Boolean(remote.credentials.token.trim()) &&
    state.secureTokenStorage === false

  const performSave = async (apply: boolean, allowPlainTextToken: boolean): Promise<void> => {
    const seq = ++saveSeq.current
    saveOwner.current = seq
    setSaving(true)

    try {
      const next = apply
        ? await window.hermesDesktop.applyConnectionConfig(payload(allowPlainTextToken))
        : await window.hermesDesktop.saveConnectionConfig(payload(allowPlainTextToken))

      if (seq !== saveSeq.current) {
        return
      }

      acceptSavedConfig(next)
      notify({
        kind: 'success',
        title: apply ? g.restartingTitle : g.savedTitle,
        message: apply ? g.restartingMessage : g.savedMessage
      })
    } catch (err) {
      if (seq !== saveSeq.current) {
        return
      }

      // The plain-text opt-in path runs inside ConfirmDialog's onConfirm, which
      // keeps the dialog open with an inline error when it throws — rethrow a
      // readable message there so a failed save can't play the success beat.
      if (allowPlainTextToken) {
        throw new Error(readableError(err, apply ? g.applyFailed : g.saveFailed).message)
      }

      const sshError = err && typeof err === 'object' && 'sshError' in err ? String(err.sshError) : ''

      const errors = {
        'auth-failed': g.sshErrAuth,
        'hermes-not-found': g.sshErrNotInstalled,
        'host-key-changed': g.sshErrHostKey,
        'interactive-auth': g.sshErrInteractiveAuth,
        timeout: g.sshErrTimeout,
        unreachable: g.sshErrUnreachable,
        'unsupported-platform': g.sshErrPlatform,
        'update-required': g.sshErrUpdateRequired
      }

      if (state.mode === 'ssh' && sshError) {
        notify({
          kind: 'error',
          title: apply ? g.applyFailed : g.saveFailed,
          message: (errors as Record<string, string>)[sshError] || readableError(err, g.sshErrUnknown).message
        })
      } else {
        notifyError(err, apply ? g.applyFailed : g.saveFailed)
      }
    } finally {
      // A stale response cannot replace the draft, but its request must release busy state.
      if (seq === saveOwner.current) {
        saveOwner.current = null
        setSaving(false)
      }
    }
  }

  const save = async (apply: boolean): Promise<void> => {
    if (state.mode === 'remote' && !remote.canCommit) {
      notify({
        kind: 'warning',
        title: g.incompleteTitle,
        message: remote.credentials.authMode === 'oauth' ? g.incompleteSignIn : g.incompleteToken
      })

      return
    }

    // Defer to the opt-in dialog; confirm resumes with allowPlainTextToken.
    if (wouldPersistPlainTextToken) {
      setPlainTextConfirm({ apply })

      return
    }

    await performSave(apply, false)
  }

  const resolveSshHost = async (host: string) => {
    if (!host || !window.hermesDesktop?.sshResolveHost) {
      return
    }

    const seq = ++sshResolveSeq.current

    try {
      const resolved = await window.hermesDesktop.sshResolveHost(host)

      if (seq !== sshResolveSeq.current) {
        return
      }

      setState(current => enrichSelectedSshHost(current, host, resolved))
    } catch {
      return
    }
  }

  const selectHost = (value: string) => {
    if (value === SSH_HOST_CUSTOM) {
      setSshCustomHost(true)
      setState(current => selectSshHost(current, ''))

      return
    }

    setSshCustomHost(false)
    setState(current => selectSshHost(current, value))
    void resolveSshHost(value)
  }

  const testSsh = async () => {
    const seq = ++sshTestSeq.current

    if (!state.sshHost.trim()) {
      notify({ kind: 'warning', title: g.incompleteTitle, message: g.sshIncompleteHost })

      return
    }

    setTesting(true)
    setLastTest(null)

    try {
      const result = await window.hermesDesktop.testConnectionConfig(payload())

      if (seq !== sshTestSeq.current) {
        return
      }

      if (!result.reachable) {
        const errors = {
          'auth-failed': g.sshErrAuth,
          'hermes-not-found': g.sshErrNotInstalled,
          'host-key-changed': g.sshErrHostKey,
          'interactive-auth': g.sshErrInteractiveAuth,
          timeout: g.sshErrTimeout,
          unreachable: g.sshErrUnreachable,
          'unsupported-platform': g.sshErrPlatform,
          'update-required': g.sshErrUpdateRequired,
          unknown: g.sshErrUnknown
        }

        // An unclassified failure carries its own cause (the remote probe's error); the generic copy would hide it.
        throw new Error(
          (result.sshError && result.sshError !== 'unknown' && errors[result.sshError]) ||
            result.error ||
            g.sshErrUnknown
        )
      }

      const message = g.sshReachable(result.host || state.sshHost, result.remotePlatform || '?')
      setLastTest(message)
      notify({ kind: 'success', title: g.reachableTitle, message })
    } catch (err) {
      if (seq === sshTestSeq.current) {
        notifyError(err, g.testFailed)
      }
    } finally {
      if (seq === sshTestSeq.current) {
        setTesting(false)
      }
    }
  }

  if (loading) {
    return (
      <SettingsSkeleton
        sections={[
          { heading: true, rows: 3 },
          { heading: true, rows: 3 }
        ]}
      />
    )
  }

  if (!window.hermesDesktop?.getConnectionConfig) {
    return <EmptyState description={g.unavailableDesc} title={g.unavailableTitle} />
  }

  return (
    <SettingsContent bare={embedded}>
      {embedded || standalone ? null : redesign ? (
        <SettingsPageDescription>{pages.intro.gateways}</SettingsPageDescription>
      ) : (
        <div className="mb-5">
          <div className="flex items-center gap-2 text-[length:var(--conversation-text-font-size)] font-medium">
            <Globe className="size-4 text-muted-foreground" />
            {g.title}
            {state.envOverride ? <Pill tone="primary">{g.envOverride}</Pill> : null}
          </div>
          <p className="mt-2 max-w-2xl text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-tertiary)">
            {g.intro}
          </p>
        </div>
      )}

      <SettingsOverview>
        {state.envOverride ? (
          <div
            className={cn(
              'flex items-start gap-2 bg-destructive/10 px-3 py-2.5 text-[length:var(--conversation-caption-font-size)] text-destructive',
              redesign ? 'rounded-ds-card' : 'mb-5 rounded-xl border border-destructive/30'
            )}
            data-slot="alert"
          >
            <AlertCircle className="mt-0.5 size-4 shrink-0" />
            <div>
              <div className="font-medium">{g.envOverrideTitle}</div>
              <div className="mt-1 leading-5">{g.envOverrideDesc}</div>
            </div>
          </div>
        ) : null}

        <GatewayModeSection
          disabled={state.envOverride}
          mode={state.mode}
          onSelect={mode => setState(current => ({ ...current, mode }))}
        />

        {/* Hermes Cloud: the Nous account the gateway holds, its machines and the saved Cloud rows.
          Replaces the URL/token form while in cloud mode. */}
        {state.mode === 'cloud' && !state.envOverride ? (
          <CloudModePanel
            activeConnectionId={activeConnectionId}
            connectingId={cloudConnectingId}
            connections={registry?.connections ?? []}
            onUse={(id, url) => void activateSavedCloud(id, url)}
            pending={cloudBrowserPending ? <CloudSignInPendingRow copy={g} /> : null}
          />
        ) : null}

        {/* An env-pinned remote (HERMES_DESKTOP_REMOTE_URL) still renders this
          block: the override pins the URL/mode, but the browser SESSION is not
          env-owned — docs promise "you still sign in from the Gateway settings
          panel" (user-guide/desktop.md). Hiding it left a lapsed session with
          no sign-in anywhere in Settings, and the boot-recovery card routes
          every remote failure here, so "Use local gateway" became the only way
          back in (#114856). The URL input and Save/Test stay env-gated. */}
        {state.mode === 'remote' ? (
          <SettingsCard classicClassName="mt-5" className="portal-connection-panel">
            <RemoteSetupFields disabled={saving} setup={remote} urlDisabled={state.envOverride} />
            {remote.credentials.authMode === 'token' && state.remoteTokenPlainText ? (
              <div className="mt-2 text-sm text-destructive">
                <div className="font-medium">{g.plainTextStoredTitle}</div>
                <div>{g.plainTextStoredDesc}</div>
              </div>
            ) : null}
          </SettingsCard>
        ) : null}

        {state.mode === 'ssh' && !state.envOverride ? (
          <SettingsCard classicClassName="mt-5 grid gap-1" className="portal-connection-panel">
            {sshHostSuggestions.length > 0 && !sshCustomHost ? (
              <ListRow
                action={
                  <Select
                    onValueChange={selectHost}
                    // Only report an actual host here. Leaving the value at the
                    // empty string shows the placeholder; using SSH_HOST_CUSTOM
                    // while the dropdown is still rendered would make the FIRST
                    // "Custom" click a no-op (Radix suppresses onValueChange when
                    // a controlled value doesn't change), so the custom-host
                    // input would never mount without a round-trip through
                    // another option.
                    value={sshHostSuggestions.includes(state.sshHost) ? state.sshHost : ''}
                  >
                    <SelectTrigger className={cn('h-8', CONTROL_TEXT)}>
                      <SelectValue placeholder={g.sshHostPick} />
                    </SelectTrigger>
                    <SelectContent>
                      {sshHostSuggestions.map(host => (
                        <SelectItem key={host} value={host}>
                          {host}
                        </SelectItem>
                      ))}
                      <SelectItem value={SSH_HOST_CUSTOM}>{g.sshHostCustom}</SelectItem>
                    </SelectContent>
                  </Select>
                }
                description={g.sshHostPickDesc}
                title={g.sshHostPickTitle}
              />
            ) : (
              <ListRow
                action={
                  <Input
                    autoFocus={sshCustomHost}
                    className={cn('h-8', CONTROL_TEXT)}
                    onBlur={() => {
                      // Empty host on blur with suggestions available = the user backed
                      // out of Custom; return to the dropdown.
                      if (!state.sshHost.trim() && sshHostSuggestions.length > 0) {
                        setSshCustomHost(false)

                        return
                      }

                      void resolveSshHost(state.sshHost)
                    }}
                    onChange={event => setState(current => selectSshHost(current, event.target.value))}
                    value={state.sshHost}
                  />
                }
                description={g.sshHostDesc}
                title={g.sshHostTitle}
              />
            )}
            <ListRow
              action={
                <Input
                  className={cn('h-8', CONTROL_TEXT)}
                  onChange={event => setState(current => ({ ...current, sshUser: event.target.value }))}
                  placeholder={g.sshUserPlaceholder}
                  value={state.sshUser}
                />
              }
              description={g.sshUserDesc}
              title={g.sshUserTitle}
            />
            <ListRow
              action={
                <Input
                  className={cn('h-8', CONTROL_TEXT)}
                  inputMode="numeric"
                  onChange={event =>
                    setState(current => ({
                      ...current,
                      sshPort: event.target.value ? Number(event.target.value) : null
                    }))
                  }
                  placeholder="22"
                  value={state.sshPort ?? ''}
                />
              }
              description={g.sshPortDesc}
              title={g.sshPortTitle}
            />
            <ListRow
              action={
                <Input
                  className={cn('h-8 font-mono', CONTROL_TEXT)}
                  onChange={event => setState(current => ({ ...current, sshKeyPath: event.target.value }))}
                  value={state.sshKeyPath}
                />
              }
              description={g.sshKeyDesc}
              title={g.sshKeyTitle}
            />
            <ListRow
              action={
                <Input
                  className={cn('h-8 font-mono', CONTROL_TEXT)}
                  onChange={event => setState(current => ({ ...current, sshRemoteHermesPath: event.target.value }))}
                  placeholder={g.sshHermesPathPlaceholder}
                  value={state.sshRemoteHermesPath}
                />
              }
              description={g.sshHermesPathDesc}
              title={g.sshHermesPathTitle}
            />
          </SettingsCard>
        ) : null}

        {lastTest ? <div className={cn('text-xs text-primary', !redesign && 'mt-4')}>{lastTest}</div> : null}

        {/* Test/Save apply to local + remote. Cloud connects via the agent picker
          above (which applies a cloud connection on select), so its only
          bottom-row action would be redundant — hidden in cloud mode. */}
        {state.mode !== 'cloud' ? (
          <GatewayConnectionActions
            embedded={embedded}
            envOverride={state.envOverride}
            mode={state.mode}
            onSave={apply => void save(apply)}
            onTestRemote={() => void remote.test()}
            onTestSsh={() => void testSsh()}
            redesign={redesign}
            remoteCanTest={remote.canTest}
            remoteTesting={remote.testing}
            saving={saving}
            sshHost={state.sshHost}
            testing={testing}
          />
        ) : null}

        {embedded ? null : <GatewayPageTail keychain={keychainEncryption} standalone={standalone} />}
      </SettingsOverview>

      {/* Plain-text token opt-in: gated when secure storage is unavailable and a
          new token would be persisted. Confirm resumes the remembered save/apply. */}
      <ConfirmDialog
        confirmLabel={g.plainTextConfirmAction}
        description={g.plainTextConfirmDesc}
        destructive
        onClose={() => setPlainTextConfirm(null)}
        onConfirm={async () => {
          if (!plainTextConfirm) {
            return
          }

          await performSave(plainTextConfirm.apply, true)
        }}
        open={plainTextConfirm !== null}
        title={g.plainTextConfirmTitle}
      />
    </SettingsContent>
  )
}

/** Token encryption at rest and the gateway log shortcut. */
function GatewayDiagnosticsRows({ keychain }: { keychain: ReturnType<typeof useKeychainEncryption> }) {
  const { t } = useI18n()
  const g = t.settings.gateway

  return (
    <>
      <KeychainEncryptionSetting keychain={keychain} />
      <ListRow
        action={
          <Button onClick={() => void window.hermesDesktop?.revealLogs()} size="sm" variant="textStrong">
            <FileText />
            {g.openLogs}
          </Button>
        }
        description={g.diagnosticsDesc}
        id={settingElementId(SETTING_IDS.gateway.diagnostics)}
        title={g.diagnostics}
      />
    </>
  )
}

/** This computer (HADESK-627): whether agents on another machine may act on this one. The owner is
 *  the window's own connection — a local one hides the row, as it always has. */
function ThisComputerSection() {
  const connection = useStore($connection)
  const profile = useStore($activeGatewayProfile)

  return <AgentUserDeviceSetting owner={{ connectionId: connection?.connectionId || 'local', profile }} />
}

interface GatewayPageTailProps {
  keychain: ReturnType<typeof useKeychainEncryption>
  /** A subpage view: only the diagnostics, never the registry editors. */
  standalone: boolean
}

/** Below the connection form: diagnostics, then the saved-connections registry and managed updates. */
function GatewayPageTail({ keychain, standalone }: GatewayPageTailProps) {
  const { t } = useI18n()
  const redesign = usePortalShell()
  const webAccessAvailable = useWebAccessAvailable()
  const autostartShown = useGatewayAutostartShown()

  return redesign ? (
    standalone ? (
      <SettingsCard>
        <GatewayDiagnosticsRows keychain={keychain} />
      </SettingsCard>
    ) : (
      /* Redesign (856:5142, HADESK-627): This computer follows the Machines card and the page closes
         on Advanced — keychain, diagnostics, managed SSH updates and the fleet-wide update. */
      <ConnectionsRegistrySection
        advanced={
          <>
            <SettingsCard>
              <GatewayDiagnosticsRows keychain={keychain} />
            </SettingsCard>
            <ManagedUpdatesSection />
          </>
        }
        afterMachines={
          <>
            <ThisComputerSection />
            {/* The hidden rail drops its Web access destination; this keeps the pane one click away. */}
            {webAccessAvailable && (
              <SettingsCard>
                <SettingsLinkRow
                  description={t.settings.gateway.webAccess.intro}
                  onClick={() => requestRoute('/settings?tab=web-access')}
                  title={t.settings.gateway.webAccess.title}
                />
              </SettingsCard>
            )}
          </>
        }
      />
    )
  ) : (
    <>
      {/* Classic only (the redesign shows it under System); parity with settings-manifest (local active target). */}
      {autostartShown ? (
        <div className="mt-5" id={settingElementId(SETTING_IDS.gateway.gatewayAutostart)}>
          <GatewayAutostartSetting />
        </div>
      ) : null}
      <div className="mt-6 grid gap-1">
        <GatewayDiagnosticsRows keychain={keychain} />
      </div>
      {/* Preserve the full legacy page outside subpage navigation, without
        mounting registry editors in connection-only or recovery views. */}
      {/* Classic has no agent pages: the agent it is talking to gets its row on the primary gateway page. */}
      <ThisComputerSection />
      {standalone ? null : (
        <>
          <ConnectionsRegistrySection />
          {/* Per-connection driver for the transactional managed SSH update
            engine (#95942). Renders only when SSH sources are registered and
            the Electron main exposes connections.updateManaged. */}
          <ManagedUpdatesSection />
        </>
      )}
    </>
  )
}
