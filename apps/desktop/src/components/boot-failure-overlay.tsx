import { useStore } from '@nanostores/react'
import { Dialog as DialogPrimitive } from 'radix-ui'
import { type ComponentProps, lazy, type ReactNode, Suspense, useEffect, useState } from 'react'

import { CloudSignInPendingStrip } from '@/app/settings/cloud-sign-in-pending'
import { LocalAgentRecovery, useLocalAgentHeld } from '@/components/local-agent/local-agent-recovery'
import { $firstRunRemoteSetupOpen } from '@/components/shell-modal-hosts'
import { Button } from '@/components/ui/button'
import { DialogCloseButton } from '@/components/ui/dialog'
import { ErrorIcon } from '@/components/ui/error-state'
import { Loader } from '@/components/ui/loader'
import { LogView } from '@/components/ui/log-view'
import type { DesktopConnectionConfig, DesktopOauthLoginResult } from '@/global'
import { useI18n } from '@/i18n'
import { WEBAPP_LAUNCH_REQUIRED } from '@/lib/browser-launch-session'
import { reestablishCloudAgentSession } from '@/lib/cloud-agent-session'
import { DESKTOP_DOCS_URL, ROLLBACK_DOCS_URL, STORAGE_RECOVERY_DOCS_URL } from '@/lib/docs'
import { openExternalLink } from '@/lib/external-link'
import { hostHas } from '@/lib/host-capabilities'
import { ChevronLeft, ExternalLink, FileText, Loader2, LogIn, RefreshCw, SlidersHorizontal, Wrench } from '@/lib/icons'
import { $desktopBoot, type DesktopBootState, triggerInPlaceBootRetry } from '@/store/boot'
import { startStoppedGateway } from '@/store/gateway-stopped'
import { notify, notifyError } from '@/store/notifications'
import { $desktopOnboarding } from '@/store/onboarding'
import { clearRemoteLaunchPicture } from '@/store/remote-launch'
import { clearAllSidebarSnapshots } from '@/store/sidebar-snapshot'

import { classifyLocalBootFailure, type LocalBootFailureCopy, localBootFailureCopy, plainBootFailureCopy } from './boot-failure-cause'
import { BootFailureModal } from './boot-failure-modal'
import type { RemoteReauth } from './boot-failure-reauth'
import {
  deriveProviderShape,
  isRemoteConfig,
  isRemoteReauthFailure,
  signInLabel,
  sshBootFailureHeadline
} from './boot-failure-reauth'

// The recovery "Gateway settings" view embeds the real Settings → Gateway panel
// (identical URL/auth/test/save controls — no parallel form to drift). Lazy so
// it stays out of the always-mounted overlay's bundle until opened.
const GatewaySettings = lazy(() =>
  import('@/app/settings/gateway-settings').then(module => ({ default: module.GatewaySettings }))
)

type BusyAction = 'local' | 'repair' | 'retry' | 'signin' | null
type RecoveryView = 'connect' | 'recovery'
type RecoveryVariant = ComponentProps<typeof Button>['variant']

interface RecoveryAction {
  key: string
  label: string
  onClick: () => void
  icon?: ReactNode
  variant?: RecoveryVariant
  busy?: Exclude<BusyAction, null>
}

interface RecoveryActionsInput {
  bootError: string | null
  bundled: boolean
  canManageGateway: boolean
  cloudDown: boolean
  copy: ReturnType<typeof useI18n>['t']['boot']['failure']
  label: string
  onOpenSettings: () => void
  onRepair: () => void
  onRetry: () => void
  onSignIn: () => void
  /** The machine's gateway was stopped there: start it, then retry. */
  onStartGateway: (() => void) | null
  onSwitchLocal: () => void
  remoteFailure: boolean
  remoteReauth: RemoteReauth | null
  startGatewayLabel: string
}

function resolveRecoveryActions(input: RecoveryActionsInput): { actions: RecoveryAction[]; hint: string } {
  const { canManageGateway, copy } = input

  const settingsAction: RecoveryAction = {
    key: 'settings',
    label: copy.gatewaySettings,
    onClick: input.onOpenSettings,
    icon: <SlidersHorizontal />
  }

  const retryAction: RecoveryAction = {
    key: 'retry',
    label: copy.retry,
    onClick: input.onRetry,
    icon: <RefreshCw />,
    busy: 'retry'
  }

  const localAction: RecoveryAction = {
    key: 'local',
    label: copy.useLocalGateway,
    onClick: input.onSwitchLocal,
    variant: 'secondary',
    busy: 'local'
  }

  if (input.remoteReauth) {
    const signInAction: RecoveryAction = {
      key: 'signin',
      label: copy.signOutAndSignIn,
      onClick: input.onSignIn,
      icon: <LogIn />,
      busy: 'signin'
    }

    return canManageGateway
      ? {
          actions: [signInAction, { ...settingsAction, variant: 'secondary' }, localAction],
          hint: copy.remoteSignInHint(input.label)
        }
      : { actions: [signInAction], hint: '' }
  }

  if (input.cloudDown) {
    const portalAction: RecoveryAction = {
      key: 'portal',
      label: copy.cloudDownCheckPortal,
      onClick: () => openExternalLink('https://portal.nousresearch.com'),
      icon: <ExternalLink />
    }

    const discordAction: RecoveryAction = {
      key: 'discord',
      label: copy.cloudDownDiscord,
      onClick: () => openExternalLink('https://discord.gg/NousResearch'),
      variant: 'ghost'
    }

    return {
      actions: canManageGateway
        ? [
            portalAction,
            localAction,
            { ...retryAction, variant: 'secondary' },
            discordAction,
            { ...settingsAction, variant: 'ghost' }
          ]
        : [portalAction, { ...retryAction, variant: 'secondary' }, discordAction],
      hint: copy.cloudDownHint
    }
  }

  if (input.onStartGateway) {
    const startAction = { ...retryAction, key: 'start-gateway', label: input.startGatewayLabel, onClick: input.onStartGateway }

    return canManageGateway
      ? { actions: [startAction, { ...settingsAction, variant: 'secondary' }, localAction], hint: '' }
      : { actions: [startAction], hint: '' }
  }

  if (!canManageGateway) {
    return { actions: [retryAction], hint: '' }
  }

  if (input.remoteFailure) {
    return {
      actions: [settingsAction, { ...retryAction, variant: 'secondary' }, localAction],
      hint: copy.remoteFailureHint
    }
  }

  const cause = classifyLocalBootFailure(input.bootError)

  // Neither Retry nor Repair changes what is in the chat database, so the way back leads.
  if (cause === 'savedState' || cause === 'storageCorrupt') {
    const guideAction: RecoveryAction = {
      key: 'saved-state-guide',
      label: copy.savedStateGuide,
      onClick: () => openExternalLink(cause === 'savedState' ? ROLLBACK_DOCS_URL : STORAGE_RECOVERY_DOCS_URL),
      icon: <ExternalLink />
    }

    return {
      actions: [guideAction, { ...retryAction, variant: 'secondary' }, { ...settingsAction, variant: 'ghost' }],
      hint: cause === 'savedState' ? copy.savedStateHint : ''
    }
  }

  const damagedPayload = input.bundled && cause === 'installMissing'

  const fixAction: RecoveryAction | null = damagedPayload
    ? {
        key: 'reinstall',
        label: copy.reinstallApp,
        onClick: () => openExternalLink(DESKTOP_DOCS_URL),
        icon: <ExternalLink />,
        variant: 'secondary'
      }
    : input.bundled
      ? null
      : {
          key: 'repair',
          label: copy.repairInstall,
          onClick: input.onRepair,
          icon: <Wrench />,
          variant: 'secondary',
          busy: 'repair'
        }

  return {
    actions: [retryAction, ...(fixAction ? [fixAction] : []), { ...settingsAction, variant: 'ghost' }],
    hint: damagedPayload ? copy.bundledReinstallHint : input.bundled ? '' : copy.repairHint
  }
}

// A remote gateway whose access cookie has lapsed (e.g. the dashboard
// restarted on the remote box) boots into this overlay with a reauth-shaped
// error. The local-recovery buttons (Retry resets the local bootstrap latch;
// Repair re-runs the installer) are no-ops for that case — the only fix is to
// re-establish the remote session. The detection + copy helpers live in
// ./boot-failure-reauth so they're unit-testable without a React render.

/** What the app shows over a failed startup: sign-in instructions for a signed-out Webapp tab,
 * recovery steps for everything else. */
export function StartupOverlay() {
  const error = useStore($desktopBoot).error

  return error?.includes(WEBAPP_LAUNCH_REQUIRED) ? <WebappSignInOverlay /> : <BootFailureOverlay />
}

/** A Webapp tab without a valid sign-in. The service is running, so there is nothing to recover or
 * dismiss: only hermes webapp signs the tab in. */
function WebappSignInOverlay() {
  const copy = useI18n().t.boot.failure

  return (
    <BootFailureModal onDismiss={() => undefined}>
      <div className="relative w-full max-w-[40rem] overflow-hidden rounded-xl border border-(--stroke-nous) bg-(--ui-chat-bubble-background) shadow-nous">
        <div className="flex items-start gap-3 px-5 py-4">
          <LogIn className="mt-0.5 size-5" />
          <div>
            <DialogPrimitive.Title asChild>
              <h2 className="text-[0.9375rem] font-semibold tracking-tight">{copy.webappTitle}</h2>
            </DialogPrimitive.Title>
            <p className="mt-1 text-[0.8125rem] leading-5 text-(--ui-text-tertiary)">{copy.webappDescription}</p>
          </div>
        </div>
      </div>
    </BootFailureModal>
  )
}

function recoveryPresentation(
  t: ReturnType<typeof useI18n>['t'],
  boot: DesktopBootState,
  config: DesktopConnectionConfig | null,
  remoteOnly: boolean,
  reauth: RemoteReauth | null,
  localHeld: boolean
) {
  const copy = t.boot.failure
  const failureCopy: LocalBootFailureCopy = config?.mode === 'ssh'
    ? { headline: sshBootFailureHeadline(config, boot.error, t.settings.gateway, boot.errorKind), rawDetail: null }
    : remoteOnly
      ? plainBootFailureCopy(boot.error || copy.title)
      : localBootFailureCopy(boot.error, t.boot.causes)

  if (reauth) {
    return { failureCopy, title: copy.remoteTitle, description: copy.remoteDescription }
  }

  if (boot.errorKind === 'gateway-stopped') {
    const stopped = { headline: t.boot.errors.gatewayStoppedDetail, rawDetail: null }

    return { failureCopy: stopped, title: t.boot.errors.gatewayStopped(''), description: null }
  }

  if (boot.isCloudBackendDown) {
    return { failureCopy, title: copy.cloudDownTitle, description: copy.cloudDownDescription }
  }

  const description = remoteOnly && !localHeld
    ? (config?.envOverride ? t.settings.gateway.envOverrideTitle : t.install.remoteSetupDesc)
    : copy.description

  return { failureCopy, title: copy.title, description }
}

// The full settings pane includes local fallbacks. Light reuses its first-run
// form instead, unless the launch environment owns the connection.
function recoveryActionsForHost(input: RecoveryActionsInput, remoteOnly: boolean, config: DesktopConnectionConfig | null, connectLabel: string) {
  if (!remoteOnly) {
    return resolveRecoveryActions(input)
  }

  const recovery = resolveRecoveryActions({ ...input, canManageGateway: false })

  if (input.canManageGateway && config && !config.envOverride) {
    recovery.actions.push({
      key: 'connect',
      label: connectLabel,
      onClick: () => $firstRunRemoteSetupOpen.set(true),
      variant: 'secondary'
    })
  }

  return recovery
}

export function BootFailureOverlay() {
  const boot = useStore($desktopBoot)
  const remoteOnly = window.hermesDesktop?.remoteOnlyBackend === true
  const localHeld = useLocalAgentHeld()
  const editingRemote = useStore($firstRunRemoteSetupOpen)
  const onboarding = useStore($desktopOnboarding)
  const { t } = useI18n()
  const [busy, setBusy] = useState<BusyAction>(null)
  const [logs, setLogs] = useState<string[]>([])
  const [showLogs, setShowLogs] = useState(false)
  const [remoteReauth, setRemoteReauth] = useState<RemoteReauth | null>(null)
  const [connectionConfig, setConnectionConfig] = useState<DesktopConnectionConfig | null>(null)
  // A remote/cloud backend that failed to boot is fixable from gateway settings,
  // so the escape hatch earns emphasis (local failures keep it as a quiet ghost).
  const [remoteFailure, setRemoteFailure] = useState(false)
  // A bundled install (payload ships in-app) has no installer to repair with.
  // Read from the bootstrap state snapshot so Repair is never offered there;
  // "Reinstall the app" replaces it only when the payload itself is damaged.
  const [bundled, setBundled] = useState(false)
  // Swap the card body to the embedded Gateway settings panel in place of routing
  // to the full Settings page (keeps the user on the recovery surface, no z-index
  // juggling, no second connection form to maintain).
  const [view, setView] = useState<RecoveryView>('recovery')
  // A Hermes Cloud browser sign-in started from this card is pending.
  const [cloudBrowserPending, setCloudBrowserPending] = useState(false)
  // Dismissal hides the modal only. The latched boot error stays so recovery
  // can return, and a later clear or a different error shows the overlay again.
  const [dismissedError, setDismissedError] = useState<string | null>(null)

  const visible = Boolean(boot.error) && boot.error !== dismissedError && !boot.running
  // While first-run onboarding owns the picker/flow we let it surface its own
  // progress; the recovery overlay is for hard failures, which it covers via a
  // higher z-index regardless of onboarding state.
  const suppressed = onboarding.flow.status !== 'idle' && onboarding.flow.status !== 'error'

  useEffect(() => {
    setDismissedError(current => (boot.running || current !== boot.error ? null : current))
  }, [boot.error, boot.running])

  useEffect(() => {
    if (!visible) {
      return
    }

    void window.hermesDesktop
      ?.getRecentLogs()
      .then(res => setLogs(res.lines ?? []))
      .catch(() => undefined)
  }, [boot.error, visible])

  // Bundled installs carry their runtime as an immutable payload — repair
  // would re-run an installer that must never fire for them. Resolve the
  // artifact kind from the bootstrap snapshot, including failures before setup.
  useEffect(() => {
    if (!visible) {
      return
    }

    let cancelled = false

    void window.hermesDesktop
      ?.getBootstrapState()
      .then(snapshot => {
        if (!cancelled && snapshot) {
          setBundled(snapshot.bundled)
        }
      })
      .catch(() => undefined)

    return () => {
      cancelled = true
    }
  }, [boot.error, visible])

  // Resolve whether this boot failure is a remote-gateway reauth so we can
  // offer the actionable "Sign in" path instead of the local-only recovery
  // buttons. Runs whenever the overlay becomes visible.
  useEffect(() => {
    if (!visible) {
      setRemoteReauth(null)
      setConnectionConfig(null)
      setRemoteFailure(false)
      setView('recovery')

      return
    }

    let cancelled = false

    void (async () => {
      const desktop = window.hermesDesktop

      if (!desktop?.getConnectionConfig) {
        return
      }

      let config: DesktopConnectionConfig

      try {
        config = await desktop.getConnectionConfig()
      } catch {
        return
      }

      if (cancelled) {
        return
      }

      setConnectionConfig(config)
      setRemoteFailure(isRemoteConfig(config))

      if (!isRemoteReauthFailure(config, boot.error)) {
        return
      }

      // Best-effort probe for the provider shape so the button copy matches
      // what the user will see in the login window (password form vs OAuth
      // redirect). Probe failure just keeps the generic copy.
      let shape = deriveProviderShape(null)

      try {
        const probe = await desktop.probeConnectionConfig(config.remoteUrl)
        shape = deriveProviderShape(probe?.providers)
      } catch {
        // Generic copy is fine.
      }

      if (!cancelled) {
        setRemoteReauth({ url: config.remoteUrl, ...shape })
      }
    })()

    return () => {
      cancelled = true
    }
  }, [boot.error, visible])

  if (!visible || suppressed || (remoteOnly && editingRemote)) {
    return null
  }

  const canManageGateway = hostHas('gatewayManagement')

  const retry = async () => {
    setBusy('retry')

    if (!canManageGateway) {
      if (triggerInPlaceBootRetry()) {
        setBusy(null)

        return
      }

      window.location.reload()

      return
    }

    await window.hermesDesktop?.resetBootstrap().catch(() => undefined)
    window.location.reload()
  }

  const repair = async (): Promise<void> => {
    setBusy('repair')

    try {
      if (!window.hermesDesktop?.repairBootstrap) {
        throw new Error(t.boot.errors.ipcBridgeUnavailable)
      }

      const result = await window.hermesDesktop.repairBootstrap()

      // Main refuses repair on a bundled install (its stamp is authoritative;
      // our snapshot may be stale) — say what to do instead of the raw code.
      if (result?.error === 'bundled-immutable') {
        throw new Error(t.boot.failure.bundledReinstallHint)
      }

      if (!result?.ok) {
        throw new Error(result?.error || t.boot.errors.desktopBootFailed)
      }

      window.location.reload()
    } catch (error) {
      notifyError(error, t.boot.failure.repairInstall)
    } finally {
      setBusy(null)
    }
  }

  const switchToLocalGateway = async () => {
    setBusy('local')
    // Soft apply: tears down the primary and re-dials in place (shell stays).
    await window.hermesDesktop?.applyConnectionConfig({ mode: 'local' }).catch(() => undefined)
    setBusy(null)
  }

  // Clear this gateway's stale auth first, then re-establish it through the
  // connection's owning login flow. Hermes Cloud reuses its desktop session
  // (browser sign-in only when absent) and the per-agent token exchange;
  // generic remote gateways use native/embedded OAuth.
  // Reload after success so boot mints a fresh ticket against the new session.
  // The cloud ladder is shared with Settings (reestablishCloudAgentSession) so
  // the boot recovery and the in-Settings recovery cannot drift apart.
  const signInRemote = async () => {
    if (!remoteReauth) {
      return
    }

    setBusy('signin')

    try {
      const desktop = window.hermesDesktop

      let connected: boolean
      // Only the oauth arm reports a reason (DesktopOauthLoginResult.error);
      // the incomplete sign-in notice below surfaces it. The cloud ladder
      // reports an outcome, handled in its own branch.
      let error: string | undefined

      if (connectionConfig?.mode === 'cloud' && desktop?.cloud) {
        // The ladder drops this gateway's lapsed bearer itself — logging out
        // here as well would fire the IPC twice for the cloud path.
        const outcome = await reestablishCloudAgentSession(desktop, remoteReauth.url, {
          onBrowserSignIn: setCloudBrowserPending
        })

        // A Deny in the browser or Cancel sign-in is the user's choice: quiet.
        if (outcome === 'cancelled') {
          return
        }

        if (outcome === 'portal-incomplete') {
          // The Cloud sign-in happens in the default browser, not a window.
          notify({
            kind: 'warning',
            title: t.boot.failure.signInIncompleteTitle,
            message: t.boot.failure.browserSignInIncompleteMessage
          })

          return
        }

        connected = true
        clearRemoteLaunchPicture(true)
      } else {
        await desktop?.oauthLogoutConnectionConfig?.(remoteReauth.url)
        // Re-authenticating may land a different account on this gateway.
        clearAllSidebarSnapshots()
        clearRemoteLaunchPicture(true)

        const result: DesktopOauthLoginResult | undefined = await desktop?.oauthLoginConnectionConfig(remoteReauth.url)

        // A Deny in the browser is the user's choice: quiet.
        if (result?.cancelled) {
          return
        }

        connected = result?.connected === true
        error = result?.error
      }

      if (connected) {
        if (connectionConfig?.mode === 'cloud') {
          await desktop?.resetBootstrap().catch(() => undefined)
        }

        notify({ kind: 'success', title: t.boot.failure.signedInTitle, message: t.boot.failure.signedInMessage })
        window.location.reload()

        return
      }

      notify({
        kind: 'warning',
        title: t.boot.failure.signInIncompleteTitle,
        message: error ? `${t.boot.failure.signInIncompleteMessage}: ${error}` : t.boot.failure.signInIncompleteMessage
      })
    } catch (err) {
      notifyError(err, t.boot.failure.signInFailed)
    } finally {
      setBusy(null)
    }
  }

  const openLogs = () => void window.hermesDesktop?.revealLogs().catch(() => undefined)

  // A failed Light launch has no working local shell to dismiss to.
  const dismiss = () => !remoteOnly && setDismissedError(boot.error)

  const copy = t.boot.failure

  const { failureCopy, title, description } = recoveryPresentation(t, boot, connectionConfig, remoteOnly, remoteReauth, localHeld && !remoteFailure)

  const label = signInLabel(remoteReauth, {
    identityProvider: copy.identityProvider,
    remoteGateway: copy.signInToRemoteGateway,
    withProvider: copy.signInWithProvider
  })

  // The electron boot path flags a Nous Cloud backend-down (502/503/504) with
  // the structured isCloudBackendDown/statusCode it carries through boot
  // progress. When set, the recovery screen leads with the cloud-specific
  // guidance instead of the generic remote-failure copy (#85335).
  const cloudDown = Boolean(boot.isCloudBackendDown)

  const { actions, hint } = recoveryActionsForHost({
    bootError: boot.error,
    bundled,
    canManageGateway,
    cloudDown,
    copy,
    label,
    onOpenSettings: () => setView('connect'),
    onRepair: () => void repair(),
    onRetry: () => void retry(),
    onSignIn: () => void signInRemote(),
    onStartGateway: boot.errorKind === 'gateway-stopped' ? () => void startStoppedGateway(null, retry) : null,
    onSwitchLocal: () => void switchToLocalGateway(),
    remoteFailure,
    remoteReauth,
    startGatewayLabel: t.boot.errors.startStoppedGateway
  }, remoteOnly, connectionConfig, t.install.connectExistingTitle)

  if (view === 'connect') {
    return (
      <BootFailureModal onDismiss={dismiss} title={copy.gatewaySettings}>
        <div className="relative flex max-h-[86vh] w-full max-w-[46rem] flex-col overflow-hidden rounded-xl border border-(--stroke-nous) bg-(--ui-chat-bubble-background) shadow-nous">
          <DialogCloseButton />
          {/* Subtle back affordance (projects/overlay idiom): muted → foreground
              on hover, no divider. */}
          <button
            className="flex w-full items-center gap-1.5 px-4 pt-4 text-left text-xs text-muted-foreground transition-colors hover:text-foreground"
            onClick={() => setView('recovery')}
            type="button"
          >
            <ChevronLeft className="size-3.5" />
            {copy.back}
          </button>
          <div className="min-h-0 flex-1 pt-4">
            <Suspense fallback={<Loader className="mx-auto my-16 grid size-6 text-(--ui-text-tertiary)" />}>
              <GatewaySettings embedded />
            </Suspense>
          </div>
        </div>
      </BootFailureModal>
    )
  }

  return (
    <BootFailureModal onDismiss={dismiss}>
      <div className="relative w-full max-w-[40rem] overflow-hidden rounded-xl border border-(--stroke-nous) bg-(--ui-chat-bubble-background) shadow-nous">
        {!remoteOnly && <DialogCloseButton />}
        <div className="flex items-start gap-3 px-5 py-4 pr-12">
          <ErrorIcon className="mt-0.5" size="1.25rem" />
          <div>
            <DialogPrimitive.Title asChild>
              <h2 className="text-[0.9375rem] font-semibold tracking-tight">
                {title}
              </h2>
            </DialogPrimitive.Title>
            <p className="mt-1 text-[0.8125rem] leading-5 text-(--ui-text-tertiary)">
              {description}
            </p>
          </div>
        </div>

        <div className="grid gap-4 p-5 pt-0">
          <div className="rounded-2xl border border-destructive/30 bg-destructive/10 px-4 py-3 text-xs text-destructive">
            {failureCopy.headline}
            {failureCopy.rawDetail ? (
              <details className="mt-2 text-muted-foreground">
                <summary className="cursor-pointer select-none font-medium">{copy.details}</summary>
                <pre
                  className="mt-1 max-h-32 overflow-auto whitespace-pre-wrap wrap-break-word font-mono text-[0.6875rem] leading-relaxed"
                  data-selectable-text="true"
                >
                  {failureCopy.rawDetail}
                </pre>
              </details>
            ) : null}
          </div>

          <div className="grid gap-2">
            <div className="flex flex-wrap gap-2">
              {actions.map(action => (
                <Button disabled={Boolean(busy)} key={action.key} onClick={action.onClick} variant={action.variant}>
                  {action.busy && busy === action.busy ? <Loader2 className="animate-spin" /> : action.icon}
                  {action.label}
                </Button>
              ))}
              <Button onClick={openLogs} variant="ghost">
                <FileText />
                {copy.openLogs}
              </Button>
            </div>
            {hint ? <p className="text-xs text-muted-foreground">{hint}</p> : null}
          </div>

          {remoteOnly && <LocalAgentRecovery onRecovered={() => void retry()} />}

          <CloudSignInPendingStrip copy={t.settings.gateway} pending={cloudBrowserPending} />

          {logs.length > 0 ? (
            <div className="grid gap-2">
              <Button
                className="-ml-2 self-start font-medium"
                onClick={() => setShowLogs(v => !v)}
                size="xs"
                type="button"
                variant="text"
              >
                {showLogs ? copy.hideRecentLogs : copy.showRecentLogs}
              </Button>
              {showLogs ? (
                <LogView className="max-h-48">
                  {logs
                    .slice(-40)
                    .map(line => line.replace(/\r?\n$/, ''))
                    .join('\n')}
                </LogView>
              ) : null}
            </div>
          ) : null}
        </div>
      </div>
    </BootFailureModal>
  )
}
