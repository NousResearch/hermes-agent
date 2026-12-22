import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type ComponentProps, useCallback, useEffect, useId, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { useI18n } from '@/i18n'
import { enNotifications } from '@/i18n/en_notifications'
import type { NotificationSettingsTranslations } from '@/i18n/types_notifications'
import {
  browserPushStatus,
  disableBrowserPush,
  enableBrowserPush,
  setBrowserPushPreview,
  testBrowserPush,
  type WebPushStatus
} from '@/lib/browser-web-push'
import { COMPLETION_SOUND_VARIANTS, previewCompletionSound } from '@/lib/completion-sound'
import { triggerHaptic } from '@/lib/haptics'
import { hostHas } from '@/lib/host-capabilities'
import { Bell, Play } from '@/lib/icons'
import { coarseElapsed } from '@/lib/time'
import { cn } from '@/lib/utils'
import {
  $browserNotificationPermission,
  askBrowserNotificationPermission,
  refreshBrowserNotificationPermission
} from '@/store/browser-notification-permission'
import {
  $completionSoundVariantId,
  $completionSoundVolume,
  MAX_COMPLETION_SOUND_VOLUME,
  MIN_COMPLETION_SOUND_VOLUME,
  NO_COMPLETION_SOUND_VARIANT_ID,
  setCompletionSoundVariantId,
  setCompletionSoundVolume
} from '@/store/completion-sound'
import { $gateway } from '@/store/gateway'
import { $hapticsMuted, setHapticsMuted } from '@/store/haptics'
import {
  $nativeNotifyPrefs,
  NATIVE_NOTIFICATION_KINDS,
  sendTestNativeNotification,
  setNativeNotifyEnabled,
  setNativeNotifyKind
} from '@/store/native-notifications'
import { notify } from '@/store/notifications'
import { type PresenceInputAge, windowPresenceReporter } from '@/store/presence'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $connection } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'

import { CONTROL_TEXT } from './constants'
import { ListRow, SectionHeading, SettingsContent, ToggleRow } from './primitives'
import { ResponseReadyProfileDefaultRow } from './response-ready-profile-default'
import { SettingsCard, SettingsDisclosure, SettingsGroup, SettingsOverview } from './settings-card'
import { notificationKindSettingId, SETTING_IDS, settingElementId } from './settings-manifest'
import { forHost, useSettingsPagesCopy } from './settings-pages-copy'
import { useSettingDeepLink } from './use-setting-deep-link'

const CAPTION = 'text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)'

/** Keys a range input moves on. Only these can change the volume, so only these may preview:
 *  Tab/Shift moving focus onto the slider, or an arrow at a bound, must stay silent. */
const SLIDER_ADJUST_KEYS: Record<string, true> = {
  ArrowDown: true,
  ArrowLeft: true,
  ArrowRight: true,
  ArrowUp: true,
  End: true,
  Home: true,
  PageDown: true,
  PageUp: true
}

function Caption({ className, ...props }: ComponentProps<'p'>) {
  return <p className={cn(CAPTION, className)} {...props} />
}

async function askPermissionFromSettings(failureMessage: string) {
  try {
    return await askBrowserNotificationPermission()
  } catch {
    refreshBrowserNotificationPermission()
    notify({ kind: 'error', message: failureMessage })

    return null
  }
}

/** Webapp only: the browser's notification permission, asked from a click here
 *  or on Send test notification, never on page load. */
function BrowserPermissionRow() {
  const { t } = useI18n()
  const copy = t.settings.notifications.browserPermission
  const permission = useStore($browserNotificationPermission)

  useEffect(refreshBrowserNotificationPermission, [])

  return (
    <ListRow
      action={
        permission === 'default' ? (
          <Button
            onClick={() => void askPermissionFromSettings(copy.requestFailed)}
            size="sm"
            type="button"
            variant="outline"
          >
            {copy.allow}
          </Button>
        ) : undefined
      }
      description={copy.states[permission]}
      id={settingElementId(SETTING_IDS.notifications.browserPermission)}
      title={copy.title}
    />
  )
}

const PRESENCE_READOUT_MS = 5000

/** "4 sec", "2 min": a duration in the locale's short units, for sentences that place it themselves. */
function formatElapsed(seconds: number, locale: string): string {
  const { unit, value } = coarseElapsed(seconds * 1000)

  return new Intl.NumberFormat(locale, { style: 'unit', unit, unitDisplay: 'short' }).format(value)
}

type PresenceReadout = { kind: 'disconnected' } | { kind: 'unsupported' } | ({ kind: 'watching' } & PresenceInputAge)

/** What this window would do with a conversation open: decided by its main connection (the row cannot
 *  know which conversation will be opened) and the evidence the reporter holds now. */
function readPresence(): PresenceReadout {
  const gateway = $gateway.get()

  if (gateway?.connectionState !== 'open') {
    return { kind: 'disconnected' }
  }

  const age = gateway.clientActivity ? windowPresenceReporter()?.inputAge() : undefined

  return age ? { kind: 'watching', ...age } : { kind: 'unsupported' }
}

function presenceDescription(
  readout: PresenceReadout,
  copy: NotificationSettingsTranslations['phonePresence'],
  locale: string
) {
  if (readout.kind !== 'watching') {
    return readout.kind === 'disconnected' ? copy.disconnected : copy.unsupported
  }

  // Only page input can be missing: the OS idle clock always has an age.
  if (readout.idleSeconds === null) {
    return copy.watchingWindowNoInput
  }

  return (readout.basis === 'system' ? copy.watchingComputer : copy.watchingWindow)(
    formatElapsed(readout.idleSeconds, locale)
  )
}

/** Shows the phone-notification presence gate this window reports to its gateway; read-only because
 *  away-routing lives in config.yaml and the gate itself is the live idle clock. */
function PhonePresenceRow() {
  const { locale, t } = useI18n()
  const copy = t.settings.notifications.phonePresence
  const [readout, setReadout] = useState<PresenceReadout>(readPresence)

  useEffect(() => {
    const refresh = () => setReadout(readPresence())
    const timer = window.setInterval(refresh, PRESENCE_READOUT_MS)
    const unsubscribe = $gateway.subscribe(refresh)

    return () => {
      window.clearInterval(timer)
      unsubscribe()
    }
  }, [])

  return (
    <ListRow
      description={
        <>
          {copy.description} {presenceDescription(readout, copy, locale)}
        </>
      }
      id={settingElementId(SETTING_IDS.notifications.phonePresence)}
      title={copy.title}
    />
  )
}

export interface NotificationsSettingsProps {
  /** Subpage filter when navigated via the grouped Settings shell (`alerts` or `sounds`).
   *  Omitted renders both sections together (legacy single-page view). */
  subpage?: string
}

interface PushReadState {
  failed?: boolean
  retryResult?: boolean
  setupUnconfirmed?: boolean
  status?: WebPushStatus
}

export function NotificationsSettings({ subpage }: NotificationsSettingsProps = {}) {
  const browser = hostHas('browserNotifications')
  const connection = useStore($connection)
  const localBrowser = browser && (!connection?.connectionId || connection.connectionId === LOCAL_CONNECTION_ID)
  const profile = connection?.profile ?? null
  const showAlerts = subpage === undefined || subpage === 'alerts'

  // A returning profile starts a fresh read even if the intervening profile never finished loading.
  const scope = localBrowser && showAlerts ? `push:${profile ?? ''}` : 'fallback'

  return (
    <ScopedNotificationsSettings
      browser={browser}
      key={scope}
      localBrowser={localBrowser}
      profile={profile}
      subpage={subpage}
    />
  )
}

function ScopedNotificationsSettings({
  browser,
  localBrowser,
  profile,
  subpage
}: NotificationsSettingsProps & {
  browser: boolean
  localBrowser: boolean
  profile: null | string
}) {
  const { t } = useI18n()
  const redesign = usePortalShell()
  const prefs = useStore($nativeNotifyPrefs)
  const muted = useStore($hapticsMuted)
  const completionSoundVariantId = useStore($completionSoundVariantId)
  const completionSoundVolume = useStore($completionSoundVolume)
  // Value the volume slider had when a key went down, so key-up previews only when that key moved it.
  const keyDownVolume = useRef<number | null>(null)
  const copy = t.settings.notifications
  const pages = useSettingsPagesCopy()
  const pushCopy = { ...enNotifications.webPush, ...copy.webPush }
  const testCopy = copy.testStatus ?? enNotifications.testStatus
  const deviceTitle = copy.device ?? enNotifications.device
  const deviceHeadingId = useId()
  const testHintId = useId()
  const activeProfile = useStore($activeGatewayProfile)
  const defaultProfile = normalizeProfileKey(profile ?? activeProfile)
  const [pushState, setPushState] = useState<PushReadState>({})
  const [pushBusy, setPushBusy] = useState(false)
  const pushReads = useRef({ version: 0, writing: false })
  const pushStatusText = useRef<HTMLSpanElement>(null)
  const { status: pushStatus, failed: pushError, setupUnconfirmed } = pushState
  const showStatusRetry = pushError || setupUnconfirmed

  const handoffRetryFocus = useCallback((button: HTMLButtonElement | null) => {
    if (!button) {
      return
    }

    // The retry node can be removed by any status source, even while its own read is pending.
    return () => {
      if (button.ownerDocument.activeElement === button) {
        pushStatusText.current?.focus()
      }
    }
  }, [])

  const testPushBlocker = (status: WebPushStatus) => {
    if (!status.available) {
      return undefined
    }

    if (status.needsRepair) {
      return testCopy.needsRepair
    }

    return status.active ? undefined : testCopy.needsSetup
  }

  let testBlocker: string | undefined

  if (!prefs.enabled) {
    testBlocker = testCopy.masterOff
  } else if (pushBusy) {
    testBlocker = testCopy.busy
  } else if (localBrowser) {
    testBlocker = showStatusRetry
      ? testCopy.statusFailed
      : pushStatus
        ? testPushBlocker(pushStatus)
        : testCopy.checking
  }

  const setupBlockedByKind = !pushStatus?.conversationPolicy && !prefs.kinds.turnDone && !pushStatus?.active
  let pushDescription = pushCopy.unsupported

  if (pushError) {
    pushDescription = pushCopy.unavailable
  } else if (setupUnconfirmed) {
    pushDescription = pushCopy.setupUnconfirmed
  } else if (pushStatus?.available) {
    if (!prefs.enabled) {
      pushDescription = testCopy.masterOff
    } else if (setupBlockedByKind) {
      pushDescription = pushCopy.turnDoneOff
    } else if (pushStatus.needsRepair) {
      pushDescription = pushCopy.needsRepair
    } else {
      pushDescription = pushStatus.active ? pushCopy.active : pushCopy.setup
    }
  }

  const showAlerts = subpage === undefined || subpage === 'alerts'
  const showSounds = redesign || subpage === undefined || subpage === 'sounds'

  useSettingDeepLink('notifications', page => redesign || subpage === undefined || page === subpage)

  const refreshPushStatus = useCallback(
    async (reason: 'preview' | 'refresh' | 'retry' | 'setup' = 'refresh') => {
      const reads = pushReads.current
      const version = ++reads.version
      const observeOnly = reason === 'retry' || reason === 'preview'
      const response = observeOnly ? browserPushStatus(profile, { observeOnly }) : browserPushStatus(profile)

      const next = await response.then<PushReadState, PushReadState>(
        status => ({ status }),
        () => ({ failed: true })
      )

      if (reads !== pushReads.current || version !== reads.version) {
        return undefined
      }

      setPushState(previous => {
        const confirmed = next.status?.active && !next.status.needsRepair

        // A passive refresh may confirm activation. Otherwise let the user check explicitly before offering another write.
        const nextSetupUnconfirmed =
          reason === 'setup'
            ? !confirmed
            : previous.setupUnconfirmed && !confirmed && (reason !== 'retry' || next.failed)

        // Keep the live region mounted when a retry row resolves to an unavailable status.
        const retryResult =
          reason === 'retry' ||
          (next.status?.available === false &&
            (previous.retryResult || previous.failed || previous.setupUnconfirmed))

        return { ...next, retryResult, setupUnconfirmed: nextSetupUnconfirmed }
      })

      return next
    },
    [profile]
  )

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- This effect owns a request token for the mounted profile.
  useEffect(() => {
    if (!showAlerts || !localBrowser) {
      return
    }

    const refresh = () => {
      if (!pushReads.current.writing) {
        void refreshPushStatus()
      }
    }

    refresh()
    window.addEventListener('focus', refresh)

    return () => {
      pushReads.current = { version: 0, writing: false }
      window.removeEventListener('focus', refresh)
    }
  }, [localBrowser, refreshPushStatus, showAlerts])

  const changeResponsePreference = async (on: boolean, master: boolean) => {
    if (!on && (localBrowser || (master && browser))) {
      const reads = pushReads.current
      reads.version++
      reads.writing = true
      setPushBusy(true)

      try {
        await disableBrowserPush(master ? null : profile, master)
        const status =
          localBrowser && !pushStatus ? await browserPushStatus(profile).catch(() => undefined) : undefined

        if (reads === pushReads.current) {
          setPushState(previous => {
            const current = previous.status ?? status

            return current
              ? {
                  ...previous,
                  failed: false,
                  retryResult: previous.retryResult || previous.failed,
                  status: { ...current, active: false, needsRepair: false }
                }
              : previous
          })
        }
      } catch (error) {
        const methodMissing = error instanceof Error && /^(404|405):/.test(error.message)

        const unsupported =
          methodMissing &&
          (pushStatus ?? (await browserPushStatus(master ? null : profile).catch(() => undefined)))
            ?.legacyBackend === true

        if (!unsupported) {
          const pending =
            error instanceof Error && (error.message.startsWith('503:') || error.name === 'AbortError')

          if (pending && reads === pushReads.current) {
            setPushState({ failed: true })
          }

          notify({ kind: 'error', message: pending ? pushCopy.revocationPending : pushCopy.failed })

          return
        }
      } finally {
        reads.version++
        reads.writing = false
        setPushBusy(false)
      }
    }

    if (master) {
      setNativeNotifyEnabled(on)
    } else {
      setNativeNotifyKind('turnDone', on)
    }
  }

  const setupPush = async () => {
    const reads = pushReads.current
    reads.version++
    reads.writing = true
    setPushBusy(true)

    try {
      const permission = await askPermissionFromSettings(copy.browserPermission.requestFailed)

      if (permission !== 'granted') {
        if (permission) {
          notify({ kind: 'error', message: copy.browserPermission.states[permission] })
        }

        return
      }

      const status = pushStatus ?? (await browserPushStatus(profile))

      if (!status.available || !status.publicKey) {
        throw new Error('Web Push unavailable')
      }

      const enrollment = await enableBrowserPush(profile, status.publicKey)

      if (reads !== pushReads.current) {
        return
      }

      if (enrollment === 'unconfirmed') {
        setPushState(previous => ({ ...previous, setupUnconfirmed: true }))
        notify({ kind: 'error', message: pushCopy.setupUnconfirmed })

        return
      }

      const enrolled = await refreshPushStatus('setup')

      if (enrolled && (!enrolled.status?.active || enrolled.status.needsRepair)) {
        notify({ kind: 'error', message: pushCopy.setupUnconfirmed })
      }
    } catch {
      if (reads === pushReads.current) {
        notify({ kind: 'error', message: pushCopy.failed })
      }
    } finally {
      reads.version++
      reads.writing = false
      setPushBusy(false)
    }
  }

  const changePreview = async (preview: boolean) => {
    const reads = pushReads.current
    reads.version++
    reads.writing = true
    setPushBusy(true)

    try {
      const confirmed = await setBrowserPushPreview(profile, preview)

      if (reads === pushReads.current) {
        setPushState(previous =>
          previous.status?.active ? { status: { ...previous.status, preview: confirmed } } : previous
        )
      }
    } catch {
      if (reads !== pushReads.current) {
        return
      }

      setPushState(previous =>
        previous.status ? { status: { ...previous.status, preview: undefined } } : previous
      )
      notify({ kind: 'error', message: pushCopy.previewUnconfirmed })
      await refreshPushStatus('preview')
    } finally {
      reads.version++
      reads.writing = false
      setPushBusy(false)
    }
  }

  const runTest = async () => {
    if (testBlocker) {
      return
    }

    triggerHaptic('open')

    if (localBrowser && pushStatus?.available) {
      const reads = pushReads.current

      try {
        const result = await testBrowserPush(profile)

        if (reads !== pushReads.current) {
          return
        }

        if (result === 'inactive') {
          throw new Error('Web Push subscription inactive')
        }

        notify({ kind: 'info', message: result === 'recent' ? pushCopy.recent : pushCopy.queued })
      } catch {
        if (reads !== pushReads.current) {
          return
        }

        const next = await refreshPushStatus()

        if (next) {
          notify({
            kind: 'error',
            message: next.status ? testPushBlocker(next.status) ?? copy.testFailed : testCopy.statusFailed
          })
        }
      }

      return
    }

    if (browser) {
      const permission = await askPermissionFromSettings(copy.browserPermission.requestFailed)

      if (!permission) {
        return
      }

      if (permission !== 'granted') {
        notify({ kind: 'error', message: copy.browserPermission.states[permission] })

        return
      }
    }

    try {
      if (await sendTestNativeNotification(copy.testTitle, copy.testBody)) {
        notify({ kind: 'info', message: copy.testSent })

        return
      }
    } catch {
      // Recheck site permission below in case it changed during delivery.
      if (!browser) {
        notify({ kind: 'error', message: copy.testFailed })

        return
      }
    }

    if (!browser) {
      notify({ kind: 'error', message: copy.testUnsupported })

      return
    }

    refreshBrowserNotificationPermission()
    const permission = $browserNotificationPermission.get()
    notify({
      kind: 'error',
      message: permission === 'granted' ? copy.testFailed : copy.browserPermission.states[permission]
    })
  }

  const visibleKinds = NATIVE_NOTIFICATION_KINDS.filter(
    kind => kind !== 'turnDone' || !pushStatus?.conversationPolicy
  )

  const renderKind = (kind: (typeof NATIVE_NOTIFICATION_KINDS)[number]) => (
    <ToggleRow
      checked={prefs.enabled && (prefs.kinds[kind] || (kind === 'turnDone' && pushStatus?.active === true))}
      description={copy.kinds[kind].description}
      disabled={!prefs.enabled || (kind === 'turnDone' && pushBusy)}
      id={settingElementId(notificationKindSettingId(kind))}
      key={kind}
      label={copy.kinds[kind].label}
      onChange={on => {
        if (kind === 'turnDone') {
          void changeResponsePreference(on, false)
        } else {
          setNativeNotifyKind(kind, on)
        }
      }}
    />
  )

  const primaryKinds = visibleKinds.filter(kind => ['approval', 'input', 'turnDone', 'turnError'].includes(kind))
  const additionalKinds = visibleKinds.filter(kind => !primaryKinds.includes(kind))

  const showWebPushRow = localBrowser && (showStatusRetry || pushStatus?.available || pushState.retryResult)

  const webPushRows = (
    <>
      {showWebPushRow && (
        <ListRow
          action={
            showStatusRetry ? (
              <Button
                disabled={pushBusy}
                key="retry"
                onClick={() => void refreshPushStatus('retry')}
                ref={handoffRetryFocus}
                size="sm"
                type="button"
                variant="outline"
              >
                {pushCopy.retry}
              </Button>
            ) : (
              pushStatus?.available &&
              (!pushStatus.active || pushStatus.needsRepair) && (
                <Button
                  disabled={pushBusy || !prefs.enabled || setupBlockedByKind}
                  key="setup"
                  onClick={() => void setupPush()}
                  size="sm"
                  type="button"
                  variant="outline"
                >
                  {pushStatus.needsRepair ? pushCopy.repair : pushCopy.enable}
                </Button>
              )
            )
          }
          description={
            <span ref={pushStatusText} role="status" tabIndex={-1}>
              {pushDescription}
            </span>
          }
          title={pushCopy.title}
        />
      )}

      {pushStatus?.active && typeof pushStatus.preview === 'boolean' && (
        <ToggleRow
          checked={pushStatus.preview}
          description={copy.webPushPreview.description}
          disabled={pushBusy}
          label={copy.webPushPreview.label}
          onChange={preview => void changePreview(preview)}
        />
      )}
    </>
  )

  const testNotification = (
    <div className={cn(!redesign && 'mt-4', 'flex flex-col gap-2')}>
      <Button
        aria-describedby={testBlocker || !pushStatus?.active ? testHintId : undefined}
        className="self-start"
        disabled={Boolean(testBlocker)}
        onClick={() => void runTest()}
        size="sm"
        type="button"
        variant="outline"
      >
        <Bell />
        {copy.test}
      </Button>
      {(testBlocker || !pushStatus?.active) && <Caption id={testHintId}>{testBlocker ?? copy.focusedHint}</Caption>}
    </div>
  )

  const alertsCard = (
    <SettingsCard classicClassName="">
      <ToggleRow
        checked={prefs.enabled}
        description={copy.enableAllDesc}
        disabled={pushBusy}
        id={settingElementId(SETTING_IDS.notifications.enableAll)}
        label={copy.enableAll}
        onChange={on => void changeResponsePreference(on, true)}
      />

      {!redesign && browser && <BrowserPermissionRow />}
      {webPushRows}
      {(redesign ? primaryKinds : visibleKinds).map(renderKind)}
      {redesign && browser && <BrowserPermissionRow />}
    </SettingsCard>
  )

  const soundsCard = (
    <SettingsCard classicClassName="">
      <ToggleRow
        checked={muted}
        description={browser ? `${copy.muteSoundsDesc} ${pushCopy.sound}` : copy.muteSoundsDesc}
        id={settingElementId(SETTING_IDS.notifications.muteSounds)}
        label={copy.muteSoundsTitle}
        onChange={setHapticsMuted}
      />
      <ListRow
        action={
          <div className="flex flex-wrap items-center gap-2">
            <Select
              onValueChange={value => {
                const variantId = Number.parseInt(value, 10)

                setCompletionSoundVariantId(variantId)
                previewCompletionSound(variantId)
                triggerHaptic('selection')
              }}
              value={String(completionSoundVariantId)}
            >
              <SelectTrigger className={cn('w-48 shrink-0', CONTROL_TEXT)}>
                <SelectValue />
              </SelectTrigger>

              <SelectContent>
                {COMPLETION_SOUND_VARIANTS.map(variant => (
                  <SelectItem key={variant.id} value={String(variant.id)}>
                    {variant.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>

            <Button
              className="shrink-0 gap-1.5"
              onClick={() => {
                previewCompletionSound()
                triggerHaptic('crisp')
              }}
              size="sm"
              type="button"
              variant="outline"
            >
              <Play className="size-3.5" />
              {copy.completionSoundPreview}
            </Button>
          </div>
        }
        description={copy.completionSoundDesc}
        id={settingElementId(SETTING_IDS.notifications.completionSound)}
        title={redesign ? pages.notifications.completionSound : copy.completionSoundTitle}
      />
      <ListRow
        action={
          <div className="flex items-center gap-2.5">
            <Slider
              aria-label={copy.completionSoundVolumeTitle}
              className="w-32"
              disabled={completionSoundVariantId === NO_COMPLETION_SOUND_VARIANT_ID}
              max={MAX_COMPLETION_SOUND_VOLUME}
              min={MIN_COMPLETION_SOUND_VOLUME}
              onChange={event => {
                setCompletionSoundVolume(Number(event.target.value))
                triggerHaptic('selection')
              }}
              onKeyDown={event => {
                keyDownVolume.current = SLIDER_ADJUST_KEYS[event.key] === true ? completionSoundVolume : null
              }}
              onKeyUp={() => {
                const before = keyDownVolume.current

                keyDownVolume.current = null

                // A key that changed nothing (Tab onto the field, Shift, an arrow at a bound) is silent.
                if (before !== null && before !== completionSoundVolume && completionSoundVolume > 0) {
                  previewCompletionSound()
                }
              }}
              onPointerUp={() => {
                if (completionSoundVolume > 0) {
                  previewCompletionSound()
                }
              }}
              step={5}
              value={completionSoundVolume}
            />
            <span className="w-9 text-right text-[length:var(--conversation-caption-font-size)] tabular-nums text-(--ui-text-tertiary)">
              {completionSoundVolume}%
            </span>
          </div>
        }
        description={copy.completionSoundVolumeDesc}
        id={settingElementId(SETTING_IDS.notifications.completionSoundVolume)}
        title={copy.completionSoundVolumeTitle}
      />
    </SettingsCard>
  )

  const caption = (
    <Caption
      className={cn(!redesign && 'mb-2', 'leading-(--conversation-caption-line-height)')}
      data-slot="page-description"
    >
      {redesign ? forHost(pages.hostIntro.notifications) : copy.intro}
    </Caption>
  )

  if (redesign) {
    return (
      <SettingsContent>
        {showAlerts && caption}
        <SettingsOverview>
          {showAlerts && (
            <SettingsGroup
              meta={forHost(pages.savedHere)}
              title={forHost({
                browser: pages.notifications.browserAlerts,
                device: t.settings.subpages.notificationAlerts
              })}
            >
              <section aria-label={deviceTitle}>{alertsCard}</section>
              {testNotification}
              {localBrowser && <ResponseReadyProfileDefaultRow key={defaultProfile} profile={defaultProfile} />}
            </SettingsGroup>
          )}
          <SettingsGroup title={t.settings.subpages.notificationSounds}>{soundsCard}</SettingsGroup>
          {showAlerts && (
            <SettingsDisclosure
              count={additionalKinds.length + 1}
              description={pages.notifications.advancedDesc}
              title={t.settings.sections.advanced}
            >
              <SettingsCard>
                {additionalKinds.map(renderKind)}
                <PhonePresenceRow />
              </SettingsCard>
            </SettingsDisclosure>
          )}
        </SettingsOverview>
      </SettingsContent>
    )
  }

  return (
    <SettingsContent>
      {showAlerts && (
        <>
          {subpage === undefined && <SectionHeading icon={Bell} title={copy.title} />}
          {caption}
          <section aria-labelledby={deviceHeadingId}>
            <h3
              className="mt-4 mb-1 text-[length:var(--conversation-caption-font-size)] font-medium text-(--ui-text-secondary)"
              id={deviceHeadingId}
            >
              {deviceTitle}
            </h3>
            {alertsCard}
            {testNotification}
          </section>
          {localBrowser && <ResponseReadyProfileDefaultRow key={defaultProfile} profile={defaultProfile} />}
          <PhonePresenceRow />
        </>
      )}

      {showSounds && soundsCard}
    </SettingsContent>
  )
}
