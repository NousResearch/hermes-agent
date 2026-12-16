import { useStore } from '@nanostores/react'
import { type ComponentProps, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { useI18n } from '@/i18n'
import type { NotificationSettingsTranslations } from '@/i18n/types_notifications'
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
import { connectionCanAlert, type PresenceInputAge, windowPresenceReporter } from '@/store/presence'
import { usePortalShell } from '@/store/shell-variant'

import { alertRoute } from './alert-route'
import { CONTROL_TEXT } from './constants'
import { ListRow, SectionHeading, SettingsContent, ToggleRow } from './primitives'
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

/** Webapp only: the browser's notification permission, asked from a click here
 *  or on Send test notification, never on page load. The tab title flashes
 *  whatever the answer. */
function BrowserPermissionRow() {
  const { t } = useI18n()
  const copy = t.settings.notifications.browserPermission
  const permission = useStore($browserNotificationPermission)

  useEffect(refreshBrowserNotificationPermission, [])

  return (
    <ListRow
      action={
        permission === 'default' ? (
          <Button onClick={() => void askBrowserNotificationPermission()} size="sm" type="button" variant="outline">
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

/** Read-only: what this window tells Hermes while a conversation is open in it, with the evidence it
 *  has now. What a phone does with it is the plugin's decision. */
function PhonePresenceRow() {
  const { locale, t } = useI18n()
  const copy = t.settings.notifications.phonePresence
  const [readout, setReadout] = useState<PresenceReadout>(readPresence)

  // Read in a timer, not during render: the evidence moves with the clock, not with any prop or store.
  useEffect(() => {
    const read = () => setReadout(readPresence())
    read()
    const timer = setInterval(read, PRESENCE_READOUT_MS)

    return () => clearInterval(timer)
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

/** After a test: where a real alert would land. The phone line never claims delivery. */
function AlertRouteReport({ test }: { test: { sent: boolean } | null }) {
  return test && <CurrentAlertRoute test={test} />
}

function CurrentAlertRoute({ test }: { test: { sent: boolean } }) {
  const { t } = useI18n()

  const report = useRef<HTMLDivElement>(null)
  const gateway = useStore($gateway)
  const { enabled } = useStore($nativeNotifyPrefs)
  const [evidence, setEvidence] = useState(() => windowPresenceReporter()?.evidence())

  useEffect(() => {
    // The test button is at the end of the page. Reveal the new result without moving focus.
    report.current?.scrollIntoView?.({ block: 'nearest' })
  }, [test])

  useEffect(() => {
    const refresh = () => setEvidence(windowPresenceReporter()?.evidence())
    refresh()
    const timer = setInterval(refresh, PRESENCE_READOUT_MS)
    window.addEventListener('focus', refresh)
    window.addEventListener('blur', refresh)
    document.addEventListener('visibilitychange', refresh)

    return () => {
      clearInterval(timer)
      window.removeEventListener('focus', refresh)
      window.removeEventListener('blur', refresh)
      document.removeEventListener('visibilitychange', refresh)
    }
  }, [gateway, test])

  // Settings is not an open chat. A session-only backend receives no claim here.
  const eligible =
    gateway?.connectionState === 'open' &&
    gateway.clientActivity &&
    gateway.clientActivityConnection &&
    connectionCanAlert()
  const route = alertRoute({ alertsOn: enabled, presence: eligible ? evidence : undefined, shown: test.sent })

  const copy = t.settings.notifications.route

  return (
    <div aria-label={copy.title} className="flex scroll-mb-4 flex-col gap-1" ref={report} role="status">
      <Caption>{copy.desktop[route.desktop]}</Caption>
      <Caption>
        {copy.phone[route.phone]} {copy.phoneUnconfirmed}
      </Caption>
    </div>
  )
}

interface NotificationsSettingsProps {
  subpage?: string
}

export function NotificationsSettings({ subpage }: NotificationsSettingsProps = {}) {
  const { t } = useI18n()
  const redesign = usePortalShell()
  const prefs = useStore($nativeNotifyPrefs)
  const muted = useStore($hapticsMuted)
  const completionSoundVariantId = useStore($completionSoundVariantId)
  const completionSoundVolume = useStore($completionSoundVolume)
  // Value the volume slider had when a key went down, so key-up previews only when that key moved it.
  const keyDownVolume = useRef<number | null>(null)
  const [test, setTest] = useState<{ sent: boolean } | null>(null)
  const copy = t.settings.notifications
  const pages = useSettingsPagesCopy()
  const showAlerts = subpage === undefined || subpage === 'alerts'
  const showSounds = redesign || subpage === undefined || subpage === 'sounds'

  useSettingDeepLink('notifications', page => redesign || subpage === undefined || page === subpage)

  const runTest = async () => {
    triggerHaptic('open')

    if (hostHas('browserNotifications')) {
      await askBrowserNotificationPermission()
    }

    const ok = await sendTestNativeNotification(copy.testTitle, copy.testBody)
    notify(ok ? { kind: 'info', message: copy.testSent } : { kind: 'error', message: copy.testUnsupported })
    setTest({ sent: ok })
  }

  const renderKind = (kind: (typeof NATIVE_NOTIFICATION_KINDS)[number]) => (
    <ToggleRow
      checked={prefs.enabled && prefs.kinds[kind]}
      description={copy.kinds[kind].description}
      disabled={!prefs.enabled}
      id={settingElementId(notificationKindSettingId(kind))}
      key={kind}
      label={copy.kinds[kind].label}
      onChange={on => setNativeNotifyKind(kind, on)}
    />
  )

  const primaryKinds = NATIVE_NOTIFICATION_KINDS.filter(kind =>
    ['approval', 'input', 'turnDone', 'turnError'].includes(kind)
  )

  const additionalKinds = NATIVE_NOTIFICATION_KINDS.filter(kind => !primaryKinds.includes(kind))

  const testNotification = (
    <div className="mt-4 flex flex-col gap-2">
      <Button className="self-start" onClick={() => void runTest()} size="sm" type="button" variant="outline">
        <Bell />
        {copy.test}
      </Button>
      <Caption>{copy.focusedHint}</Caption>
      <AlertRouteReport test={test} />
    </div>
  )

  const alertsCard = (
    <SettingsCard classicClassName="">
      <ToggleRow
        checked={prefs.enabled}
        description={copy.enableAllDesc}
        id={settingElementId(SETTING_IDS.notifications.enableAll)}
        label={copy.enableAll}
        onChange={setNativeNotifyEnabled}
      />

      {!redesign && hostHas('browserNotifications') && <BrowserPermissionRow />}
      {(redesign ? primaryKinds : NATIVE_NOTIFICATION_KINDS).map(renderKind)}
    </SettingsCard>
  )

  const soundsCard = (
    <SettingsCard classicClassName="">
      <ToggleRow
        checked={muted}
        description={copy.muteSoundsDesc}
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
              {alertsCard}
            </SettingsGroup>
          )}
          <SettingsGroup title={t.settings.subpages.notificationSounds}>{soundsCard}</SettingsGroup>
          {showAlerts && (
            <SettingsDisclosure
              count={additionalKinds.length + (hostHas('browserNotifications') ? 1 : 0) + 1}
              description={pages.notifications.advancedDesc}
              title={t.settings.sections.advanced}
            >
              <SettingsCard>
                {hostHas('browserNotifications') && <BrowserPermissionRow />}
                {additionalKinds.map(renderKind)}
                <PhonePresenceRow />
              </SettingsCard>
              {testNotification}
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
          {alertsCard}
          <PhonePresenceRow />
        </>
      )}

      {showSounds && soundsCard}

      {showAlerts && testNotification}
    </SettingsContent>
  )
}
