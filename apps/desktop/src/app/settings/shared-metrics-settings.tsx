import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { DocsLink } from '@/components/onboarding/flow'
import { useI18n } from '@/i18n'
import { $activeConnectionId } from '@/store/connections'
import { captureDesktopMetricsGate } from '@/store/desktop-metrics'
import { requestGatewayForAgent } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import { $settingsScopeProfile } from '@/store/settings-scope'
import {
  readSharedMetricsConsent,
  saveSharedMetricsConsent,
  SHARED_METRICS_DOCS_URL,
  type SharedMetricsConsent,
  sharedMetricsProfileRequester
} from '@/store/shared-metrics'

import { ToggleRow } from './primitives'
import { ProviderDataUse } from './provider-data-use'
import { SettingsCard } from './settings-card'

/**
 * Settings › Safety › Privacy: one switch for the answer the first-run offer and
 * `hermes setup` write, for the profile this page applies to. On sets both
 * opt-ins (collect and send), off clears both. A collect-only answer from
 * before the offer dropped it reads off here: nothing is shared. Optimistic,
 * rolled back on failure.
 */
export function SharedMetricsSettings() {
  const profile = useStore($settingsScopeProfile)
  const connectionId = useStore($activeConnectionId)

  return (
    <SharedMetricsSettingsForOwner
      connectionId={connectionId}
      key={JSON.stringify([connectionId, profile])}
      profile={profile}
    />
  )
}

interface SharedMetricsOwnerProps {
  connectionId: string | null
  profile: string
}

function SharedMetricsSettingsForOwner({ connectionId, profile }: SharedMetricsOwnerProps) {
  const { t } = useI18n()
  const copy = t.sharedMetrics
  const [consent, setConsent] = useState<SharedMetricsConsent | null>(null)
  const [loaded, setLoaded] = useState(false)
  const [busy, setBusy] = useState(false)
  const mounted = useRef(false)

  const request = useMemo(
    () =>
      sharedMetricsProfileRequester(
        <T,>(method: string, params: Record<string, unknown> = {}) =>
          requestGatewayForAgent<T>(connectionId, profile, method, params, undefined, undefined, {
            spawnPriority: 'foreground'
          }),
        profile
      ),
    [connectionId, profile]
  )

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- component lifetime flag, not a reactive-value mirror
  useEffect(() => {
    let cancelled = false
    mounted.current = true

    setLoaded(false)
    void readSharedMetricsConsent(request).then(next => {
      if (!cancelled) {
        setConsent(next)
        setLoaded(true)
      }
    })

    return () => {
      cancelled = true
      mounted.current = false
    }
  }, [request])

  const save = async (flags: { enabled: boolean; send: boolean }) => {
    const previous = consent

    setBusy(true)
    setConsent({ ...flags, send: flags.enabled && flags.send, decided: true })

    try {
      const applyGate = await captureDesktopMetricsGate(`${connectionId ?? ''}|${profile}`)
      const saved = await saveSharedMetricsConsent(request, flags)

      setConsent(saved)

      if (!(await applyGate(saved.enabled ? 'on' : 'off')) && mounted.current) {
        const applyCurrent = await captureDesktopMetricsGate(`${connectionId ?? ''}|${profile}`)
        const current = await readSharedMetricsConsent(request)

        if (
          mounted.current &&
          current?.decided &&
          (await applyCurrent(current.enabled ? 'on' : 'off', current.decided))
        ) {
          setConsent(current)
        }
      }
    } catch (err) {
      setConsent(previous)
      notifyError(err, copy.saveFailed)
    } finally {
      setBusy(false)
    }
  }

  // An older backend has no shared_metrics.* methods: keep the control, disabled and explained.
  const unavailable = loaded && consent === null
  const sharing = consent?.send ?? false

  return (
    <>
      <SettingsCard classicClassName="grid gap-1" id="setting-shared-metrics">
        <ToggleRow
          below={<DocsLink href={SHARED_METRICS_DOCS_URL}>{copy.whatIsCollected}</DocsLink>}
          checked={sharing}
          description={copy.sendDesc}
          disabled={!consent || busy}
          hint={unavailable ? copy.unavailable : undefined}
          label={copy.sendLabel}
          onChange={on => void save({ enabled: on, send: on })}
        />
      </SettingsCard>
      <ProviderDataUse request={request} />
    </>
  )
}
