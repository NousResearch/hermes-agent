import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

import {
  type AudioReadinessMedia,
  deriveMeetingAudioReadiness,
  type MeetingAudioMode,
  type MeetingAudioReadiness,
  type MicCheckState,
  type MicLevelCheck,
  startMicLevelCheck,
  type SystemAudioReport
} from './audio-readiness'
import type { AudioReadinessCopy } from './audio-readiness-copy'
import { MeetQuietWatchControls } from './quiet-watch-controls'

export interface MeetingAudioReadinessProps {
  /** Online call (needs remote audio) or in-person notes (mic-only allowed after confirmation). */
  mode: MeetingAudioMode
  /** Remote-audio attestation from a capable capture route. Omit when none: shown as unavailable. */
  systemAudio?: SystemAudioReport
  /** Per-key overrides on top of the active locale's `meetingAudioReadiness` catalog. */
  copy?: Partial<AudioReadinessCopy>
  /** Mic to test; changing it stops a running check and clears a passed one. */
  deviceId?: string
  /** Parent's sleep/lock signal (e.g. power monitor). True stops a running check. */
  suspended?: boolean
  /** Fires on every readiness change; gate the parent's Start on `canStart`. */
  onReadinessChange?: (readiness: MeetingAudioReadiness) => void
  /** Close button; a running check is stopped first. Omit to hide the button. */
  onDismiss?: () => void
  checkDurationMs?: number
  permissionTimeoutMs?: number
  /** Test seam for synthetic streams; production omits it. */
  media?: AudioReadinessMedia
  className?: string
}

const MIC_COPY: Record<MicCheckState, keyof AudioReadinessCopy> = {
  idle: 'micIdle',
  requesting: 'micRequesting',
  measuring: 'micMeasuring',
  heard: 'micHeard',
  silent: 'micSilent',
  denied: 'micDenied',
  'no-device': 'micNoDevice',
  'in-use': 'micInUse',
  unsupported: 'micUnsupported',
  'permission-timeout': 'micPermissionTimeout',
  interrupted: 'micInterrupted',
  error: 'micError'
}

const SYSTEM_COPY = {
  unknown: 'systemUnknown',
  unavailable: 'systemUnavailable',
  denied: 'systemDenied',
  verified: 'systemVerified'
} as const satisfies Record<MeetingAudioReadiness['system']['state'], keyof AudioReadinessCopy>

const OVERALL_COPY = {
  ready: 'overallReady',
  checking: 'overallChecking',
  'needs-mic-check': 'overallNeedsMicCheck',
  'mic-unavailable': 'overallMicUnavailable',
  'remote-audio-unavailable': 'overallRemoteAudioUnavailable',
  'needs-confirmation': 'overallNeedsConfirmation'
} as const satisfies Record<MeetingAudioReadiness['overall'], keyof AudioReadinessCopy>

function useMicLevelCheck(props: MeetingAudioReadinessProps) {
  const [mic, setMic] = useState<{ state: MicCheckState; peak: number }>({ state: 'idle', peak: 0 })
  const [level, setLevel] = useState(0)
  const checkRef = useRef<MicLevelCheck | null>(null)
  // Identifies the newest check; reports from an older (replaced) one are dropped.
  const tokenRef = useRef<object | null>(null)

  const stop = useCallback(() => {
    // Abort first so the running check can still report `interrupted`.
    checkRef.current?.abort()
    checkRef.current = null
    tokenRef.current = null
  }, [])

  // The tested microphone may be gone: a running check is interrupted, a
  // passed result no longer vouches for whatever Start would open.
  const invalidate = useCallback(() => {
    stop()
    setMic(current => (current.state === 'heard' ? { state: 'idle', peak: 0 } : current))
  }, [stop])

  const start = useCallback(() => {
    stop()
    setLevel(0)
    const token = {}
    tokenRef.current = token
    const live = () => tokenRef.current === token

    const check = startMicLevelCheck({
      media: props.media,
      deviceId: props.deviceId,
      durationMs: props.checkDurationMs,
      permissionTimeoutMs: props.permissionTimeoutMs,
      onState: (state, peak) => {
        if (live()) {
          setMic({ state, peak })
        }
      },
      onLevel: value => {
        if (live()) {
          setLevel(value)
        }
      }
    })

    checkRef.current = check
    void check.done.then(() => {
      if (checkRef.current === check) {
        checkRef.current = null
      }
    })
  }, [props.media, props.deviceId, props.checkDurationMs, props.permissionTimeoutMs, stop])

  // Unmount: stop tracks/context; a late permission grant is released by the check itself.
  useEffect(
    () => () => {
      tokenRef.current = null
      checkRef.current?.abort()
    },
    []
  )

  // Mode changed or the machine is going to sleep: stop a running check.
  useEffect(() => {
    stop()
  }, [props.mode, stop])
  // A different microphone was picked: the earlier result is not about it.
  useEffect(() => {
    invalidate()
  }, [props.deviceId, invalidate])
  useEffect(() => {
    if (props.suspended) {
      stop()
    }
  }, [props.suspended, stop])

  useEffect(() => {
    const onHidden = () => {
      if (document.visibilityState === 'hidden') {
        stop()
      }
    }
    const devices = typeof navigator === 'undefined' ? undefined : navigator.mediaDevices
    document.addEventListener('visibilitychange', onHidden)
    devices?.addEventListener?.('devicechange', invalidate)

    return () => {
      document.removeEventListener('visibilitychange', onHidden)
      devices?.removeEventListener?.('devicechange', invalidate)
    }
  }, [stop, invalidate])

  return { mic, level, start, stop }
}

export function MeetingAudioReadinessPanel(props: MeetingAudioReadinessProps) {
  const { mode, systemAudio, onReadinessChange, onDismiss, className } = props
  const { t } = useI18n()
  const catalog = t.meetingAudioReadiness
  const copy = useMemo(() => (props.copy ? { ...catalog, ...props.copy } : catalog), [catalog, props.copy])
  const { mic, level, start, stop } = useMicLevelCheck(props)
  const [confirmed, setConfirmed] = useState(false)

  // Consent is per test and per mode: a new test, a mode switch or a device
  // change (which resets the mic result) asks again.
  useEffect(() => {
    setConfirmed(false)
  }, [mode, mic.state])

  const readiness = useMemo(
    () => deriveMeetingAudioReadiness({ mode, mic, system: systemAudio, micOnlyConfirmed: confirmed }),
    [mode, mic, systemAudio, confirmed]
  )

  // Report through a ref so an inline parent callback does not re-fire on every render.
  const onChangeRef = useRef(onReadinessChange)
  onChangeRef.current = onReadinessChange
  useEffect(() => {
    onChangeRef.current?.(readiness)
  }, [readiness])

  const running = mic.state === 'requesting' || mic.state === 'measuring'
  const tested = mic.state !== 'idle'

  return (
    <section
      aria-label={copy.title}
      className={cn('flex flex-col gap-3 rounded-md border border-(--ui-stroke-secondary) p-3 text-xs', className)}
      data-overall={readiness.overall}
      data-testid="meeting-audio-readiness"
    >
      <header className="flex items-center justify-between gap-2">
        <h3 className="text-sm font-medium">{copy.title}</h3>
        <span className="text-muted-foreground">{mode === 'online' ? copy.modeOnline : copy.modeInPerson}</span>
      </header>

      <div className="flex flex-col gap-1" data-source="mic" data-state={mic.state}>
        <span className="font-medium">{copy.micLabel}</span>
        <span aria-live="polite">{copy[MIC_COPY[mic.state]]}</span>
        {mic.state === 'measuring' && (
          <div
            aria-label={copy.levelLabel}
            aria-valuemax={100}
            aria-valuemin={0}
            aria-valuenow={Math.round(Math.min(1, level * 10) * 100)}
            className="h-1.5 w-full overflow-hidden rounded-full bg-(--ui-bg-quaternary)"
            role="meter"
          >
            <div className="h-full bg-primary" style={{ width: `${Math.min(1, level * 10) * 100}%` }} />
          </div>
        )}
        <div className="flex items-center gap-2">
          {running ? (
            <Button onClick={stop} size="sm" variant="outline">
              {copy.cancelTest}
            </Button>
          ) : (
            <Button onClick={start} size="sm" variant="secondary">
              {tested ? copy.retestMic : copy.testMic}
            </Button>
          )}
        </div>
        <span className="text-muted-foreground">{copy.privacyNote}</span>
      </div>

      <div className="flex flex-col gap-1" data-source="system" data-state={readiness.system.state}>
        <span className="font-medium">{copy.systemLabel}</span>
        <span>
          {copy[SYSTEM_COPY[readiness.system.state]]}
          {readiness.system.routeLabel ? ` (${readiness.system.routeLabel})` : ''}
        </span>
        {readiness.system.reason && <span className="text-muted-foreground">{readiness.system.reason}</span>}
      </div>

      {mode === 'in-person' && mic.state === 'heard' && (
        <label className="flex items-center gap-2">
          <Checkbox checked={confirmed} onCheckedChange={value => setConfirmed(value === true)} />
          <span>{copy.confirmMicOnly}</span>
        </label>
      )}

      {/* Opt-in quiet stop for the recording this check unlocks; chosen before Start only. */}
      {mode === 'in-person' && readiness.canStart && <MeetQuietWatchControls />}

      <footer className="flex items-center justify-between gap-2">
        <span
          className={cn('font-medium', readiness.canStart ? 'text-primary' : 'text-muted-foreground')}
          data-testid="meeting-audio-overall"
          role="status"
        >
          {copy[OVERALL_COPY[readiness.overall]]}
        </span>
        {onDismiss && (
          <Button
            onClick={() => {
              stop()
              onDismiss()
            }}
            size="sm"
            variant="text"
          >
            {copy.dismiss}
          </Button>
        )}
      </footer>
    </section>
  )
}
