import type { ReadableAtom } from 'nanostores'
import { type ReactNode, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip, TipKeybindLabel } from '@/components/ui/tooltip'
import { useResizeObserver } from '@/hooks/use-resize-observer'
import { useI18n } from '@/i18n'
import { iconSize, Loader2, Square } from '@/lib/icons'
import { OVERLAY_SURFACE } from '@/lib/keybinds/combo'
import { cn } from '@/lib/utils'
import { recordAction } from '@/store/desktop-metrics'

import { GHOST_ICON_BTN, PRIMARY_ICON_BTN } from '../control-classes'
import { useTouchTapClick } from '../touch-text-entry'
import type { VoiceActivityState } from '../types'

import { PORTAL_TIP_DELAY } from './tip'

/* 3px bars at a 6px pitch fill the card's lane, never fewer than 76; the oldest scrolls out on the left. */
const WAVE_MIN_BARS = 76
const WAVE_PITCH_PX = 6
const WAVE_GAP_PX = 3
const WAVE_PADDING_PX = 12
const WAVE_STEP_MS = 120
/* A bar reads "hot" (85% ink) once it has real energy; the rest are 3px resting dots. */
const WAVE_HOT_LEVEL = 0.3

function formatElapsed(seconds: number) {
  const safe = Math.max(0, Math.floor(seconds))
  const minutes = Math.floor(safe / 60)

  return `${minutes}:${(safe % 60).toString().padStart(2, '0')}`
}

/** Live loudness history. Sampling at 120ms (not subscribing at the meter's 60Hz) keeps the
 *  waveform cheap: only its bars re-render, never the composer. */
/** Bars that span a lane whose content box (inside its 6px side padding) is `contentWidth` px, so a
 *  wide composer is not left with an empty band on the left (#167878). */
export function waveBarCount(contentWidth: number) {
  return Math.max(WAVE_MIN_BARS, Math.ceil((contentWidth + WAVE_GAP_PX) / WAVE_PITCH_PX))
}

/** Keep the newest `count` samples, padding a grown lane with silence on the left. */
function fitHistory(history: number[], count: number) {
  return history.length >= count
    ? history.slice(history.length - count)
    : [...Array.from({ length: count - history.length }, () => 0), ...history]
}

function DictationWaveform({ levelStore }: { levelStore: ReadableAtom<number> }) {
  const laneRef = useRef<HTMLSpanElement>(null)
  const [count, setCount] = useState(WAVE_MIN_BARS)
  const [bars, setBars] = useState<number[]>(() => fitHistory([], WAVE_MIN_BARS))
  const smoothed = useRef(0)

  // The observer's entry carries the content box; with no observer (tests, old hosts) read the lane once.
  const measure = useCallback((entries: readonly ResizeObserverEntry[]) => {
    const lane = laneRef.current
    const width = entries[0]?.contentRect.width ?? (lane ? lane.clientWidth - WAVE_PADDING_PX : 0)

    setCount(waveBarCount(width))
  }, [])

  useResizeObserver(measure, laneRef)

  useEffect(() => setBars(previous => fitHistory(previous, count)), [count])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- local, non-atom bookkeeping (waveform smoothing / rotation cursor / metric edge)
  useEffect(() => {
    const timer = window.setInterval(() => {
      const level = Math.min(1, Math.max(0, levelStore.get()))
      // Quick both ways, so each word and pause shows as its own rise and fall.
      const follow = level > smoothed.current ? 0.7 : 0.5

      smoothed.current += (level - smoothed.current) * follow
      setBars(previous => [...previous.slice(1), smoothed.current])
    }, WAVE_STEP_MS)

    return () => window.clearInterval(timer)
  }, [levelStore])

  return (
    <span
      aria-hidden="true"
      className="portal-dictation-lane portal-dictation-waveform"
      data-slot="portal-dictation-waveform"
      ref={laneRef}
    >
      {fitHistory(bars, count).map((level, index) => (
        <span
          className="portal-dictation-wave-bar"
          data-hot={level >= WAVE_HOT_LEVEL ? '' : undefined}
          key={index}
          style={{ ['--wave-level' as string]: Math.max(0, Math.min(1, level)) }}
        />
      ))}
    </span>
  )
}

/** The middle of both rows: the waveform while recording, then "Transcribing". The status region
 *  outlives the swap, so screen readers hear the label appear. */
function DictationLane({ activity }: { activity: VoiceActivityState }) {
  const { t } = useI18n()

  return (
    <div className="portal-dictation-status" role="status">
      {activity.status === 'transcribing' ? (
        <span className="portal-dictation-lane portal-dictation-processing" data-slot="portal-dictation-processing">
          <Loader2 aria-hidden className={cn('animate-spin', iconSize.sm)} />
          <span className="portal-dictation-processing-label">{t.composer.transcribing}</span>
        </span>
      ) : (
        <DictationWaveform levelStore={activity.levelStore} />
      )}
    </div>
  )
}

interface PortalDictationBarProps {
  activity: VoiceActivityState
  /** The composer cannot send right now (machine unreachable). Stop still turns the mic off. */
  disabled: boolean
  onStop: () => void
  onStopAndSend: () => void
  /** The running reply's own controls (Stop, Queue, Steer), back as soon as the mic is off: writing the
   *  words down can take a while, and the reply must stay stoppable. */
  replyActions: ReactNode
}

/** The chat composer's control row while dictating, in place of the model, mic and Talk controls:
 *  the waveform across the bar, ■ stop (the words stay in the draft), ↑ stop and send. */
export function PortalDictationBar({
  activity,
  disabled,
  onStop,
  onStopAndSend,
  replyActions
}: PortalDictationBarProps) {
  const { t } = useI18n()
  const c = t.composer
  const transcribing = activity.status === 'transcribing'
  const stopRef = useRef<HTMLButtonElement>(null)
  const stopTap = useTouchTapClick()
  const sendTap = useTouchTapClick()

  // The mic button that started this is hidden now. If it had the focus, Stop takes it, so the same
  // key still turns dictation off.
  useLayoutEffect(() => {
    if (document.activeElement?.classList.contains('portal-composer-mic')) {
      stopRef.current?.focus()
    }
  }, [])

  return (
    <div className="portal-composer-strip portal-dictation-bar" data-slot="portal-dictation-bar">
      <DictationLane activity={activity} />
      {/* Beside the two buttons, never in their place: a double click on Stop or Send must not land on it. */}
      {transcribing && replyActions}
      <Tip
        delayDuration={PORTAL_TIP_DELAY}
        hoverable
        label={<TipKeybindLabel actionId="composer.dictate" text={c.stopDictation} />}
        placement="control"
      >
        <Button
          {...stopTap}
          aria-label={c.stopDictation}
          className={cn(GHOST_ICON_BTN, 'portal-dictation-stop')}
          disabled={transcribing}
          onClick={() => {
            recordAction('composer.dictate', 'click')
            onStop()
          }}
          ref={stopRef}
          size="icon"
          type="button"
          variant="ghost"
        >
          <Square className={cn('fill-current', iconSize.sm)} />
        </Button>
      </Tip>
      <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.stopAndSend} placement="control">
        <Button
          {...sendTap}
          aria-label={c.stopAndSend}
          className={cn(PRIMARY_ICON_BTN, 'portal-composer-send')}
          disabled={transcribing || disabled}
          onClick={() => {
            recordAction('composer.send', 'click')
            onStopAndSend()
          }}
          type="button"
          variant="ghost"
        >
          <Codicon name="arrow-up" size="1rem" />
        </Button>
      </Tip>
    </div>
  )
}

interface PortalDictationStripProps {
  activity: VoiceActivityState
  cancel: () => void
  onStop: () => void
  onStopAndSend: () => void
}

/** The recording row: × cancel, live waveform, elapsed time, ■ stop, ↑ stop-and-send. */
export function PortalDictationStrip({ activity, cancel, onStop, onStopAndSend }: PortalDictationStripProps) {
  const { t } = useI18n()
  const c = t.composer
  const transcribing = activity.status === 'transcribing'

  useEffect(() => {
    // Bubble phase, and only while a take is actually recording: Escape belongs to any open
    // tooltip/menu/dialog first (WCAG 1.4.13), and a transcription in flight must not be aborted
    // behind its disabled cancel button.
    if (activity.status !== 'recording') {
      return
    }

    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) {
        return
      }

      if (document.querySelector('[data-slot="tooltip-content"]') || document.querySelector(OVERLAY_SURFACE)) {
        return
      }

      event.preventDefault()
      cancel()
    }

    window.addEventListener('keydown', onKey)

    return () => window.removeEventListener('keydown', onKey)
  }, [activity.status, cancel])

  return (
    <div
      className="portal-composer-strip portal-dictation-strip"
      data-slot="portal-dictation-strip"
      data-status={activity.status}
    >
      <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.cancelDictation} placement="control">
        <Button
          aria-label={c.cancelDictation}
          className={GHOST_ICON_BTN}
          disabled={transcribing}
          onClick={cancel}
          size="icon"
          type="button"
          variant="ghost"
        >
          <Codicon name="close" size="0.875rem" />
        </Button>
      </Tip>
      <DictationLane activity={activity} />
      <span aria-hidden="true" className="portal-dictation-timer" data-slot="portal-dictation-timer">
        {formatElapsed(activity.elapsedSeconds)}
      </span>
      <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.stopDictation} placement="control">
        <Button
          aria-label={c.stopDictation}
          className={GHOST_ICON_BTN}
          disabled={transcribing}
          onClick={onStop}
          size="icon"
          type="button"
          variant="ghost"
        >
          <Square className={cn('fill-current', iconSize.xs)} />
        </Button>
      </Tip>
      <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.stopAndSend} placement="control">
        <Button
          aria-label={c.stopAndSend}
          className={cn(PRIMARY_ICON_BTN, 'portal-composer-send')}
          disabled={transcribing}
          onClick={onStopAndSend}
          type="button"
          variant="ghost"
        >
          <Codicon name="arrow-up" size="1rem" />
        </Button>
      </Tip>
    </div>
  )
}
