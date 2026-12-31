import type { ReadableAtom } from 'nanostores'
import { useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useResizeObserver } from '@/hooks/use-resize-observer'
import { useI18n } from '@/i18n'
import { iconSize, Loader2, Square } from '@/lib/icons'
import { OVERLAY_SURFACE } from '@/lib/keybinds/combo'
import { cn } from '@/lib/utils'

import { GHOST_ICON_BTN, PRIMARY_ICON_BTN } from '../control-classes'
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
 *  waveform cheap: only these 24 bars re-render, never the composer. Fast attack, slow decay. */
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
      const attack = level > smoothed.current ? 0.55 : 0.08

      smoothed.current += (level - smoothed.current) * attack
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
      {transcribing ? (
        <span
          aria-live="polite"
          className="portal-dictation-lane portal-dictation-processing"
          data-slot="portal-dictation-processing"
        >
          <Loader2 aria-hidden className={cn('animate-spin', iconSize.sm)} />
          <span className="portal-dictation-processing-label">{c.transcribing}</span>
        </span>
      ) : (
        <DictationWaveform levelStore={activity.levelStore} />
      )}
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
