import { useEffect, useRef, useState } from 'react'

import { useComposerScope } from '@/app/chat/composer/scope'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { useTranscriptOrigin } from '@/hooks/use-local-file'
import { useI18n } from '@/i18n'
import { Pause, Play } from '@/lib/icons'
import { resolveMediaDisplaySrc } from '@/lib/media'
import { dataUrlToUint8Array, MAX_MIDI_PREVIEW_BYTES } from '@/lib/midi-data'
import type { MidiWebAudioPlayer } from '@/lib/midi-player'

export function MidiPlayback({ path }: { path: string }) {
  const { connectionId, profile } = useComposerScope()
  const { sessionId } = useTranscriptOrigin()
  const visible = usePaneVisible()

  return visible ? (
    <Controls
      key={JSON.stringify([path, connectionId, profile, sessionId])}
      load={() => resolveMediaDisplaySrc(path, { connectionId, profile }, sessionId || undefined, { maxBytes: MAX_MIDI_PREVIEW_BYTES })}
    />
  ) : null
}

function formatClock(seconds: number) {
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`
}

function Controls({ load }: { load: () => Promise<string> }) {
  const { t } = useI18n()
  const player = useRef<MidiWebAudioPlayer | null>(null)
  const [state, setState] = useState<'ready' | 'loading' | 'playing' | 'failed'>('ready')
  const [duration, setDuration] = useState(0)
  const [time, setTime] = useState(0)
  const playing = state === 'playing'
  const button = useRef<HTMLButtonElement>(null)

  useEffect(() => () => player.current?.dispose(), [])

  useEffect(() => {
    if (playing) {
      const timer = window.setInterval(() => setTime(player.current!.getCurrentTime()), 150)
      return () => window.clearInterval(timer)
    }
  }, [playing])

  async function toggle() {
    if (playing) {
      player.current?.pause()
      setState('ready')
      return
    }
    setState('loading')
    try {
      if (!player.current) {
        const [url, { parseMidiBytes }, { MidiWebAudioPlayer }] = await Promise.all([
          load(),
          import('@/lib/midi-parser'),
          import('@/lib/midi-player')
        ])
        if (!button.current) {
          return
        }
        const midi = parseMidiBytes(dataUrlToUint8Array(url))
        if (!midi.notes.length || !midi.durationSec) {
          throw new Error('Empty MIDI score')
        }
        setDuration(midi.durationSec)
        player.current = new MidiWebAudioPlayer(midi, {
          onEnded: () => {
            setTime(0)
            setState('ready')
          }
        })
      }
      const started = await player.current.play()
      if (button.current) {
        setState(started ? 'playing' : 'failed')
      }
    } catch {
      setState('failed')
    }
  }

  return (
    <span className="flex w-full items-center gap-2 text-xs text-muted-foreground">
      <button
        aria-label={playing ? t.midi.pause : t.midi.play}
        className="grid size-7 shrink-0 place-items-center rounded-full bg-muted hover:bg-accent"
        disabled={state === 'loading'}
        onClick={() => void toggle()}
        ref={button}
        type="button"
      >
        {playing ? <Pause className="size-4" /> : <Play className="size-4" />}
      </button>
      {state === 'failed' ? (
        <span role="status">{t.midi.unavailable}</span>
      ) : (
        <input
          aria-label={t.midi.position}
          aria-valuetext={formatClock(time)}
          className="min-w-0 flex-1 accent-current"
          disabled={!duration}
          max={duration}
          min={0}
          onChange={event => {
            const value = event.currentTarget.valueAsNumber
            player.current?.seek(value)
            setTime(value)
          }}
          step="0.1"
          type="range"
          value={time}
        />
      )}
      {duration > 0 && (
        <span className="tabular-nums">
          {formatClock(time)} / {formatClock(duration)}
        </span>
      )}
    </span>
  )
}
