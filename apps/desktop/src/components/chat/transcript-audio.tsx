import { Pause, Play } from 'lucide-react'
import { type ComponentProps, type ReactNode, useRef, useState } from 'react'

import { useI18n } from '@/i18n'

// A stylized timeline keeps long or protected streams seekable without fetching
// the attachment a second time to decode peaks. Progress comes from the audio.
const bars = [
  5, 9, 15, 10, 6, 17, 24, 19, 11, 7, 12, 21, 15, 8, 5, 11, 18, 26, 19, 12, 7, 4, 8, 14, 20, 16, 9, 5, 10, 17, 23, 18,
  10, 6, 12, 16, 9, 5
]

function clock(seconds: number) {
  const whole = Math.floor(seconds)
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`
}

type Props = Pick<ComponentProps<'audio'>, 'src' | 'onError' | 'onLoadedMetadata'> & {
  name: string
  failed: boolean
  children?: ReactNode
}

export function TranscriptAudio({ name, failed, children, ...source }: Props) {
  const { t } = useI18n()
  const labels = t.transcriptAudio
  const ref = useRef<HTMLAudioElement>(null)
  const [playing, setPlaying] = useState(false)
  const [elapsed, setElapsed] = useState(0)
  const [duration, setDuration] = useState(0)

  function togglePlayback() {
    const audio = ref.current
    if (!audio) return
    if (!audio.paused) {
      audio.pause()
      return
    }
    void audio.play().catch(() => {
      // The media error handler owns the file fallback. A paused clip can be retried.
    })
  }

  return (
    <span className="my-2 block w-72 max-w-full rounded-2xl border border-(--ui-stroke-tertiary) bg-muted/35 p-3">
      <span className="flex items-center gap-2">
        <button
          type="button"
          disabled={failed}
          onClick={togglePlayback}
          aria-label={playing ? labels.pause : labels.play}
          className="grid size-10 shrink-0 place-items-center rounded-full bg-primary text-primary-foreground disabled:opacity-50"
        >
          {playing ? (
            <Pause aria-hidden className="size-4 fill-current" />
          ) : (
            <Play aria-hidden className="size-4 fill-current" />
          )}
        </button>
        <span
          dir="ltr"
          className="relative flex h-8 min-w-0 flex-1 items-center gap-0.5 rounded-sm has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-primary"
        >
          {bars.map((height, index) => (
            <span
              aria-hidden
              key={index}
              style={{ height }}
              className={`min-w-0 flex-1 rounded-full ${index < bars.length * (elapsed / (duration || 1)) ? 'bg-primary' : 'bg-muted-foreground/45'}`}
            />
          ))}
          <input
            type="range"
            aria-label={labels.position}
            aria-valuetext={`${clock(elapsed)} / ${clock(duration)}`}
            min={0}
            max={duration || 1}
            step="any"
            value={Math.min(elapsed, duration)}
            disabled={!duration || failed}
            className="absolute inset-0 m-0 h-full w-full cursor-pointer opacity-0"
            onChange={event => {
              const time = event.currentTarget.valueAsNumber
              if (ref.current) ref.current.currentTime = time
              setElapsed(time)
            }}
          />
        </span>
        <span dir="ltr" className="shrink-0 whitespace-nowrap text-xs text-muted-foreground tabular-nums">
          {duration ? clock(elapsed || playing ? elapsed : duration) : '–:––'}
        </span>
      </span>
      <audio
        aria-label={name}
        {...source}
        ref={ref}
        hidden
        preload="metadata"
        onDurationChange={event => {
          const seconds = event.currentTarget.duration
          setDuration(Number.isFinite(seconds) ? seconds : 0)
        }}
        onTimeUpdate={event => setElapsed(event.currentTarget.currentTime)}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        onEmptied={() => {
          setElapsed(0)
          setDuration(0)
          setPlaying(false)
        }}
      />
      {children}
    </span>
  )
}
