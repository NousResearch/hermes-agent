import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'

import { Button } from '@/components/ui/button'
import { FadeScroll } from '@/components/ui/fade-scroll'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { hostHas } from '@/lib/host-capabilities'
import { iconSize, Loader2, Mic, Pause, Play, Volume2, VolumeX } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { haltVoicePlayback } from '@/lib/voice-playback'
import { activePlaybackAnalyser, pauseVoicePlayback, resumeVoicePlayback } from '@/lib/voice-playback-output'
import { sharedSpeechContext, STOPS_SPEECH } from '@/lib/voice-sound-gate'
import { $readAloudVolume } from '@/store/read-aloud-volume'
import { $voicePlayback, $voicePlaybackPaused } from '@/store/voice-playback'

import { ReadAloudVolumeSlider } from './read-aloud-volume'
import { useTouchTapClick } from './touch-text-entry'
import type { VoiceActivityState } from './types'

type BrowserAudioContext = typeof AudioContext

interface ElementAnalyser {
  analyser: AnalyserNode
}

const elementAnalysers = new WeakMap<HTMLAudioElement, ElementAnalyser>()
let playbackAudioContext: AudioContext | null = null

function getPlaybackAudioContext(): AudioContext | null {
  // A second context would still be locked in Safari, and the element plays through this one.
  if (hostHas('gestureGatedSound') && window.AudioContext) {
    return sharedSpeechContext()
  }

  if (playbackAudioContext && playbackAudioContext.state !== 'closed') {
    return playbackAudioContext
  }

  const audioWindow = window as Window & { webkitAudioContext?: BrowserAudioContext }
  const AudioContextCtor = window.AudioContext || audioWindow.webkitAudioContext

  if (!AudioContextCtor) {
    return null
  }

  playbackAudioContext = new AudioContextCtor()

  return playbackAudioContext
}

function formatElapsed(seconds: number) {
  const safeSeconds = Math.max(0, Math.floor(seconds))
  const minutes = Math.floor(safeSeconds / 60)
  const remainingSeconds = safeSeconds % 60

  return `${minutes}:${remainingSeconds.toString().padStart(2, '0')}`
}

function VoiceLevelBars({ level, active }: { active: boolean; level: number }) {
  const normalized = Math.max(0, Math.min(level, 1))
  const bars = [0.5, 0.78, 1, 0.78, 0.5]

  return (
    <div aria-hidden="true" className="flex h-4 items-center gap-0.5">
      {bars.map((weight, index) => {
        const height = active ? 0.25 + Math.min(0.68, normalized * weight) : 0.25

        return (
          <span
            className={cn(
              'w-0.5 rounded-full bg-current transition-[height,opacity] duration-100 ease-out',
              active ? 'opacity-80' : 'animate-pulse opacity-45'
            )}
            key={index}
            style={{ height: `${height * 100}%` }}
          />
        )
      })}
    </div>
  )
}

function getElementAnalyser(audioElement: HTMLAudioElement): ElementAnalyser | null {
  let entry = elementAnalysers.get(audioElement)

  if (!entry) {
    const context = getPlaybackAudioContext()

    if (!context) {
      return null
    }

    const source = context.createMediaElementSource(audioElement)
    const analyser = context.createAnalyser()

    analyser.fftSize = 512
    analyser.smoothingTimeConstant = 0.65
    source.connect(analyser)
    analyser.connect(context.destination)
    entry = { analyser }
    elementAnalysers.set(audioElement, entry)
  }

  void getPlaybackAudioContext()?.resume()

  return entry
}

const WAVE_W = 88
const WAVE_H = 16
const BAR_W = 2
const BAR_GAP = 5
const STEP = BAR_W + BAR_GAP
const BARS = Math.floor((WAVE_W + BAR_GAP) / STEP)
const X0 = Math.round((WAVE_W - (BARS * STEP - BAR_GAP)) / 2)

function PlaybackWaveform({ audioElement }: { audioElement: HTMLAudioElement | null }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current

    const ctx = canvas?.getContext('2d')

    if (!canvas || !ctx) {
      return
    }

    // A data-URL clip plays through an <audio> element; a streamed or prefetched clip plays through
    // Web Audio, whose analyser the output layer owns (and changes with every clip).
    const elementAnalyser = audioElement ? (getElementAnalyser(audioElement)?.analyser ?? null) : null
    const dpr = Math.max(1, window.devicePixelRatio || 1)
    let buf = new Uint8Array(0)

    canvas.width = Math.round(WAVE_W * dpr)
    canvas.height = Math.round(WAVE_H * dpr)
    canvas.style.width = `${WAVE_W}px`
    canvas.style.height = `${WAVE_H}px`
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.imageSmoothingEnabled = false
    ctx.fillStyle = getComputedStyle(canvas).color

    let raf = 0

    const tick = () => {
      const analyser = elementAnalyser ?? activePlaybackAnalyser()

      if (analyser && buf.length !== analyser.frequencyBinCount) {
        buf = new Uint8Array(analyser.frequencyBinCount)
      }

      if (analyser) {
        analyser.getByteFrequencyData(buf)
      } else {
        buf.fill(0)
      }

      const hi = Math.floor(buf.length * 0.9)
      ctx.clearRect(0, 0, WAVE_W, WAVE_H)

      for (let i = 0; i < BARS; i++) {
        const a = Math.floor((i / BARS) * hi)
        const b = Math.floor(((i + 1) / BARS) * hi)
        let peak = 0

        for (let j = a; j < b; j++) {
          peak = Math.max(peak, buf[j] ?? 0)
        }

        const amp = Math.sqrt(peak / 255)
        const bh = Math.max(3, Math.round((0.18 + amp * 0.82) * WAVE_H))
        ctx.fillRect(X0 + i * STEP, Math.round((WAVE_H - bh) / 2), BAR_W, bh)
      }

      raf = requestAnimationFrame(tick)
    }

    tick()

    return () => cancelAnimationFrame(raf)
  }, [audioElement])

  return <canvas aria-hidden="true" className="block h-4 w-[88px]" ref={canvasRef} />
}

export function VoiceActivity({ state }: { state: VoiceActivityState }) {
  const { t } = useI18n()
  // Subscribe the meter only: the recorder publishes level at the audio rate,
  // and re-rendering the whole composer for it was measurable voice-mode CPU.
  const level = useStore(state.levelStore)

  if (state.status === 'idle') {
    return null
  }

  const recording = state.status === 'recording'
  const title = recording ? t.composer.dictating : t.composer.transcribing

  // Rows are one icon tall (leading-5 = size-5) and the pane pads them back to
  // the h-8 it had as a single line, so the status-only pane keeps its size.
  return (
    <div
      aria-live="polite"
      className={cn(
        'flex min-h-8 items-start gap-2 rounded-xl border border-border/55 bg-muted/55 px-2.5 py-[calc(--spacing(1.5)-1px)] text-xs leading-5 text-muted-foreground',
        'shadow-[inset_0_1px_0_rgba(255,255,255,0.35)] backdrop-blur-sm'
      )}
      role="status"
    >
      <div
        className={cn(
          'flex size-5 shrink-0 items-center justify-center rounded-full',
          recording ? 'bg-primary/15 text-primary' : 'bg-primary/10 text-primary'
        )}
      >
        {recording ? <Mic className={iconSize.xs} /> : <Loader2 className={cn('animate-spin', iconSize.xs)} />}
      </div>

      <div className="flex min-w-0 flex-1 items-start gap-2">
        {state.partial ? (
          <LiveTranscript text={state.partial} title={title} />
        ) : (
          <span className="truncate font-medium text-foreground/85">{title}</span>
        )}
        <span aria-hidden="true" className="shrink-0 font-mono text-[0.6875rem] text-muted-foreground/85">
          {formatElapsed(state.elapsedSeconds)}
        </span>
      </div>

      <div className="flex h-5 shrink-0 items-center">
        <VoiceLevelBars active={recording} level={level} />
      </div>
    </div>
  )
}

/**
 * Live STT text (stt.streaming). It wraps up to three lines, then scrolls,
 * pinned to the newest words: what is being said right now stays readable.
 * The status label stays in the live region for screen readers; the text
 * itself is `aria-live="off"`, so each partial is not read out again in full.
 */
function LiveTranscript({ text, title }: { text: string; title: string }) {
  return (
    <>
      <span className="sr-only">{title}</span>
      <div aria-live="off" className="min-w-0 font-medium text-foreground/85">
        <FadeScroll className="wrap-anywhere" deps={text} fade="0.625rem" maxHeight="3.75rem">
          {text}
        </FadeScroll>
      </div>
    </>
  )
}
/** A banner click must not move focus out of the composer: the dock styles itself on focus, and a
 *  focus change shifted the row when Pause was clicked. Keyboard use is unaffected. */
const keepFocus = (event: React.MouseEvent) => event.preventDefault()

export function VoicePlaybackActivity() {
  const { t } = useI18n()
  const playback = useStore($voicePlayback)
  const paused = useStore($voicePlaybackPaused)
  const volume = useStore($readAloudVolume)
  const stopTap = useTouchTapClick(true)

  if (playback.status === 'idle' && !paused) {
    return null
  }

  const preparing = playback.status === 'preparing' && !paused
  const readAloud = playback.source !== 'voice-conversation'

  // Waiting for the tap that lets the browser play it: there is no sound to pause or draw yet.
  const blocked = playback.status === 'blocked' && !paused

  const title = paused
    ? t.composer.readingPaused
    : blocked
      ? t.composer.tapToHearReply
      : preparing
        ? t.composer.preparingAudio
        : readAloud
          ? t.composer.readingAloud
          : t.composer.speakingResponse

  return (
    <div
      aria-live="polite"
      className={cn(
        'flex h-8 items-center gap-2 rounded-xl border border-primary/20 bg-primary/10 px-2.5 text-xs text-primary',
        'shadow-[inset_0_1px_0_rgba(255,255,255,0.35)] backdrop-blur-sm'
      )}
      role="status"
    >
      <div className="flex size-5 shrink-0 items-center justify-center rounded-full bg-primary/15 text-primary">
        {paused ? (
          <Pause className={iconSize.xs} />
        ) : preparing ? (
          <Loader2 className={cn('animate-spin', iconSize.xs)} />
        ) : (
          <Volume2 className={iconSize.xs} />
        )}
      </div>

      <div className="flex min-w-0 flex-1 items-center gap-2">
        <span className="truncate font-medium leading-4 text-foreground/85">{title}</span>
        {/* The waveform keeps its slot in every state, so pausing never reflows the row. */}
        <div aria-hidden="true" className="flex h-4 w-[88px] shrink-0 items-center">
          {!preparing && !paused && !blocked && <PlaybackWaveform audioElement={playback.audioElement} />}
        </div>
      </div>

      {readAloud && (
        <Tip label={t.composer.readAloudVolume} placement="control">
          <div className="flex shrink-0 items-center gap-1 text-primary/80">
            {volume === 0 ? <VolumeX aria-hidden="true" className={iconSize.xs} /> : <Volume2 aria-hidden="true" className={iconSize.xs} />}
            <ReadAloudVolumeSlider />
          </div>
        </Tip>
      )}

      {!blocked && (
        <Button
          className="h-6 w-[4.75rem] shrink-0 justify-center gap-1 rounded-full px-2 text-[0.6875rem]"
          onClick={paused ? resumeVoicePlayback : pauseVoicePlayback}
          onMouseDown={keepFocus}
          size="sm"
          type="button"
          variant="ghost"
        >
          {paused ? <Play className={iconSize.xs} /> : <Pause className={iconSize.xs} />}
          {paused ? t.composer.resumeAudio : t.composer.pauseAudio}
        </Button>
      )}

      <Button
        {...stopTap}
        {...{ [STOPS_SPEECH]: '' }}
        className="h-6 shrink-0 gap-1 rounded-full px-2 text-[0.6875rem]"
        onClick={haltVoicePlayback}
        onMouseDown={keepFocus}
        size="sm"
        type="button"
        variant="ghost"
      >
        <VolumeX className={iconSize.xs} />
        {t.composer.stopAudio}
      </Button>
    </div>
  )
}
