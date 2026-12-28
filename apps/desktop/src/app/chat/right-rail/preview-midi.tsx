import './preview-midi.css'

import { type CSSProperties, memo, type ReactNode, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { Slider } from '@/components/ui/slider'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { Pause, Play, StopFilled, Volume2, VolumeX, ZoomIn, ZoomOut } from '@/lib/icons'
import {
  firstNoteIndexAfter,
  isBlackKey,
  maxNoteDuration,
  type ParsedMidiFile,
  type ParsedMidiTrack,
  parseMidiBytes,
  pitchName
} from '@/lib/midi-parser'
import { MidiWebAudioPlayer } from '@/lib/midi-player'

const KEY_GUTTER_PX = 48
const KEY_LABEL_INSET = 5
const RULER_HEIGHT_PX = 26
const MIN_PX_PER_SEC = 28
const MAX_PX_PER_SEC = 320
// Chromium clamps a single scrollable element at about 33.5 million CSS pixels.
const MAX_TIMELINE_PX = 32_000_000
// Hard viewport canvas backing-store ceiling well under Chromium's 16,384 / 32,767 px GPU limits.
const MAX_VIEWPORT_CANVAS_PX = 4096

function trackColor(index: number) {
  return `--midi-track-${index % 6}`
}

function formatClock(sec: number): string {
  const safe = Math.max(0, Math.floor(sec))
  const mins = Math.floor(safe / 60)
  const rem = safe % 60
  return `${mins}:${rem.toString().padStart(2, '0')}`
}

function resolveCanvasColors(el: HTMLElement, tracks: ParsedMidiTrack[]) {
  const style = window.getComputedStyle(el)
  const color = (name: string) => style.getPropertyValue(name).trim()

  return {
    barLine: color('--ui-stroke-secondary'),
    blackKeyRow: color('--midi-sharp'),
    cOctaveLine: color('--ui-stroke-secondary'),
    cornerBg: color('--midi-key'),
    keyBlack: color('--midi-black-key'),
    keyBorder: color('--ui-stroke-secondary'),
    keyWhite: color('--midi-white-key'),
    keyLabel: color('--midi-label'),
    mutedText: color('--ui-text-secondary'),
    rowLine: color('--midi-rule'),
    rulerBg: color('--midi-key'),
    font: style.fontFamily,
    tracks: new Map(tracks.map((track, i) => [track.index, color(trackColor(i))]))
  }
}

function MidiButton({
  label,
  tip = label,
  children,
  onClick,
  pressed,
  disabled,
  primary
}: {
  label: string
  tip?: string
  children: ReactNode
  onClick: () => void
  pressed?: boolean
  disabled?: boolean
  primary?: boolean
}) {
  return (
    <Tip label={tip}>
      <Button
        aria-label={label}
        aria-pressed={pressed}
        className={
          primary ? 'bg-(--midi-fill) text-(--midi-on-fill) hover:bg-(--midi-fill) hover:opacity-90' : undefined
        }
        disabled={disabled}
        onClick={onClick}
        size={primary ? 'icon-sm' : 'icon-compact'}
        type="button"
        variant={primary ? 'default' : 'ghost'}
      >
        {children}
      </Button>
    </Tip>
  )
}

const MidiTracks = memo(function MidiTracks({
  tracks,
  muted,
  solo,
  onMute,
  onSolo
}: {
  tracks: ParsedMidiTrack[]
  muted: Set<number>
  solo: number | null
  onMute: (index: number) => void
  onSolo: (index: number) => void
}) {
  const { t } = useI18n()
  const multiple = tracks.length > 1

  return (
    <div
      aria-label={t.midi.tracks}
      className="max-h-[min(35%,11rem)] shrink-0 overflow-y-auto border-t border-(--ui-stroke-secondary)"
      role="list"
    >
      {tracks.map((track, i) => {
        const audible = solo === null ? !muted.has(track.index) : solo === track.index
        const range = `${pitchName(track.minPitch!)}–${pitchName(track.maxPitch!)}`

        return (
          <div
            className="flex items-center gap-3 border-b border-(--ui-stroke-tertiary) px-3 py-2 text-xs last:border-0"
            key={track.index}
            role="listitem"
          >
            <span
              className="h-6 w-1 shrink-0 rounded-full"
              style={{ backgroundColor: `var(${trackColor(i)})`, opacity: audible ? 1 : 0.3 }}
            />
            <div className="midi-track flex min-w-0 flex-1 gap-x-2">
              <span className="truncate font-medium" title={track.name}>
                {track.name}
              </span>
              {track.instrument !== track.name && (
                <span className="truncate text-(--ui-text-tertiary)" title={track.instrument}>
                  {track.instrument}
                </span>
              )}
            </div>
            <div className="midi-track flex shrink-0 gap-x-3 text-end text-(--ui-text-secondary) tabular-nums">
              <span>{t.midi.notes(track.noteCount)}</span>
              <span className="w-16 text-(--ui-text-tertiary)" dir="ltr">
                {range}
              </span>
            </div>
            {multiple && (
              <div className="flex gap-0.5">
                <MidiButton
                  label={`${t.midi.muteTrack} ${track.name}`}
                  onClick={() => onMute(track.index)}
                  pressed={muted.has(track.index)}
                >
                  M
                </MidiButton>
                <MidiButton
                  label={`${t.midi.solo} ${track.name}`}
                  onClick={() => onSolo(track.index)}
                  pressed={solo === track.index}
                >
                  S
                </MidiButton>
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
})

function isInteractiveTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false
  }

  return Boolean(target.closest('button, input:not([type=range]), select, textarea, a, [contenteditable="true"]'))
}

export function PreviewMidi({ bytes, label }: { bytes: Uint8Array; label: string }) {
  const { t } = useI18n()
  const parsedResult = useMemo<{ error: string | null; midi: ParsedMidiFile | null }>(() => {
    try {
      return { error: null, midi: parseMidiBytes(bytes) }
    } catch (err) {
      return { error: err instanceof Error ? err.message : String(err), midi: null }
    }
  }, [bytes])

  if (parsedResult.error || !parsedResult.midi) {
    return <EmptyState description={parsedResult.error} title={t.midi.invalid} />
  }

  if (!parsedResult.midi.notes.length) {
    return <EmptyState className="h-full" description={parsedResult.midi.warnings.length ? t.midi.incomplete : label} title={t.midi.empty} />
  }

  return <MidiRollSurface label={label} midi={parsedResult.midi} />
}

function MidiRollSurface({ label, midi }: { label: string; midi: ParsedMidiFile }) {
  const { t } = useI18n()
  const paneVisible = usePaneVisible()
  const [playing, setPlaying] = useState(false)
  const [currentSec, setCurrentSec] = useState(0)
  const [muted, setMuted] = useState(false)
  const [mutedTracks, setMutedTracks] = useState<Set<number>>(() => new Set())
  const [soloTrack, setSoloTrack] = useState<number | null>(null)
  const [zoom, setZoom] = useState<number | null>(null)
  const playRequest = useRef(0)
  const [audioError, setAudioError] = useState(false)
  const [themeVersion, setThemeVersion] = useState(0)
  const [viewport, setViewport] = useState({ height: 320, width: 640 })
  const [scrollPos, setScrollPos] = useState({ left: 0, top: 0 })

  const scrollRef = useRef<HTMLDivElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const containerRef = useRef<HTMLDivElement | null>(null)
  const playheadRef = useRef<HTMLDivElement | null>(null)

  const [player, setPlayer] = useState<MidiWebAudioPlayer | null>(null)
  const maxNoteDur = useMemo(() => maxNoteDuration(midi.notes), [midi.notes])

  const noteTracks = useMemo(() => {
    if (midi.notes.length === midi.totalNotes) {
      return midi.tracks.filter(track => track.noteCount > 0)
    }
    const tracks = midi.tracks.map(track => ({ ...track, noteCount: 0, minPitch: 127, maxPitch: 0 }))
    for (const note of midi.notes) {
      const track = tracks[note.track]!
      track.noteCount += 1
      track.minPitch = Math.min(track.minPitch, note.pitch)
      track.maxPitch = Math.max(track.maxPitch, note.pitch)
    }
    return tracks.filter(track => track.noteCount > 0)
  }, [midi])
  const gridHeight = viewport.height - RULER_HEIGHT_PX
  const visibleRows = Math.ceil(gridHeight / 16)
  const rowCount = Math.min(128, Math.max(visibleRows, midi.maxPitch - midi.minPitch + 7))
  const rowHeight = Math.max(9, gridHeight / rowCount)
  const fit = (viewport.width - KEY_GUTTER_PX) / (midi.durationSec + 0.5)
  const maxZoom = Math.min(MAX_PX_PER_SEC, MAX_TIMELINE_PX / (midi.durationSec + 0.5))
  const pxPerSec = Math.min(maxZoom, zoom ?? Math.max(MIN_PX_PER_SEC, fit))
  const pitchMin = Math.max(0, Math.min(128 - rowCount, Math.round((midi.minPitch + midi.maxPitch + 1 - rowCount) / 2)))
  const pitchMax = pitchMin + rowCount - 1
  const endPadding = Math.max(14, pxPerSec * 0.5)
  const timelineWidth = Math.max(viewport.width - KEY_GUTTER_PX, Math.ceil(midi.durationSec * pxPerSec + endPadding))
  const totalWidth = KEY_GUTTER_PX + timelineWidth
  const totalHeight = RULER_HEIGHT_PX + rowCount * rowHeight

  const zoomStartSec = useRef(0)
  const changeZoom = (next: number) => {
    zoomStartSec.current = (scrollRef.current?.scrollLeft ?? 0) / pxPerSec
    setZoom(next)
  }

  useLayoutEffect(() => {
    const scroller = scrollRef.current
    if (scroller && zoom !== null) {
      const nextLeft = zoomStartSec.current * zoom
      scroller.scrollLeft = nextLeft
      setScrollPos(prev => (prev.left === scroller.scrollLeft ? prev : { ...prev, left: scroller.scrollLeft }))
    }
  }, [zoom])

  const resetTransport = useCallback(() => {
    playRequest.current += 1
    setPlaying(false)
    setCurrentSec(0)
    scrollRef.current?.scrollTo?.({ left: 0 })
  }, [])

  useEffect(() => {
    const instance = new MidiWebAudioPlayer(midi, { onEnded: resetTransport })
    setPlayer(instance)
    setZoom(null)
    resetTransport()
    setMutedTracks(new Set())
    setSoloTrack(null)
    setAudioError(false)

    return () => instance.dispose()
  }, [midi, resetTransport])

  const pause = useCallback(() => {
    if (player) {
      playRequest.current += 1
      player.pause()
      setCurrentSec(player.getCurrentTime())
      setPlaying(false)
    }
  }, [player])

  useEffect(() => {
    if (!paneVisible) {
      pause()
    }
  }, [paneVisible, pause])

  useEffect(() => {
    player?.setMuted(muted)
  }, [muted, player])

  useEffect(() => {
    player?.setTrackFilters(mutedTracks, soloTrack)
  }, [mutedTracks, player, soloTrack])

  // Canvas pixels need repainting when the shell changes its inherited theme tokens.
  useEffect(() => {
    const observer = new MutationObserver(() => setThemeVersion(v => v + 1))
    observer.observe(document.documentElement, {
      attributeFilter: ['class', 'style', 'data-shell', 'data-hermes-mode', 'data-hermes-theme', 'data-portal-accent'],
      attributes: true
    })
    return () => observer.disconnect()
  }, [])

  // Track visible scroll viewport dimensions (keeps canvas backing store small at any song duration).
  useEffect(() => {
    const scroller = scrollRef.current

    if (!scroller) {
      return
    }

    const measure = () => {
      const w = Math.max(160, Math.min(MAX_VIEWPORT_CANVAS_PX, Math.floor(scroller.clientWidth || 640)))
      const h = Math.max(120, Math.min(MAX_VIEWPORT_CANVAS_PX, Math.floor(scroller.clientHeight || 320)))
      setViewport(prev => (prev.width === w && prev.height === h ? prev : { height: h, width: w }))
    }

    measure()

    if (typeof ResizeObserver === 'undefined') {
      return
    }

    const ro = new ResizeObserver(measure)
    ro.observe(scroller)
    return () => ro.disconnect()
  }, [])

  // Position the decoupled playhead overlay without touching the canvas.
  const updatePlayheadOverlay = useCallback(
    (sec: number, scrollLeft: number) => {
      const el = playheadRef.current

      if (!el) {
        return
      }

      const viewX = KEY_GUTTER_PX + sec * pxPerSec - scrollLeft
      const visible = viewX >= KEY_GUTTER_PX && viewX <= viewport.width + 2
      el.style.opacity = visible ? '1' : '0'
      el.style.transform = `translate3d(${viewX}px, 0, 0)`
    },
    [pxPerSec, viewport.width]
  )

  useEffect(() => {
    updatePlayheadOverlay(currentSec, scrollPos.left)
  }, [currentSec, scrollPos.left, updatePlayheadOverlay])

  // Smooth playhead animation decoupled from static canvas redraws.
  useEffect(() => {
    if (!playing || !player) {
      return
    }

    let rafId = 0
    let lastClockSec = -1

    const tick = () => {
      if (!player.isPlaying) {
        return
      }

      const now = player.getCurrentTime()
      const scroller = scrollRef.current
      let nextScrollLeft = scroller?.scrollLeft ?? 0

      if (scroller) {
        const headX = KEY_GUTTER_PX + now * pxPerSec
        const viewLeft = scroller.scrollLeft
        const viewRight = viewLeft + scroller.clientWidth

        if (headX > viewRight - 64 || headX < viewLeft + KEY_GUTTER_PX) {
          const limit = scroller.scrollWidth - scroller.clientWidth
          nextScrollLeft = Math.min(limit, Math.max(0, headX - scroller.clientWidth * 0.25))
          if (nextScrollLeft !== viewLeft) {
            scroller.scrollLeft = nextScrollLeft
          }
        }
      }

      updatePlayheadOverlay(now, nextScrollLeft)

      // Update React slider/clock state at ~15 Hz rather than redrawing canvas every frame.
      if (Math.abs(now - lastClockSec) >= 0.06) {
        lastClockSec = now
        setCurrentSec(now)
      }

      rafId = window.requestAnimationFrame(tick)
    }

    rafId = window.requestAnimationFrame(tick)
    return () => window.cancelAnimationFrame(rafId)
  }, [player, playing, pxPerSec, updatePlayheadOverlay])

  // Render ONLY the visible viewport window onto the sticky HiDPI canvas (no 32k overflow, no 60fps realloc).
  useEffect(() => {
    const canvas = canvasRef.current
    const host = containerRef.current

    if (!canvas || !host) {
      return
    }

    const ctx = canvas.getContext('2d')

    if (!ctx) {
      return
    }

    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const viewW = Math.min(MAX_VIEWPORT_CANVAS_PX, Math.max(160, viewport.width))
    const viewH = Math.min(MAX_VIEWPORT_CANVAS_PX, Math.max(120, viewport.height))
    const backingW = Math.min(MAX_VIEWPORT_CANVAS_PX, Math.floor(viewW * dpr))
    const backingH = Math.min(MAX_VIEWPORT_CANVAS_PX, Math.floor(viewH * dpr))

    if (canvas.width !== backingW || canvas.height !== backingH) {
      canvas.width = backingW
      canvas.height = backingH
    }

    ctx.setTransform(backingW / viewW, 0, 0, backingH / viewH, 0, 0)
    const colors = resolveCanvasColors(host, noteTracks)
    ctx.clearRect(0, 0, viewW, viewH)

    const scrollLeft = scrollPos.left
    const scrollTop = scrollPos.top
    const visibleStartSec = Math.max(0, scrollLeft / pxPerSec)
    const visibleEndSec = (scrollLeft + viewW - KEY_GUTTER_PX) / pxPerSec

    // 1. Visible pitch rows (clipped to timeline area below ruler & right of key gutter)
    ctx.save()
    ctx.beginPath()
    ctx.rect(KEY_GUTTER_PX, RULER_HEIGHT_PX, Math.max(0, viewW - KEY_GUTTER_PX), Math.max(0, viewH - RULER_HEIGHT_PX))
    ctx.clip()

    const firstRow = Math.max(0, Math.floor(scrollTop / rowHeight))
    const lastRow = Math.min(rowCount - 1, Math.ceil((scrollTop + viewH - RULER_HEIGHT_PX) / rowHeight))

    for (let r = firstRow; r <= lastRow; r += 1) {
      const pitch = pitchMax - r
      const y = RULER_HEIGHT_PX + r * rowHeight - scrollTop

      if (isBlackKey(pitch)) {
        ctx.fillStyle = colors.blackKeyRow
        ctx.fillRect(KEY_GUTTER_PX, y, viewW - KEY_GUTTER_PX, rowHeight)
      }

      ctx.strokeStyle = pitch % 12 === 0 ? colors.cOctaveLine : colors.rowLine
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(KEY_GUTTER_PX, y + rowHeight + 0.5)
      ctx.lineTo(viewW, y + rowHeight + 0.5)
      ctx.stroke()
    }

    // 2. Visible bar grid lines
    for (const bar of midi.barLines) {
      if (bar.sec < visibleStartSec - 0.1) {
        continue
      }

      if (bar.sec > visibleEndSec + 0.1) {
        break
      }

      const x = KEY_GUTTER_PX + bar.sec * pxPerSec - scrollLeft
      ctx.strokeStyle = colors.barLine
      ctx.beginPath()
      ctx.moveTo(x + 0.5, RULER_HEIGHT_PX)
      ctx.lineTo(x + 0.5, viewH)
      ctx.stroke()
    }

    const drawVisibleNotes = () => {
      const startIdx = firstNoteIndexAfter(midi.notes, maxNoteDur, visibleStartSec)

      for (let i = startIdx; i < midi.notes.length; i += 1) {
        const note = midi.notes[i]!

        if (note.startSec > visibleEndSec) {
          break
        }

        if (note.endSec < visibleStartSec || note.pitch < pitchMin || note.pitch > pitchMax) {
          continue
        }

        const row = pitchMax - note.pitch
        const y = RULER_HEIGHT_PX + row * rowHeight - scrollTop + 1

        if (y + rowHeight < RULER_HEIGHT_PX || y > viewH) {
          continue
        }

        const audible = soloTrack !== null ? note.track === soloTrack : !mutedTracks.has(note.track)
        const x = KEY_GUTTER_PX + note.startSec * pxPerSec - scrollLeft
        const w = Math.max(3, (note.endSec - note.startSec) * pxPerSec)
        const h = rowHeight - 2

        ctx.globalAlpha = audible ? 0.72 + (note.velocity / 127) * 0.28 : 0.15
        ctx.fillStyle = colors.tracks.get(note.track)!
        ctx.beginPath()
        ctx.roundRect(x, y, w, h, 2)
        ctx.fill()
      }
    }

    drawVisibleNotes()
    ctx.globalAlpha = 1
    ctx.restore()

    const drawKeyboard = () => {
      const sharpWidth = KEY_GUTTER_PX / 2
      ctx.save()
      ctx.beginPath()
      ctx.rect(0, RULER_HEIGHT_PX, KEY_GUTTER_PX, Math.max(0, viewH - RULER_HEIGHT_PX))
      ctx.clip()
      ctx.font = `500 ${Math.min(11, rowHeight)}px ${colors.font}`
      ctx.textBaseline = 'middle'
      ctx.textAlign = 'right'
      ctx.fillStyle = colors.keyWhite
      ctx.fillRect(0, RULER_HEIGHT_PX, KEY_GUTTER_PX, viewH)
      ctx.strokeStyle = colors.keyBorder

      for (let r = firstRow; r <= lastRow; r += 1) {
        const pitch = pitchMax - r
        const y = RULER_HEIGHT_PX + r * rowHeight - scrollTop
        const center = y + rowHeight / 2
        const sharp = isBlackKey(pitch)

        if (sharp) {
          ctx.fillStyle = colors.keyBlack
          ctx.fillRect(0, y, sharpWidth, rowHeight)
        }

        // Only B/C and E/F share a border without a black key between them.
        if (sharp || pitch % 12 === 0 || pitch % 12 === 5) {
          const edge = Math.floor(sharp ? center : y + rowHeight) + 0.5
          ctx.beginPath()
          ctx.moveTo(sharp ? sharpWidth : 0, edge)
          ctx.lineTo(KEY_GUTTER_PX, edge)
          ctx.stroke()
        }

        if (pitch % 12 === 0) {
          ctx.fillStyle = colors.keyLabel
          ctx.fillText(pitchName(pitch), KEY_GUTTER_PX - KEY_LABEL_INSET, center)
        }
      }

      ctx.restore()
    }

    drawKeyboard()

    const drawBarRuler = () => {
      ctx.fillStyle = colors.rulerBg
      ctx.fillRect(KEY_GUTTER_PX, 0, viewW - KEY_GUTTER_PX, RULER_HEIGHT_PX)
      ctx.font = `500 11px ${colors.font}`
      ctx.textBaseline = 'middle'

      let nextLabelX = KEY_GUTTER_PX - 2
      for (const bar of midi.barLines) {
        if (bar.sec < visibleStartSec - 0.5) {
          continue
        }

        if (bar.sec > visibleEndSec + 0.5) {
          break
        }

        const x = KEY_GUTTER_PX + bar.sec * pxPerSec - scrollLeft

        if (x < KEY_GUTTER_PX - 2) {
          continue
        }

        ctx.strokeStyle = colors.barLine
        ctx.beginPath()
        ctx.moveTo(x + 0.5, 0)
        ctx.lineTo(x + 0.5, RULER_HEIGHT_PX)
        ctx.stroke()
        if (x >= nextLabelX) {
          const label = String(bar.bar)
          ctx.fillStyle = colors.mutedText
          ctx.fillText(label, x + 7, RULER_HEIGHT_PX / 2)
          nextLabelX = x + ctx.measureText(label).width + 12
        }
      }
    }

    drawBarRuler()

    // 6. Sticky top-left corner + divider hairlines
    ctx.fillStyle = colors.cornerBg
    ctx.fillRect(0, 0, KEY_GUTTER_PX, RULER_HEIGHT_PX)
    ctx.strokeStyle = colors.keyBorder
    ctx.beginPath()
    ctx.moveTo(0, RULER_HEIGHT_PX + 0.5)
    ctx.lineTo(viewW, RULER_HEIGHT_PX + 0.5)
    ctx.moveTo(KEY_GUTTER_PX + 0.5, 0)
    ctx.lineTo(KEY_GUTTER_PX + 0.5, viewH)
    ctx.stroke()
  }, [
    maxNoteDur,
    midi,
    mutedTracks,
    noteTracks,
    pitchMax,
    pitchMin,
    pxPerSec,
    rowCount,
    rowHeight,
    scrollPos.left,
    scrollPos.top,
    soloTrack,
    themeVersion,
    viewport.height,
    viewport.width
  ])

  const togglePlay = useCallback(async () => {
    if (!player) {
      return
    }

    if (playing) {
      pause()
      return
    }

    const request = ++playRequest.current
    setAudioError(false)
    const started = await player.play()

    if (player.isDisposed || request !== playRequest.current) {
      return
    }

    setPlaying(started)
    setAudioError(!started)
  }, [pause, player, playing])

  const handleStop = useCallback(() => {
    player?.stop()
    resetTransport()
  }, [player, resetTransport])

  const handleSeek = useCallback(
    (nextSec: number) => {
      const clamped = Math.min(midi.durationSec, Math.max(0, nextSec))
      player?.seek(clamped)
      setCurrentSec(clamped)
      const scroller = scrollRef.current
      if (scroller) {
        const x = clamped * pxPerSec
        const width = scroller.clientWidth - KEY_GUTTER_PX
        if (x < scroller.scrollLeft || x >= scroller.scrollLeft + width) {
          scroller.scrollLeft = Math.max(0, x - width / 2)
        }
      }
    },
    [midi.durationSec, player, pxPerSec]
  )

  const handleCanvasClick = useCallback(
    (event: React.MouseEvent<HTMLCanvasElement>) => {
      containerRef.current?.focus({ preventScroll: true })
      const rect = event.currentTarget.getBoundingClientRect()
      const clickX = event.clientX - rect.left

      if (clickX < KEY_GUTTER_PX) {
        return
      }

      const scrollLeft = scrollRef.current?.scrollLeft ?? 0
      const timelineX = clickX - KEY_GUTTER_PX + scrollLeft
      handleSeek(timelineX / pxPerSec)
    },
    [handleSeek, pxPerSec]
  )

  const handleScroll = useCallback((event: React.UIEvent<HTMLDivElement>) => {
    const el = event.currentTarget
    const nextLeft = el.scrollLeft
    const nextTop = el.scrollTop
    setScrollPos(prev => (prev.left === nextLeft && prev.top === nextTop ? prev : { left: nextLeft, top: nextTop }))
  }, [])

  const toggleTrackMute = useCallback((trackIndex: number) => {
    setMutedTracks(prev => {
      const next = new Set(prev)

      if (next.has(trackIndex)) {
        next.delete(trackIndex)
      } else {
        next.add(trackIndex)
      }

      return next
    })
  }, [])

  const toggleTrackSolo = useCallback((trackIndex: number) => {
    setSoloTrack(prev => (prev === trackIndex ? null : trackIndex))
  }, [])

  const { bpm, key, meter } = midi.timingAt(currentSec)
  const tempoMap = useMemo(
    () =>
      midi.tempos
        .slice(0, 8)
        .map(event => Math.round(event.bpm))
        .join(' → '),
    [midi.tempos]
  )
  const canvasSummary = `${t.midi.roll} · ${label} · ${t.midi.notes(midi.notes.length)} · ${formatClock(midi.durationSec)}`
  const position = currentSec / (midi.durationSec || 1)

  return (
    <div
      aria-label={label}
      className="midi-preview flex h-full w-full flex-col overflow-hidden text-(--ui-text-primary) outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-(--midi-ink)"
      onKeyDown={event => {
        if (event.code === 'Space' && !isInteractiveTarget(event.target)) {
          event.preventDefault()
          if (!event.repeat) {
            void togglePlay()
          }
        }
      }}
      ref={containerRef}
      role="region"
      tabIndex={0}
    >
      <div className="shrink-0 space-y-3 px-3 py-3">
        <div className="flex flex-wrap items-center gap-1">
          <MidiButton label={playing ? t.midi.pause : t.midi.play} onClick={() => void togglePlay()} primary>
            {playing ? <Pause /> : <Play className="fill-current" />}
          </MidiButton>
          <MidiButton disabled={!playing && currentSec === 0} label={t.midi.stop} onClick={handleStop}>
            <StopFilled />
          </MidiButton>
          <span className="mx-1 text-sm font-medium tabular-nums" dir="ltr">
            {formatClock(currentSec)}{' '}
            <span className="text-(--ui-text-tertiary)">/ {formatClock(midi.durationSec)}</span>
          </span>
          <div className="ms-auto flex items-center">
            <MidiButton
              label={t.midi.mute}
              onClick={() => setMuted(v => !v)}
              pressed={muted}
              tip={muted ? t.midi.unmute : t.midi.mute}
            >
              {muted ? <VolumeX /> : <Volume2 />}
            </MidiButton>
            <span className="mx-1 h-4 border-s border-(--ui-stroke-secondary)" />
            <MidiButton
              disabled={pxPerSec <= MIN_PX_PER_SEC}
              label={t.midi.zoomOut}
              onClick={() => changeZoom(Math.max(MIN_PX_PER_SEC, Math.round(pxPerSec * 0.78)))}
            >
              <ZoomOut />
            </MidiButton>
            <MidiButton
              disabled={pxPerSec >= maxZoom}
              label={t.midi.zoomIn}
              onClick={() => changeZoom(Math.min(maxZoom, Math.round(pxPerSec * 1.28)))}
            >
              <ZoomIn />
            </MidiButton>
          </div>
        </div>
        <Slider
          aria-label={t.midi.position}
          aria-valuetext={formatClock(currentSec)}
          className="block w-full"
          dir="ltr"
          max={Math.max(0.01, midi.durationSec)}
          min={0}
          onChange={event => handleSeek(event.currentTarget.valueAsNumber)}
          onKeyDown={event => {
            if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
              event.preventDefault()
              handleSeek(event.currentTarget.valueAsNumber + (event.key === 'ArrowRight' ? 1 : -1))
            }
          }}
          step={0.01}
          style={{ '--position': `${position * 100}%`, accentColor: 'var(--midi-ink)' } as CSSProperties}
          value={currentSec}
        />
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-(--ui-text-secondary) tabular-nums">
          <Tip
            label={
              midi.ppqn && midi.tempos.length > 1 ? `${tempoMap} BPM${midi.tempos.length > 8 ? '…' : ''}` : undefined
            }
          >
            <span>{bpm !== null ? `${Math.round(bpm)} BPM` : `SMPTE ${Number(midi.smpteFps!.toFixed(2))} fps`}</span>
          </Tip>
          {meter && <span>{meter.numerator}/{meter.denominator}</span>}
          {key && <span>{key}</span>}
          <span className="ms-auto text-(--ui-text-tertiary)">SMF {midi.format}</span>
          {noteTracks.length > 1 && <span>{t.midi.notes(midi.notes.length)}</span>}
        </div>
        {midi.warnings.length > 0 && (
          <p className="text-xs text-(--ui-text-secondary)" role="status">
            {t.midi.incomplete}
          </p>
        )}
        {audioError && (
          <p className="text-xs text-destructive" role="alert">
            {t.midi.unavailable}
          </p>
        )}
      </div>

      {/* Virtualized viewport piano roll + decoupled playhead overlay */}
      <div
        className="relative min-h-0 flex-1 overflow-auto border-t border-(--ui-stroke-secondary)"
        dir="ltr"
        onScroll={handleScroll}
        ref={scrollRef}
      >
        <div className="relative" style={{ height: `${totalHeight}px`, width: `${totalWidth}px` }}>
          <div
            className="sticky left-0 top-0 overflow-hidden"
            style={{ height: `${viewport.height}px`, width: `${viewport.width}px` }}
          >
            <canvas
              aria-label={canvasSummary}
              className="block cursor-crosshair"
              onClick={handleCanvasClick}
              ref={canvasRef}
              role="img"
              style={{ height: `${viewport.height}px`, width: `${viewport.width}px` }}
            />
            <div
              aria-hidden="true"
              className="midi-playhead pointer-events-none absolute bottom-0 left-0 top-0 w-px bg-current text-(--midi-ink) will-change-transform"
              ref={playheadRef}
              style={{ transform: `translate3d(${KEY_GUTTER_PX}px, 0, 0)` }}
            />
          </div>
        </div>
      </div>

      <MidiTracks
        muted={mutedTracks}
        onMute={toggleTrackMute}
        onSolo={toggleTrackSolo}
        solo={soloTrack}
        tracks={noteTracks}
      />
    </div>
  )
}
