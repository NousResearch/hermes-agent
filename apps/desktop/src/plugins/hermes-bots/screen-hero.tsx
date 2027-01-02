/**
 * Screen hero — the big preview of a bot's computer at the top of its pane.
 *
 * Shows a live thumbnail (one `display.thumbnail` JPEG every few seconds while
 * the screen runs and the hero is on screen), or an honest placeholder for
 * stopped / not installed / unsupported. Clicking it opens the full Screen pane
 * where the user can take over.
 */

import { Codicon } from '@hermes/plugin-sdk'
import { useEffect, useRef, useState } from 'react'

import { botSelectionKey } from './data'
import { useBots } from './i18n'
import { displayRequest, type DisplayThumbnail, isManagedBackend } from './screen-connection'
import { openBotScreen } from './screen-open'
import { type PortalTone, useScreenPortalState } from './screen-portal'
import type { BotMeta, RosterRow } from './types'

const REFRESH_MS = 4000
const STALE_AFTER = 3

function useLiveThumbnail(bot: RosterRow, running: boolean) {
  const [dataUrl, setDataUrl] = useState<string | null>(null)
  // Consecutive failed refreshes; past STALE_AFTER the frame is shown dimmed as "last seen" so a
  // dead gateway never keeps looking live. Success resets it.
  const [misses, setMisses] = useState(0)
  // The backend withholds frames while a human holds the screen; that is a
  // deliberate answer, not a failed refresh, so it never ages into "stale".
  const [suppressed, setSuppressed] = useState(false)
  const boxRef = useRef<HTMLButtonElement | null>(null)

  useEffect(() => {
    if (!running) {
      setDataUrl(null)
      setMisses(0)
      setSuppressed(false)

      return
    }

    let cancelled = false
    let timer: number | null = null
    let visible = true

    const observer =
      typeof IntersectionObserver === 'undefined'
        ? null
        : new IntersectionObserver(entries => {
            visible = entries.some(entry => entry.isIntersecting)
          })

    if (observer && boxRef.current) {
      observer.observe(boxRef.current)
    }

    const tick = () => {
      if (cancelled) {
        return
      }

      if (!visible || document.hidden) {
        timer = window.setTimeout(tick, REFRESH_MS)

        return
      }

      void displayRequest<DisplayThumbnail>(bot, 'display.thumbnail')
        .then(result => {
          if (!cancelled) {
            setDataUrl(result.data_url ?? null)
            setSuppressed(result.suppressed === 'human_has_control')
            setMisses(0)
          }
        })
        .catch(() => {
          if (!cancelled) {
            setMisses(prev => prev + 1) // the last good frame stays up, marked stale past STALE_AFTER
          }
        })
        .finally(() => {
          if (!cancelled) {
            timer = window.setTimeout(tick, REFRESH_MS)
          }
        })
    }

    tick()

    return () => {
      cancelled = true
      observer?.disconnect()

      if (timer !== null) {
        window.clearTimeout(timer)
      }
    }
  }, [bot, running])

  return { dataUrl, boxRef, stale: misses >= STALE_AFTER, suppressed }
}

const TONE_RING: Partial<Record<PortalTone, string>> = {
  human: 'ring-2 ring-ds-danger/80',
  other: 'ring-2 ring-ds-warning/70'
}

// The dot sits on the always-black caption scrim, not on a themed surface, so it keeps fixed
// bright tints rather than the light/dark ds- status roles.
const HERO_DOT_CLASS: Partial<Record<PortalTone | 'idle', string>> = {
  human: 'bg-red-400',
  live: 'bg-emerald-400',
  other: 'bg-amber-400'
}
export function ScreenHero({ bot, meta }: { bot: RosterRow; meta?: BotMeta | null }) {
  // A profile switch must discard the previous owner's pixels before painting.
  return <ScreenHeroContent bot={bot} key={botSelectionKey(bot)} meta={meta} />
}

function ScreenHeroContent({ bot, meta }: { bot: RosterRow; meta?: BotMeta | null }) {
  const t = useBots()
  const { tone } = useScreenPortalState(bot)
  const running = tone === 'live' || tone === 'human' || tone === 'other'
  const { dataUrl, boxRef, stale, suppressed } = useLiveThumbnail(bot, running)

  if (tone === 'unsupported' || tone === 'unavailable') {
    return null
  }

  const caption = suppressed
    ? t.screen.heroSuppressed
    : stale
      ? t.screen.heroStale
      : {
          live: t.screen.portalWatching,
          human: t.screen.portalYouControl,
          other: t.screen.portalOtherControls,
          off: t.screen.heroStopped,
          missing: t.screen.heroNotInstalled,
          unsupported: t.screen.portalUnsupported,
          unavailable: isManagedBackend(bot) ? t.screen.portalUnavailableManaged : t.screen.portalUnavailable,
          unknown: t.screen.heroConnecting
        }[tone]

  const cta = running
    ? t.screen.heroOpenLive
    : tone === 'missing'
      ? t.screen.heroInstall
      : tone === 'off'
        ? t.screen.heroStart
        : ''
  const dotState: PortalTone | 'idle' = running && !stale ? tone : 'idle'
  const dotToneClass = HERO_DOT_CLASS[dotState] ?? 'bg-white/40'

  return (
    <button
      aria-label={`${t.screen.portalTitle}: ${caption}`}
      className={`group relative block w-full overflow-hidden rounded-lg border border-(--ui-stroke-secondary) bg-black text-left ${TONE_RING[tone] ?? ''}`}
      data-slot="bot-screen-hero"
      data-tone={tone}
      onClick={() => openBotScreen(bot, meta ?? null)}
      ref={boxRef}
      style={{ aspectRatio: '16 / 10' }}
      type="button"
    >
      {dataUrl ? (
        <img
          alt=""
          className={
            stale
              ? 'absolute inset-0 size-full object-cover opacity-40 grayscale'
              : 'absolute inset-0 size-full object-cover'
          }
          draggable={false}
          src={dataUrl}
        />
      ) : (
        <span className="absolute inset-0 grid place-items-center bg-[radial-gradient(ellipse_at_center,rgba(255,255,255,0.08),transparent_70%)]">
          <Codicon
            className="text-[2.25rem] text-white/30"
            name={running ? 'loading' : tone === 'missing' ? 'cloud-download' : 'vm'}
          />
        </span>
      )}

      <span
        className="absolute inset-x-0 bottom-0 flex items-center gap-2 bg-gradient-to-t from-black/85 to-black/0 px-2.5 pb-2 pt-6 text-white"
        data-slot="bot-screen-hero-caption"
      >
        <span
          className={`size-2 shrink-0 rounded-full ${dotToneClass}`}
          data-slot="bot-screen-hero-dot"
          data-state={dotState}
        />
        <span className="min-w-0 flex-1">
          <span className="block truncate text-xs font-medium" data-slot="bot-screen-hero-title">
            {t.screen.portalTitle}
          </span>
          <span className="block truncate text-[0.65rem] text-white/70" data-slot="bot-screen-hero-sub">
            {caption}
          </span>
        </span>
        {cta ? (
          <span
            className="flex shrink-0 items-center gap-1 rounded-md bg-white/15 px-2 py-1 text-[0.65rem] font-medium backdrop-blur-sm transition-colors group-hover:bg-white/25"
            data-slot="bot-screen-hero-cta"
          >
            {cta} <Codicon name="arrow-right" />
          </span>
        ) : null}
      </span>
    </button>
  )
}
