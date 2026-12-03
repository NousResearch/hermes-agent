import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { recordIaAction } from '@/store/ia-metrics'
import type { IaAction } from '@/store/ia-metrics-contract'
import { $portalAccent, pickPortalAccent, PORTAL_ACCENT_CHOICES } from '@/store/portal-accent'
import { $portalDensity, PORTAL_DENSITIES, setPortalDensity } from '@/store/portal-density'
import { type ThemeMode, useTheme } from '@/themes/context'

import {
  $artworkChoice,
  $paintedArtwork,
  type Artwork,
  artworksFor,
  chooseArtwork,
  NO_ARTWORK,
  setArtworkShown
} from '../redesign/artwork'
import { appearanceAdvancedCopy } from '../settings/appearance-advanced-copy'

import { useFirstTimeCopy } from './first-time-copy'

// Automatic follows the OS (`prefers-color-scheme`), the default for someone who has never picked.
const MODES = ['system', 'light', 'dark'] as const

// The published IA counter is a light / dark pick; Auto is the default, not a pick, so it has none.
const MODE_PICKS: Partial<Record<ThemeMode, IaAction>> = {
  light: 'ia.theme_pick.mode_light',
  dark: 'ia.theme_pick.mode_dark'
}

const scrollDirection = (track: HTMLElement) => (track.matches(':dir(rtl)') ? -1 : 1)

/**
 * "Make it yours" (Figma 18695:18059): eight colours, automatic / light / dark, comfortable or
 * compact spacing, and the artworks (including a plain no-background option). Shared across
 * first-time onboarding, returning-user splash, and Settings › Appearance.
 */
export function MakeItYours() {
  const { locale, t } = useI18n()
  const copy = useFirstTimeCopy().splash.theme
  const [spacingTitle] = appearanceAdvancedCopy(locale).density

  const spacingLabels = {
    comfortable: t.settings.appearance.sessionDensityComfortable,
    compact: t.settings.appearance.sessionDensityCompact
  }

  const { mode, renderedMode, setMode, usesPortalArtwork } = useTheme()
  const accent = useStore($portalAccent)
  const density = useStore($portalDensity)
  const choice = useStore($artworkChoice)
  const painted = useStore($paintedArtwork)
  const group = useId()
  const noArtworkSelected = choice === NO_ARTWORK
  const trackRef = useRef<HTMLDivElement>(null)
  const [scrollEdges, setScrollEdges] = useState({ previous: false, next: false })
  const hasOverflow = scrollEdges.previous || scrollEdges.next

  const selectedArtwork = painted?.[renderedMode]

  // Keep "No background" first and preserve arrow-key order when a background is selected.
  const orderedItems = useMemo<Array<Artwork | typeof NO_ARTWORK>>(
    () => [NO_ARTWORK, ...artworksFor(renderedMode)],
    [renderedMode]
  )

  const syncScrollEdges = useCallback(() => {
    const el = trackRef.current

    if (!el) {
      return
    }

    const offset = el.scrollLeft * scrollDirection(el)
    const previous = offset > 4
    const next = offset + el.clientWidth < el.scrollWidth - 4

    setScrollEdges(prev => (prev.previous === previous && prev.next === next ? prev : { previous, next }))
  }, [])

  useEffect(() => {
    const el = trackRef.current

    if (!el) {
      return
    }

    syncScrollEdges()
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(syncScrollEdges)
    observer?.observe(el)

    // Native non-passive wheel listener forwards vertical wheel movement horizontally across the
    // artwork track while it has room, then lets vertical page scrolling resume at either edge.
    const onWheel = (event: WheelEvent) => {
      if (Math.abs(event.deltaY) <= Math.abs(event.deltaX)) {
        return
      }

      const maxScroll = el.scrollWidth - el.clientWidth

      if (maxScroll <= 1) {
        return
      }

      const direction = scrollDirection(el)
      const next = Math.min(maxScroll, Math.max(0, el.scrollLeft * direction + event.deltaY)) * direction

      if (next !== el.scrollLeft) {
        event.preventDefault()
        el.scrollLeft = next
        syncScrollEdges()
      }
    }

    el.addEventListener('wheel', onWheel, { passive: false })

    return () => {
      observer?.disconnect()
      el.removeEventListener('wheel', onWheel)
    }
  }, [orderedItems, syncScrollEdges, usesPortalArtwork])

  const scrollTrack = (direction: -1 | 1) => {
    const el = trackRef.current

    if (!el) {
      return
    }

    el.scrollBy({ behavior: 'smooth', left: direction * scrollDirection(el) * 280 })
  }

  return (
    <>
      <div className="discovery-welcome-card discovery-theme-controls">
        <div className="discovery-theme-controls-row">
          <fieldset className="discovery-theme-colors">
            <legend className="sr-only">{copy.color}</legend>
            {PORTAL_ACCENT_CHOICES.map(color => (
              <label className="discovery-theme-color" data-accent={color} key={color} title={copy.colors[color]}>
                <input
                  aria-label={copy.colors[color]}
                  checked={accent === color}
                  className="sr-only"
                  name={`${group}-color`}
                  onChange={() => {
                    triggerHaptic('crisp')
                    pickPortalAccent(color)
                  }}
                  type="radio"
                  value={color}
                />
                <span aria-hidden className="discovery-theme-swatch" />
              </label>
            ))}
          </fieldset>
          <fieldset className="discovery-theme-modes">
            <legend className="sr-only">{t.settings.appearance.colorMode}</legend>
            {MODES.map(option => (
              <label className="discovery-theme-mode" key={option}>
                <input
                  checked={mode === option}
                  className="sr-only"
                  name={`${group}-mode`}
                  onChange={() => {
                    triggerHaptic('crisp')
                    setMode(option)
                    const pick = MODE_PICKS[option]
                    if (pick) {
                      recordIaAction(pick)
                    }
                  }}
                  type="radio"
                  value={option}
                />
                <span>{t.settings.modeOptions[option].label}</span>
              </label>
            ))}
          </fieldset>
        </div>
        <div className="discovery-theme-density-row">
          <span className="discovery-theme-density-label">{spacingTitle}</span>
          <fieldset className="discovery-theme-modes">
            <legend className="sr-only">{spacingTitle}</legend>
            {PORTAL_DENSITIES.map(value => (
              <label className="discovery-theme-mode" key={value}>
                <input
                  checked={density === value}
                  className="sr-only"
                  name={`${group}-density`}
                  onChange={() => {
                    triggerHaptic('crisp')
                    setPortalDensity(value)
                  }}
                  type="radio"
                  value={value}
                />
                <span>{spacingLabels[value]}</span>
              </label>
            ))}
          </fieldset>
        </div>
      </div>
      {usesPortalArtwork && (
        <fieldset className="discovery-artworks">
          <legend className="discovery-welcome-lead-title">{copy.artwork.title}</legend>
          <div className="discovery-artworks-shell">
            <div className="discovery-artworks-track" onScroll={syncScrollEdges} ref={trackRef}>
              {orderedItems.map(entry => {
                if (entry === NO_ARTWORK) {
                  return (
                    <label className="discovery-artwork" data-artwork="none" key={NO_ARTWORK}>
                      <input
                        aria-label={copy.artwork.noBackground}
                        checked={noArtworkSelected}
                        className="sr-only"
                        name={`${group}-artwork`}
                        onChange={() => {
                          triggerHaptic('crisp')
                          setArtworkShown(false)
                        }}
                        type="radio"
                        value={NO_ARTWORK}
                      />
                      {noArtworkSelected && (
                        <span aria-hidden className="discovery-artwork-tag">
                          {copy.artwork.selected}
                        </span>
                      )}
                      <span aria-hidden className="discovery-artwork-none-label">
                        {copy.artwork.noBackground}
                      </span>
                    </label>
                  )
                }

                const selected = selectedArtwork === entry

                return (
                  <label className="discovery-artwork" data-artwork={entry} key={entry}>
                    <input
                      aria-label={copy.artwork.names[entry]}
                      checked={selected}
                      className="sr-only"
                      name={`${group}-artwork`}
                      onChange={() => {
                        triggerHaptic('crisp')
                        chooseArtwork(entry)
                      }}
                      type="radio"
                      value={entry}
                    />
                    {selected && (
                      <span aria-hidden className="discovery-artwork-tag">
                        {copy.artwork.selected}
                      </span>
                    )}
                  </label>
                )
              })}
            </div>
            {hasOverflow && (
              <button
                aria-disabled={!scrollEdges.previous}
                aria-label={copy.artwork.previous}
                className="discovery-artworks-nav"
                data-dir="prev"
                onClick={() => scrollEdges.previous && scrollTrack(-1)}
                type="button"
              >
                <Codicon aria-hidden name="chevron-left" />
              </button>
            )}
            {hasOverflow && (
              <button
                aria-disabled={!scrollEdges.next}
                aria-label={copy.artwork.next}
                className="discovery-artworks-nav"
                data-dir="next"
                onClick={() => scrollEdges.next && scrollTrack(1)}
                type="button"
              >
                <Codicon aria-hidden name="chevron-right" />
              </button>
            )}
          </div>
        </fieldset>
      )}
    </>
  )
}
