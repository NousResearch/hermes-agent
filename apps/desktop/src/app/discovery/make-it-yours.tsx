import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { recordIaAction } from '@/store/ia-metrics'
import { themeModePick } from '@/store/ia-metrics-contract'
import { $visibleAccent, pickPortalAccent, PORTAL_ACCENTS } from '@/store/portal-accent'
import { $portalDensity, PORTAL_DENSITIES, setPortalDensity } from '@/store/portal-density'
import { useTheme } from '@/themes/context'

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
import { appearanceOverviewCopy } from '../settings/appearance-overview-copy'

import { CustomAccentSwatch } from './custom-accent-swatch'
import { useFirstTimeCopy } from './first-time-copy'
// Automatic follows the OS (`prefers-color-scheme`), the default for someone who has never picked.
const MODES = ['system', 'light', 'dark'] as const

/**
 * "Make it yours" (Figma 18695:18059): eight colours, automatic / light / dark, comfortable or
 * compact spacing, and the artworks (including a plain no-background option). Shared across
 * first-time onboarding, returning-user splash, and Settings › Appearance.
 */
export function MakeItYours() {
  const { locale, t } = useI18n()
  const copy = useFirstTimeCopy().splash.theme
  const artworkCopy = appearanceOverviewCopy(locale)
  const [spacingTitle] = appearanceAdvancedCopy(locale).density
  const spacingLabels = {
    comfortable: t.settings.appearance.sessionDensityComfortable,
    compact: t.settings.appearance.sessionDensityCompact
  }
  const { defaultThemeName, mode, setMode, setTheme, themeName } = useTheme()
  const ownsArtwork = themeName === defaultThemeName
  const density = useStore($portalDensity)
  const group = useId()

  return (
    <>
      <div className="discovery-welcome-card discovery-theme-controls">
        <div className="discovery-theme-controls-row">
          <AccentSwatches legend={copy.color} />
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
                    const pick = themeModePick(option)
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
      <ArtworkPicker
        disabled={!ownsArtwork}
        disabledNote={artworkCopy.artworkDisabledNote}
        onResetTheme={() => setTheme(defaultThemeName)}
        resetThemeLabel={artworkCopy.switchToPortal}
      />
    </>
  )
}

/** The accent swatches, shared by Make it yours and Settings › Appearance › Accent. */
export function AccentSwatches({ legend }: { legend: string }) {
  const copy = useFirstTimeCopy().splash.theme
  const accent = useStore($visibleAccent)
  const group = useId()

  return (
    <fieldset className="discovery-theme-colors">
      <legend className="sr-only">{legend}</legend>
      {PORTAL_ACCENTS.map(color => (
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
      <CustomAccentSwatch />
    </fieldset>
  )
}

/** The artwork strip (the default theme's backgrounds, plus none), shared by Make it yours and Appearance. */
export function ArtworkPicker({
  disabled = false,
  disabledNote,
  onResetTheme,
  resetThemeLabel
}: {
  /** A custom skin owns its own background, so the cards stay visible but cannot be picked. */
  disabled?: boolean
  disabledNote?: string
  resetThemeLabel?: string
  onResetTheme?: () => void
}) {
  const { t } = useI18n()
  const copy = useFirstTimeCopy().splash.theme
  const { renderedMode } = useTheme()
  const choice = useStore($artworkChoice)
  const painted = useStore($paintedArtwork)
  const group = useId()
  const titleId = useId()
  const noArtworkSelected = choice === NO_ARTWORK
  const trackRef = useRef<HTMLDivElement>(null)
  const [scrollEdges, setScrollEdges] = useState({ left: false, right: false })

  const modeArtworks = useMemo(() => artworksFor(renderedMode), [renderedMode])
  const activeArtwork = !noArtworkSelected && painted ? painted[renderedMode] : null
  const selectedArtwork: Artwork | null =
    activeArtwork && activeArtwork !== NO_ARTWORK && modeArtworks.includes(activeArtwork) ? activeArtwork : null

  // Stable order: "No background" always leads, followed by the mode's artworks without jumping on selection.
  const orderedItems = useMemo<Array<Artwork | typeof NO_ARTWORK>>(() => [NO_ARTWORK, ...modeArtworks], [modeArtworks])

  const syncScrollEdges = useCallback(() => {
    const el = trackRef.current

    if (!el) {
      return
    }

    const left = el.scrollLeft > 4
    const right = el.scrollLeft + el.clientWidth < el.scrollWidth - 4

    setScrollEdges(prev => (prev.left === left && prev.right === right ? prev : { left, right }))
  }, [])

  useEffect(() => {
    const el = trackRef.current

    if (!el) {
      return
    }

    syncScrollEdges()
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(syncScrollEdges)
    observer?.observe(el)

    // No wheel handler: vertical wheel input belongs to the page. The strip
    // scrolls natively on horizontal gestures (trackpad swipe, shift+wheel) and
    // from the previous/next buttons; onScroll keeps those buttons current.
    return () => observer?.disconnect()
  }, [orderedItems, syncScrollEdges])

  const scrollTrack = (direction: -1 | 1) => {
    const el = trackRef.current

    if (!el) {
      return
    }

    el.scrollBy({ behavior: 'smooth', left: direction * 280 })
  }
  return (
    <div className="discovery-artworks-block">
      <div className="discovery-artworks-heading">
        <p className="discovery-welcome-lead-title" id={titleId}>
          {copy.artwork.title}
        </p>
        {disabled && disabledNote && (
          <p className="discovery-artworks-note">
            <span>{disabledNote}</span>
            {onResetTheme && resetThemeLabel && (
              <button className="discovery-artworks-reset" onClick={onResetTheme} type="button">
                {resetThemeLabel}
              </button>
            )}
          </p>
        )}
      </div>
      <div className="discovery-artworks-shell">
        <fieldset
          aria-labelledby={titleId}
          className="discovery-artworks"
          data-disabled={disabled ? 'true' : undefined}
          disabled={disabled}
        >
          <div className="discovery-artworks-track" onScroll={syncScrollEdges} ref={trackRef}>
            {orderedItems.map(entry => {
              if (entry === NO_ARTWORK) {
                return (
                  <label className="discovery-artwork" data-artwork="none" key={NO_ARTWORK}>
                    <input
                      aria-label={t.settings.appearance.noBackground}
                      checked={noArtworkSelected}
                      className="sr-only"
                      disabled={disabled}
                      name={`${group}-artwork`}
                      onChange={() => {
                        if (disabled) {
                          return
                        }

                        triggerHaptic('crisp')
                        setArtworkShown(false)
                        recordIaAction('ia.theme_pick.art_none')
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
                      {t.settings.appearance.noBackground}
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
                    disabled={disabled}
                    name={`${group}-artwork`}
                    onChange={() => {
                      if (disabled) {
                        return
                      }

                      triggerHaptic('crisp')
                      chooseArtwork(entry)
                      recordIaAction('ia.theme_pick.art_custom')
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
        </fieldset>
        {scrollEdges.left && (
          <button
            aria-label={t.settings.appearance.scrollBackgroundsLeft}
            className="discovery-artworks-nav"
            data-dir="prev"
            onClick={() => scrollTrack(-1)}
            type="button"
          >
            <Codicon aria-hidden name="chevron-left" />
          </button>
        )}
        {scrollEdges.right && (
          <button
            aria-label={t.settings.appearance.scrollBackgroundsRight}
            className="discovery-artworks-nav"
            data-dir="next"
            onClick={() => scrollTrack(1)}
            type="button"
          >
            <Codicon aria-hidden name="chevron-right" />
          </button>
        )}
      </div>
    </div>
  )
}
