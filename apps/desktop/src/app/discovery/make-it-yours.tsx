import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { recordIaAction } from '@/store/ia-metrics'
import { $portalAccent, pickPortalAccent, PORTAL_ACCENTS } from '@/store/portal-accent'
import { $portalDensity, PORTAL_DENSITIES, setPortalDensity } from '@/store/portal-density'
import { setBaseColorOverride } from '@/themes/base-color'
import { useTheme } from '@/themes/context'
import {
  BASE_COLOR_SWATCHES,
  CUSTOM_BASE_COLOR_PREFIX,
  DARK_VARIANTS,
  DEFAULT_BASE_COLOR_ID,
  PRECISION_STUDIO_THEME_NAME
} from '@/themes/precision-studio'
import { PORTAL_SKIN_NAME } from '@/themes/presets'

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
import { precisionStudioCopy } from '../settings/precision-studio-copy'

import { useFirstTimeCopy } from './first-time-copy'
const MODES = ['light', 'dark'] as const

export interface MakeItYoursProps {
  /** Show Precision Studio opt-in, dark contrast variants, and base colour controls (Settings › Appearance). */
  showStudioControls?: boolean
}

/**
 * "Make it yours" (Figma 18695:18059): eight colours, light or dark, comfortable or compact
 * spacing, and the artworks (including a plain no-background option). Shared across first-time
 * onboarding, returning-user splash, and Settings › Appearance.
 */
export function MakeItYours({ showStudioControls = false }: MakeItYoursProps = {}) {
  const { locale, t } = useI18n()
  const copy = useFirstTimeCopy().splash.theme
  const studioCopy = precisionStudioCopy(locale)
  const [spacingTitle] = appearanceAdvancedCopy(locale).density

  const spacingLabels = {
    comfortable: t.settings.appearance.sessionDensityComfortable,
    compact: t.settings.appearance.sessionDensityCompact
  }

  const {
    baseColor,
    darkVariant,
    defaultThemeName,
    renderedMode,
    setBaseColor,
    setDarkVariant,
    setMode,
    setTheme,
    themeName
  } = useTheme()

  const ownsArtwork = themeName === defaultThemeName

  const isPrecisionStudio =
    themeName === PRECISION_STUDIO_THEME_NAME || themeName.startsWith(`${PRECISION_STUDIO_THEME_NAME}-accent-`)

  const accent = useStore($portalAccent)
  const density = useStore($portalDensity)
  const choice = useStore($artworkChoice)
  const painted = useStore($paintedArtwork)
  const group = useId()
  const noArtworkSelected = choice === NO_ARTWORK
  const trackRef = useRef<HTMLDivElement>(null)
  const [scrollEdges, setScrollEdges] = useState({ left: false, right: false })

  useEffect(() => () => setBaseColorOverride(null), [])

  const activeBaseId = baseColor.id ?? DEFAULT_BASE_COLOR_ID
  const isCustomBase = Boolean(baseColor.id?.startsWith(CUSTOM_BASE_COLOR_PREFIX))

  const modeArtworks = useMemo(() => artworksFor(renderedMode), [renderedMode])
  const activeArtwork = !noArtworkSelected && painted ? painted[renderedMode] : null

  const selectedArtwork: Artwork | null =
    activeArtwork && activeArtwork !== NO_ARTWORK && modeArtworks.includes(activeArtwork) ? activeArtwork : null

  // Stable order: "No background" always leads, followed by the mode's artworks without jumping on selection.
  const orderedItems = useMemo<Array<Artwork | typeof NO_ARTWORK>>(
    () => [NO_ARTWORK, ...modeArtworks],
    [modeArtworks]
  )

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

      const next = Math.min(maxScroll, Math.max(0, el.scrollLeft + event.deltaY))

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
  }, [orderedItems, ownsArtwork, syncScrollEdges])

  const scrollTrack = (direction: -1 | 1) => {
    const el = trackRef.current

    if (!el) {
      return
    }

    el.scrollBy({ behavior: 'smooth', left: direction * 280 })
  }

  return (
    <>
      <div className="discovery-welcome-card discovery-theme-controls">
        <div className="discovery-theme-controls-row">
          <fieldset className="discovery-theme-colors">
            <legend className="sr-only">{copy.color}</legend>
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
          </fieldset>
          <fieldset className="discovery-theme-modes">
            <legend className="sr-only">{copy.mode}</legend>
            {MODES.map(mode => (
              <label className="discovery-theme-mode" key={mode}>
                <input
                  checked={renderedMode === mode}
                  className="sr-only"
                  name={`${group}-mode`}
                  onChange={() => {
                    triggerHaptic('crisp')
                    setMode(mode)
                    recordIaAction(`ia.theme_pick.mode_${mode}`)
                  }}
                  type="radio"
                  value={mode}
                />
                <span>{copy[mode]}</span>
              </label>
            ))}
          </fieldset>
        </div>
        {showStudioControls && (
          <div className="discovery-theme-density-row">
            <span className="discovery-theme-density-label">{studioCopy.styleLabel}</span>
            <fieldset className="discovery-theme-modes">
              <legend className="sr-only">{studioCopy.styleLabel}</legend>
              <label className="discovery-theme-mode">
                <input
                  checked={themeName === PORTAL_SKIN_NAME}
                  className="sr-only"
                  name={`${group}-style`}
                  onChange={() => {
                    triggerHaptic('crisp')
                    setTheme(PORTAL_SKIN_NAME)
                  }}
                  type="radio"
                  value={PORTAL_SKIN_NAME}
                />
                <span>{studioCopy.portalLabel}</span>
              </label>
              <label className="discovery-theme-mode">
                <input
                  checked={isPrecisionStudio}
                  className="sr-only"
                  name={`${group}-style`}
                  onChange={() => {
                    triggerHaptic('crisp')
                    setTheme(PRECISION_STUDIO_THEME_NAME)
                  }}
                  type="radio"
                  value={PRECISION_STUDIO_THEME_NAME}
                />
                <span>{studioCopy.precisionStudioLabel}</span>
              </label>
            </fieldset>
          </div>
        )}
        {showStudioControls && isPrecisionStudio && renderedMode === 'dark' && (
          <div className="discovery-theme-density-row" data-slot="precision-dark-variant">
            <span className="discovery-theme-density-label">{studioCopy.darkContrastLabel}</span>
            <fieldset className="discovery-theme-modes">
              <legend className="sr-only">{studioCopy.darkContrastLabel}</legend>
              {DARK_VARIANTS.map(variant => (
                <label className="discovery-theme-mode" key={variant}>
                  <input
                    checked={darkVariant === variant}
                    className="sr-only"
                    name={`${group}-dark-variant`}
                    onChange={() => {
                      triggerHaptic('crisp')
                      setDarkVariant(variant)
                    }}
                    type="radio"
                    value={variant}
                  />
                  <span>{studioCopy.variants[variant]}</span>
                </label>
              ))}
            </fieldset>
          </div>
        )}
        {showStudioControls && isPrecisionStudio && (
          <div className="discovery-theme-density-row" data-slot="precision-base-color">
            <span className="discovery-theme-density-label">{studioCopy.baseColorLabel}</span>
            <div className="discovery-base-color-controls">
              <fieldset
                className="discovery-theme-colors"
                onMouseLeave={() => setBaseColorOverride(null)}
              >
                <legend className="sr-only">{studioCopy.baseColorLabel}</legend>
                {BASE_COLOR_SWATCHES.map(swatch => {
                  const swatchLabel = studioCopy.swatches[swatch.id] ?? swatch.id
                  const previewFill = renderedMode === 'dark' ? swatch.previewDark : swatch.previewLight

                  return (
                    <label
                      className="discovery-theme-color"
                      data-base-color={swatch.id}
                      key={swatch.id}
                      onMouseEnter={() => setBaseColorOverride(swatch.hex)}
                      title={swatchLabel}
                    >
                      <input
                        aria-label={swatchLabel}
                        checked={activeBaseId === swatch.id}
                        className="sr-only"
                        name={`${group}-base-color`}
                        onChange={() => {
                          triggerHaptic('crisp')
                          setBaseColor(swatch.id)
                        }}
                        type="radio"
                        value={swatch.id}
                      />
                      <span
                        aria-hidden
                        className="discovery-theme-swatch"
                        style={{ backgroundColor: previewFill }}
                      />
                    </label>
                  )
                })}
                <label
                  className="discovery-theme-color discovery-base-swatch-custom"
                  data-custom-active={isCustomBase ? '' : undefined}
                  title={studioCopy.customBaseColor}
                >
                  <input
                    aria-label={studioCopy.customBaseColor}
                    className="discovery-base-color-input"
                    onChange={event => {
                      setBaseColorOverride(event.target.value)
                      setBaseColor(event.target.value)
                    }}
                    type="color"
                    value={baseColor.hex}
                  />
                  <span
                    aria-hidden
                    className="discovery-theme-swatch discovery-base-swatch-custom-well"
                    style={{ backgroundColor: baseColor.hex }}
                  >
                    <Codicon name="add" size="0.875rem" />
                  </span>
                </label>
              </fieldset>
              {baseColor.id !== null && (
                <button
                  className="discovery-base-reset"
                  onClick={() => {
                    triggerHaptic('selection')
                    setBaseColor(null)
                  }}
                  type="button"
                >
                  {studioCopy.resetBaseColor}
                </button>
              )}
            </div>
          </div>
        )}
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
      {ownsArtwork && (
        <fieldset className="discovery-artworks">
          <legend className="discovery-welcome-lead-title">{copy.artwork.title}</legend>
          <div className="discovery-artworks-shell">
            <div className="discovery-artworks-track" onScroll={syncScrollEdges} ref={trackRef}>
              {orderedItems.map(entry => {
                if (entry === NO_ARTWORK) {
                  return (
                    <label className="discovery-artwork" data-artwork="none" key={NO_ARTWORK}>
                      <input
                        aria-label="No background"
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
                        No background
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
            {scrollEdges.left && (
              <button
                aria-label="Scroll backgrounds left"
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
                aria-label="Scroll backgrounds right"
                className="discovery-artworks-nav"
                data-dir="next"
                onClick={() => scrollTrack(1)}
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
