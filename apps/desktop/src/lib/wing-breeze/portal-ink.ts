/**
 * portal-ink.ts — the brand ink the wing is drawn in.
 *
 * The wing's picture is pure alpha: its colour is the Portal's brand ink, read from the live custom
 * properties (`--portal-text-brand`, then the theme's `--theme-primary`) instead of a literal, so it
 * follows the mode, the accent picked in "Make it yours", and a custom skin.
 */
import { useEffect, useState } from 'react'

const FALLBACK_DARK = '#8585ff'
const FALLBACK_LIGHT = '#0000f2'

/** The root attributes a colour change arrives on: mode, shell, accent pick, custom skin. */
const INK_ATTRIBUTES = ['class', 'style', 'data-shell', 'data-portal-accent', 'data-custom-skin']

/** Resolve the brand ink through an actual element's `color` property when mounted so `color-mix()`,
 *  `hsl()`, or `oklch()` skins resolve to an `rgb(...)` / `color(srgb ...)` value the engine parses;
 *  fall back to root custom properties (jsdom / pre-mount) and then the mode's default brand blue. */
function resolveWingInk(element?: HTMLElement | null): string {
  if (typeof document === 'undefined') {
    return FALLBACK_LIGHT
  }

  if (element) {
    const computed = getComputedStyle(element).color.trim()
    if (computed && computed !== 'rgba(0, 0, 0, 0)' && computed !== 'transparent') {
      return computed
    }
  }

  const root = document.documentElement
  const style = getComputedStyle(root)
  const brand = style.getPropertyValue('--portal-text-brand').trim()
  if (brand) {
    return brand
  }
  const primary = style.getPropertyValue('--theme-primary').trim()
  if (primary) {
    return primary
  }
  return root.classList.contains('dark') ? FALLBACK_DARK : FALLBACK_LIGHT
}

/** `resolveWingInk`, re-read whenever the root's mode, shell, accent or skin changes. */
export function useWingInk(elementRef?: { current: HTMLElement | null }): string {
  const [ink, setInk] = useState(() => resolveWingInk(elementRef?.current))

  useEffect(() => {
    const read = () => setInk(resolveWingInk(elementRef?.current))
    // Read once on mount: the marker and styled headline exist after commit.
    read()
    if (typeof MutationObserver === 'undefined') {
      return
    }
    const observer = new MutationObserver(read)
    observer.observe(document.documentElement, { attributeFilter: INK_ATTRIBUTES, attributes: true })
    return () => observer.disconnect()
  }, [elementRef])

  return ink
}
