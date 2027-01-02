import type { DesktopTheme } from './types'

function length(value: number | undefined, min: number, max: number, unit = 'px') {
  return typeof value === 'number' && value >= min && value <= max ? `${value}${unit}` : undefined
}

function shadow(value: unknown) {
  if (value === 'raised') {
    return '0 4px 16px var(--portal-raw-shadow-20)'
  }
  return value === 'none' ? 'none' : undefined
}

// Keep the contract independent of internal variable names. Plugin themes can
// arrive from plain JS: ignore invalid field values and never forward arbitrary CSS.
export function paintPortalTokens(style: CSSStyleDeclaration, tokens: DesktopTheme['portal']) {
  const set = (name: string, value: string | undefined) => {
    if (value === undefined) {
      style.removeProperty(name)
    } else {
      style.setProperty(name, value)
    }
  }
  const divider = tokens?.divider
  set(
    '--portal-stroke-divider',
    typeof divider === 'string' && /^#[a-f\d]{6}([a-f\d]{2})?$/i.test(divider) ? divider : undefined
  )
  set('--portal-shadow-composer', shadow(tokens?.composerShadow))
  set('--portal-shadow-floating', shadow(tokens?.floatingShadow))
  set('--portal-radius-control', length(tokens?.controlRadius, 0, 32))
  set('--portal-radius-card', length(tokens?.cardRadius, 0, 32))
  set('--portal-radius-composer', length(tokens?.composerRadius, 0, 32))
  set('--portal-radius-floating', length(tokens?.floatingRadius, 0, 32))
  set('--portal-space-tight', length(tokens?.tightSpacing, 4, 24))
  set('--portal-space-compact', length(tokens?.compactSpacing, 4, 24))
  set('--portal-tracking-title', length(tokens?.titleTracking, -2, 2))
  set('--theme-portal-fast', length(tokens?.fastMs, 0, 500, 'ms'))
  set('--theme-portal-base', length(tokens?.baseMs, 0, 500, 'ms'))
  set('--theme-portal-slow', length(tokens?.slowMs, 0, 500, 'ms'))
}
