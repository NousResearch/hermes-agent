/**
 * Runtime product branding for the desktop/Webapp renderer.
 *
 * The server injects `window.__HERMES_BRANDING__` from the Python product
 * identity config (`branding:` / HERMES_PRODUCT_*). Defaults keep upstream
 * Hermes wording unchanged. Translated and redesign copy is passed through
 * `brandText` so white-label deployments do not need a second translation
 * catalog.
 */

export interface AppBranding {
  name: string
  shortName: string
  marketName: string
  website: string
}

export const DEFAULT_BRANDING: AppBranding = {
  name: 'Hermes Agent',
  shortName: 'Hermes',
  marketName: 'Hermes Market',
  website: 'https://hermes-agent.nousresearch.com'
}

interface BrandingWindow {
  __HERMES_BRANDING__?: Partial<AppBranding>
}

const clean = (value: unknown, fallback: string): string => {
  if (typeof value !== 'string') {
    return fallback
  }
  const trimmed = value.trim()
  return trimmed || fallback
}

export function appBranding(): AppBranding {
  const raw = typeof window === 'undefined' ? undefined : (window as unknown as BrandingWindow).__HERMES_BRANDING__
  if (!raw || typeof raw !== 'object') {
    return DEFAULT_BRANDING
  }
  return {
    name: clean(raw.name, DEFAULT_BRANDING.name),
    shortName: clean(raw.shortName, clean(raw.name, DEFAULT_BRANDING.shortName)),
    marketName: clean(raw.marketName, `${clean(raw.shortName, DEFAULT_BRANDING.shortName)} Market`),
    website: clean(raw.website, DEFAULT_BRANDING.website)
  }
}

export function brandingSignature(): string {
  const b = appBranding()
  return `${b.name}\u0000${b.shortName}\u0000${b.marketName}`
}

export function brandName(): string {
  return appBranding().name
}

export function brandShortName(): string {
  return appBranding().shortName
}

export function brandMarketName(): string {
  return appBranding().marketName
}

/** Replace upstream product names in a customer-facing string. Lowercase
 *  commands/identifiers (`hermes`, `hermes_*`) are deliberately untouched. */
export function brandText(value: string): string {
  const b = appBranding()
  if (b.name === DEFAULT_BRANDING.name && b.shortName === DEFAULT_BRANDING.shortName &&
      b.marketName === DEFAULT_BRANDING.marketName) {
    return value
  }
  let out = value
  if (b.marketName !== DEFAULT_BRANDING.marketName) {
    out = out.replaceAll('Hermes Market', b.marketName)
  }
  if (b.name !== DEFAULT_BRANDING.name) {
    out = out.replaceAll('Hermes Agent', b.name)
  }
  if (b.shortName !== DEFAULT_BRANDING.shortName) {
    out = out.replaceAll('Hermes', b.shortName)
  }
  return out
}

/** Deeply brand a resolved copy tree, wrapping functions so formatted copy
 *  (counts, names, interpolations) is branded after formatting. */
export function brandTranslations<T>(node: T): T {
  const b = appBranding()
  if (b.name === DEFAULT_BRANDING.name && b.shortName === DEFAULT_BRANDING.shortName &&
      b.marketName === DEFAULT_BRANDING.marketName) {
    return node
  }
  const walk = (value: unknown): unknown => {
    if (typeof value === 'string') {
      return brandText(value)
    }
    if (typeof value === 'function') {
      return (...args: unknown[]) => brandText(String((value as (...a: unknown[]) => unknown)(...args)))
    }
    if (Array.isArray(value)) {
      return value.map(walk)
    }
    if (value && typeof value === 'object') {
      const out: Record<string, unknown> = {}
      for (const [key, child] of Object.entries(value as Record<string, unknown>)) {
        out[key] = walk(child)
      }
      return out
    }
    return value
  }
  return walk(node) as T
}
