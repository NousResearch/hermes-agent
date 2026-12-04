// The redesign draws agents as cyanotype artwork orbs tinted with Figma's eight theme color masks
// (Artwork 17032:1351 / 17032:1384), instead of the classic hashed hues. A profile's colour (its
// pick or its hash from profile-color.ts, which classic keeps using) snaps to the nearest theme
// mask by hue. Each mask carries both its luminous Figma hex (dark mode) and a high-contrast shade
// for light mode and swatches (HADESK-233), backed by CSS tokens in tokens/color.css.

export type PortalAgentMaskId = 'blue' | 'violet' | 'pink' | 'red' | 'orange' | 'yellow' | 'green' | 'cyan'

export interface PortalAgentSwatch {
  id: PortalAgentMaskId
  label: string
  /** Figma 17032:1351 theme mask hex (used on dark surfaces). */
  hue: string
  /** High-contrast shade for light surfaces and accessible swatches (HADESK-233). */
  solid: string
  /** Mode-aware CSS custom property (`--portal-orb-mask-*`) resolving dark/light automatically. */
  token: string
}

const MASKS: readonly { at: number; swatch: PortalAgentSwatch }[] = [
  {
    at: 240,
    swatch: {
      hue: '#0000f2',
      id: 'blue',
      label: 'Blue',
      solid: '#0000f2',
      token: 'var(--portal-orb-mask-blue, #0000f2)'
    }
  },
  {
    at: 263,
    swatch: {
      hue: '#6d28d9',
      id: 'violet',
      label: 'Violet',
      solid: '#6d28d9',
      token: 'var(--portal-orb-mask-violet, #6d28d9)'
    }
  },
  {
    at: 337,
    swatch: {
      hue: '#b0124f',
      id: 'pink',
      label: 'Pink',
      solid: '#b0124f',
      token: 'var(--portal-orb-mask-pink, #b0124f)'
    }
  },
  {
    at: 0,
    swatch: {
      hue: '#c40d0d',
      id: 'red',
      label: 'Red',
      solid: '#c40d0d',
      token: 'var(--portal-orb-mask-red, #c40d0d)'
    }
  },
  {
    at: 23,
    swatch: {
      hue: '#a33f00',
      id: 'orange',
      label: 'Orange',
      solid: '#a33f00',
      token: 'var(--portal-orb-mask-orange, #a33f00)'
    }
  },
  {
    at: 60,
    swatch: {
      hue: '#f2f200',
      id: 'yellow',
      label: 'Yellow',
      solid: '#9e7400',
      token: 'var(--portal-orb-mask-yellow, #9e7400)'
    }
  },
  {
    at: 150,
    swatch: {
      hue: '#00f279',
      id: 'green',
      label: 'Green',
      solid: '#007a3d',
      token: 'var(--portal-orb-mask-green, #007a3d)'
    }
  },
  {
    at: 180,
    swatch: {
      hue: '#00f2f2',
      id: 'cyan',
      label: 'Cyan',
      solid: '#00696b',
      token: 'var(--portal-orb-mask-cyan, #00696b)'
    }
  }
]

/** The default agent, and any colour without a readable hue: the brand blue mask. */
const BRAND = MASKS[0]!.swatch

/** All eight Figma theme color masks in Figma's exact order (17032:1351). */
export const PORTAL_AGENT_MASKS: readonly PortalAgentSwatch[] = MASKS.map(entry => entry.swatch)

/** The eight mask hexes in Figma's order (blue first). */
export const PORTAL_AGENT_HUES: readonly string[] = PORTAL_AGENT_MASKS.map(swatch => swatch.hue)

export function portalAgentMaskById(id: null | string | undefined): PortalAgentSwatch | null {
  if (!id) {
    return null
  }

  return PORTAL_AGENT_MASKS.find(swatch => swatch.id === id) ?? null
}

function hexHue(hex: string): null | number {
  const value = hex.length === 4 ? hex.replace(/(\w)/g, '$1$1').slice(1) : hex.slice(1)

  if (!/^[\da-f]{6}$/i.test(value)) {
    return null
  }

  const [r, g, b] = [0, 2, 4].map(i => Number.parseInt(value.slice(i, i + 2), 16) / 255) as [number, number, number]
  const max = Math.max(r, g, b)
  const delta = max - Math.min(r, g, b)

  if (!delta) {
    return null
  }

  const sector = max === r ? ((g - b) / delta + 6) % 6 : max === g ? (b - r) / delta + 2 : (r - g) / delta + 4

  return sector * 60
}

function colorHue(color: string): null | number {
  const hsl = /^hsla?\(\s*(-?[\d.]+)/i.exec(color.trim())

  if (hsl) {
    return ((Number(hsl[1]) % 360) + 360) % 360
  }

  return color.trim().startsWith('#') ? hexHue(color.trim()) : null
}

const hueDistance = (a: number, b: number) => Math.min(Math.abs(a - b), 360 - Math.abs(a - b))

/** The redesign's mask swatch for a profile colour (`resolveProfileColor`); null is the default agent. */
export function portalAgentSwatch(color: null | string | undefined): PortalAgentSwatch {
  if (!color) {
    return BRAND
  }

  const trimmed = color.trim().toLowerCase()

  const exact = PORTAL_AGENT_MASKS.find(
    swatch => swatch.id === trimmed || swatch.hue === trimmed || swatch.solid === trimmed
  )

  if (exact) {
    return exact
  }

  const hue = colorHue(trimmed)

  if (hue === null) {
    return BRAND
  }

  return MASKS.reduce((best, entry) => (hueDistance(entry.at, hue) < hueDistance(best.at, hue) ? entry : best)).swatch
}
