import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { StatusLabel, type StatusLabelTone } from './status-label'

// The shipped stylesheets' text (vitest does not load CSS modules). A status label's ink and fill are
// colour roles in color.css reading primitives in raw.css, so the test resolves those same values and
// computes WCAG AA contrast against the opaque grounds the pills sit on.
const TOKENS = join(dirname(fileURLToPath(import.meta.url)), 'tokens')
const raw = readFileSync(join(TOKENS, 'raw.css'), 'utf8')
const color = readFileSync(join(TOKENS, 'color.css'), 'utf8')

const AA = 4.5

type Rgb = [number, number, number]

const rgb = (hex: string): Rgb => {
  const full = hex.length === 4 ? `#${[...hex.slice(1)].map(c => c + c).join('')}` : hex

  return [1, 3, 5].map(i => parseInt(full.slice(i, i + 2), 16)) as Rgb
}

const luminance = (color: Rgb) => {
  const [r, g, b] = color.map(c => {
    const v = c / 255

    return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
  })

  return 0.2126 * r! + 0.7152 * g! + 0.0722 * b!
}

const contrast = (a: Rgb, b: Rgb) => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x)

  return (hi! + 0.05) / (lo! + 0.05)
}

/** A token's literal from raw.css, by the `var()` name a colour role points at. */
function primitive(name: string): string {
  const value = new RegExp(`${name}:\\s*(#[0-9a-f]{3,6})\\s*;`, 'i').exec(raw)?.[1]

  if (!value) {
    throw new Error(`raw.css has no literal for ${name}`)
  }

  return value
}

/** A colour role in color.css, resolved per mode (light falls back to base) through any role
 *  aliases down to its hex primitive in raw.css. */
function role(mode: 'dark' | 'light', name: string, seen = new Set<string>()): string {
  if (seen.has(name)) {
    throw new Error(`cyclic ${name} role`)
  }

  const blocks = mode === 'light' ? [light, base] : [base]
  let ref: string | undefined

  for (const block of blocks) {
    ref = new RegExp(`(?<![\\w-])${name}:\\s*var\\((--portal-[\\w-]+)\\)`).exec(block)?.[1]

    if (ref) {
      break
    }
  }

  if (!ref) {
    throw new Error(`no ${name} role in ${mode} mode`)
  }

  if (ref.startsWith('--portal-raw-')) {
    return primitive(ref)
  }

  return role(mode, ref, new Set([...seen, name]))
}

const base = /:root\[data-shell='portal'\] \{([^}]*)\}/.exec(color)?.[1] ?? ''
const light = /:root\[data-shell='portal'\]:not\(\.dark\) \{([^}]*)\}/.exec(color)?.[1] ?? ''

const TONES: readonly StatusLabelTone[] = ['ok', 'error', 'warn', 'neutral']
const GROUNDS = { dark: '#0e0e1e', light: '#f2f2f2' } as const

afterEach(cleanup)

describe('StatusLabel', () => {
  it.each(['dark', 'light'] as const)('keeps every tone at AA in %s mode', mode => {
    for (const tone of TONES) {
      // Each fill is an opaque hex, so the page ground never dilutes it: the pair is what AA judges.
      const fill = rgb(role(mode, `--portal-badge-${tone}-fill`))
      const ink = rgb(role(mode, `--portal-badge-${tone}-ink`))

      expect(contrast(ink, fill), `${tone} on ${GROUNDS[mode]} in ${mode}`).toBeGreaterThanOrEqual(AA)
    }
  })

  it('keeps CONNECTED white on green in dark and green on a pale tint in light', () => {
    expect(rgb(role('dark', '--portal-badge-ok-ink'))).toEqual(rgb('#ffffff'))
    expect(rgb(role('dark', '--portal-badge-ok-fill'))).toEqual(rgb('#007a3d'))
    expect(rgb(role('light', '--portal-badge-ok-ink'))).toEqual(rgb('#007a3d'))
    expect(rgb(role('light', '--portal-badge-ok-fill'))).toEqual(rgb('#e6f4ec'))
  })

  it('renders one pill per tone', () => {
    const { container } = render(
      <>
        {TONES.map(tone => (
          <StatusLabel key={tone} tone={tone}>
            {tone}
          </StatusLabel>
        ))}
      </>
    )

    expect([...container.querySelectorAll('.status-label')].map(node => node.getAttribute('data-tone'))).toEqual([
      ...TONES
    ])
  })
})
