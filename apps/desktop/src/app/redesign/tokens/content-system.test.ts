import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

// The shipped token and content-system stylesheet text (vitest does not load CSS modules).
const here = dirname(fileURLToPath(import.meta.url))
const read = (file: string) => readFileSync(join(here, file), 'utf8')

const type = read('type.css')
const color = read('color.css')
const raw = read('raw.css')
const designSystem = readFileSync(join(here, '../design-system/design-system.css'), 'utf8')

const declarations = (css: string, name: string) =>
  [...css.matchAll(new RegExp(`${name}:\\s*([^;]+);`, 'g'))].map(match => match[1]!.trim())

/** Every `--portal-type-*-size` token's value in CSS pixels. */
function typeSizes() {
  return [...type.matchAll(/(--portal-type-[\w-]+-size):\s*([^;]+);/g)].map(([, name, value]) => {
    const rem = /^([\d.]+)rem$/.exec(value!.trim())
    const px = /^([\d.]+)px$/.exec(value!.trim())

    if (!rem && !px) {
      throw new Error(`${name} is not a rem or px length: ${value}`)
    }

    return { name: name!, px: rem ? Number(rem[1]) * 16 : Number(px![1]) }
  })
}

/** The ink alpha a text role draws at, per mode block. */
function inkAlphas(name: string) {
  return [...color.matchAll(new RegExp(`${name}:\\s*color-mix\\(\\s*in srgb,\\s*var\\(--ui-base\\)\\s*(\\d+)%`, 'g'))].map(
    match => Number(match[1])
  )
}

describe('the content system (LB-08)', () => {
  it('never draws type under 12px', () => {
    const sizes = typeSizes()

    expect(sizes.length).toBeGreaterThan(6)

    for (const { name, px } of sizes) {
      expect(px, name).toBeGreaterThanOrEqual(12)
    }

    for (const name of ['--portal-type-micro-size', '--portal-type-caption-size', '--portal-type-chip-size']) {
      expect(declarations(type, name), name).toEqual(['0.75rem'])
    }
  })

  it('lets a chosen font lead every face but raw data, and keeps the mono look without one (HADESK-254)', () => {
    const faces = [...type.matchAll(/(--portal-font-[\w-]+):\s*([^;]+);/g)].map(([, name, value]) => ({
      name: name!,
      value: value!.trim()
    }))

    expect(faces.map(face => face.name)).toEqual(expect.arrayContaining(['--portal-font-mono', '--portal-font-signal']))

    for (const { name, value } of faces.filter(face => face.name !== '--portal-font-mono')) {
      expect(value, name).toMatch(/^var\(--dt-font-chosen,/)
    }

    // Without a chosen font, signal text keeps the mono face Figma draws.
    expect(declarations(type, '--portal-font-signal')[0]).toContain('var(--dt-font-mono)')

    // Sidebar tags, ages, statuses, captions and keycaps are signal text, not raw data.
    for (const name of ['--portal-sidebar-meta-font', '--portal-sidebar-label-font', '--portal-sidebar-key-font']) {
      expect(declarations(read('sidebar.css'), name), name).toEqual(['var(--portal-font-signal)'])
    }
  })

  it('sets descriptions and metadata in Mona Sans, never the mono face', () => {
    expect(declarations(type, '--portal-settings-meta-font')).toEqual(['var(--portal-font-body)'])
  })

  it('draws page titles at Oswald Regular (400) with -1px tracking and bumps Mona Sans baseline to 500/600 (HADESK-332)', () => {
    expect(declarations(type, '--portal-weight-display')).toEqual(['400'])
    expect(declarations(type, '--portal-weight-regular')).toEqual(['500'])
    expect(declarations(type, '--portal-weight-medium')).toEqual(['600'])
    expect(declarations(type, '--portal-weight-semibold')).toEqual(['600'])
    expect(declarations(type, '--portal-tracking-title')).toEqual(['-1px'])
    expect(declarations(type, '--portal-settings-h1-tracking')).toEqual(['var(--portal-tracking-title)'])
  })

  it('keeps every readable ink at 60% or darker, with the quiet floor at 60%', () => {
    for (const name of ['--portal-text-tertiary', '--portal-text-quaternary']) {
      const alphas = inkAlphas(name)

      expect(alphas.length, name).toBeGreaterThanOrEqual(2)

      for (const alpha of alphas) {
        expect(alpha, name).toBeGreaterThanOrEqual(60)
      }
    }

    for (const opacity of declarations(color, '--portal-text-quiet-opacity')) {
      expect(Number(opacity)).toBeGreaterThanOrEqual(0.6)
    }
  })

  it('uses one level per state: hover 7%, selected 10%, dividers 10%', () => {
    for (const name of ['--portal-surface-row-hover', '--portal-surface-floating-hover']) {
      for (const value of declarations(color, name)) {
        expect(value, name).toBe('var(--portal-raw-ink-7)')
      }
    }

    for (const name of ['--portal-stroke-divider', '--portal-stroke-hairline', '--portal-settings-divider']) {
      for (const value of declarations(color, name)) {
        expect(value, name).toBe('var(--portal-raw-ink-10)')
      }
    }

    for (const value of declarations(color, '--portal-surface-selected')) {
      expect(value).toBe('var(--portal-raw-ink-10)')
    }
  })

  it('keeps popovers, menus and drawers on a solid floating fill', () => {
    const elevated = [...declarations(color, '--portal-surface-elevated')]

    // Base (Portal dark), Portal light, then a custom skin's own elevated seed.
    expect(elevated).toEqual([
      'var(--portal-raw-elevated-dark)',
      'var(--portal-raw-elevated-light)',
      'var(--ui-bg-elevated)'
    ])

    for (const name of ['--portal-raw-elevated-dark', '--portal-raw-elevated-light']) {
      for (const value of declarations(raw, name)) {
        expect(value).toMatch(/^#[0-9a-f]{6}$/i)
      }
    }
  })

  it('aligns the content-system specimen on one text edge', () => {
    // The card and banner fills bleed by the card pad; their rows pad back in by the same value,
    // so every label, description and value shares one left and one right edge.
    expect(designSystem).toMatch(
      /\.ds-content-card,\s*\.ds-content-banner\s*\{[^}]*margin-inline:\s*calc\(-1\s*\*\s*var\(--portal-settings-card-pad\)\)/
    )
    expect(designSystem).toMatch(
      /\.ds-content-row\s*\{[^}]*padding:\s*var\(--portal-settings-row-pad\)\s*var\(--portal-settings-card-pad\)/
    )
    expect(designSystem).toMatch(
      /\.ds-content-banner\s*\{[^}]*padding:\s*var\(--portal-settings-row-pad\)\s*var\(--portal-settings-card-pad\)/
    )
    expect(designSystem).toMatch(/\.ds-content-value\s*\{[^}]*font-variant-numeric:\s*tabular-nums/)
    expect(designSystem).toMatch(/\.ds-content-description\s*\{[^}]*font-size:\s*var\(--portal-type-meta-size\)/)
  })
})
