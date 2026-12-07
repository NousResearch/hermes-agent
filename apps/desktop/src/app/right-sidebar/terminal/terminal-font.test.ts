// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest'

import {
  $terminalFontFamily,
  applyTerminalFontFamily,
  BASE_TERMINAL_FONT_SIZE,
  DEFAULT_TERMINAL_FONT_FAMILY,
  prepareTerminalFontFamily,
  resolveTerminalFontFamily,
  scaledTerminalFontSize,
  startTerminalFontPrewarm,
  warmTerminalFontFamily
} from './terminal-font'

describe('terminal font resolution', () => {
  it('keeps the bundled stack when no preference is configured', () => {
    expect(resolveTerminalFontFamily('')).toBe(DEFAULT_TERMINAL_FONT_FAMILY)
    expect(resolveTerminalFontFamily(undefined)).toBe(DEFAULT_TERMINAL_FONT_FAMILY)
  })

  it('quotes a friendly family name and appends the bundled fallback stack', () => {
    expect(resolveTerminalFontFamily('  MesloLGS NF  ')).toBe(`'MesloLGS NF', ${DEFAULT_TERMINAL_FONT_FAMILY}`)
  })

  it('preserves an authored CSS stack before the bundled fallbacks', () => {
    expect(resolveTerminalFontFamily("'Hack Nerd Font', monospace")).toBe(
      `'Hack Nerd Font', monospace, ${DEFAULT_TERMINAL_FONT_FAMILY}`
    )
  })
})

describe('terminal font prewarm', () => {
  it('loads the configured family once, and again when the preference changes', async () => {
    const load = vi.fn<(font: string, text?: string) => Promise<FontFace[]>>(async () => [])
    // Without document.fonts (jsdom), the stand-in's load is the mock itself:
    // spying on it and pointing the spy at it made it call itself until the
    // stack overflowed, thousands of calls per face.
    const fonts = document.fonts ?? ({ load } as unknown as FontFaceSet)
    const spy = document.fonts ? vi.spyOn(fonts, 'load').mockImplementation(load) : null
    Object.defineProperty(document, 'fonts', { configurable: true, value: fonts })
    $terminalFontFamily.set('')

    try {
      startTerminalFontPrewarm()
      await fonts.ready
      await Promise.resolve()
      await Promise.resolve()
      const warmed = load.mock.calls.length
      // One boot warm: the bundled face in 400, 700 and italic 400.
      expect(warmed).toBe(3)
      expect(String(load.mock.calls[0]?.[0])).toContain('JetBrains Mono')
      expect(load.mock.calls.some(call => String(call[0]).includes('Cascadia Code'))).toBe(false)

      startTerminalFontPrewarm()
      await Promise.resolve()
      expect(load.mock.calls.length).toBe(warmed)

      $terminalFontFamily.set('MesloLGS NF')
      await Promise.resolve()
      expect(load.mock.calls.length).toBeGreaterThan(warmed)
      expect(load.mock.calls.some(call => String(call[0]).includes('MesloLGS NF'))).toBe(true)
      expect(load.mock.calls.some(call => String(call[0]).includes('Cascadia Code'))).toBe(false)
    } finally {
      $terminalFontFamily.set('')
      spy?.mockRestore()
    }
  })
})

describe('terminal font warming', () => {
  const loadedFaces = async (stack: string, check: (spec: string) => boolean = () => false) => {
    const load = vi.fn<(font: string) => Promise<FontFace[]>>(async () => [])
    await warmTerminalFontFamily(stack, { check, load } as unknown as FontFaceSet)

    return [...new Set(load.mock.calls.map(([spec]) => spec.replace(/^(italic )?\d+ 11px /, '')))]
  }

  it('keeps a quoted family that holds a comma whole', async () => {
    await expect(loadedFaces("'Mono, Custom', monospace")).resolves.toEqual(["'Mono, Custom'", "'JetBrains Mono'"])
  })

  it('quotes an unquoted family with an apostrophe so the font shorthand parses', async () => {
    await expect(loadedFaces("Foo's Mono, monospace")).resolves.toEqual(["'Foo\\'s Mono'", "'JetBrains Mono'"])
  })

  it('still warms, and resolves, when check() cannot parse a spec', async () => {
    const check = () => {
      throw new SyntaxError('Could not resolve')
    }

    await expect(loadedFaces("'Mono, Custom', monospace", check)).resolves.toEqual([
      "'Mono, Custom'",
      "'JetBrains Mono'"
    ])
  })
})

describe('terminal font lifecycle', () => {
  it('restarts initial warming when config arrives late', async () => {
    let latest = 'fallback'

    const warm = vi.fn(async (fontFamily: string) => {
      if (fontFamily === 'fallback') {
        latest = 'MesloLGS NF'
      }
    })

    await expect(
      prepareTerminalFontFamily(
        () => latest,
        () => true,
        warm
      )
    ).resolves.toBe('MesloLGS NF')
    expect(warm.mock.calls.map(([font]) => font)).toEqual(['fallback', 'MesloLGS NF'])
  })

  it('cancels a stale initial font request before xterm mounts', async () => {
    let current = true

    const warm = vi.fn(async () => {
      current = false
    })

    await expect(
      prepareTerminalFontFamily(
        () => 'MesloLGS NF',
        () => current,
        warm
      )
    ).resolves.toBeNull()
  })

  it('does not paint a stale live font request', async () => {
    const term = {
      options: { fontFamily: 'newer' },
      rows: 24,
      refresh: vi.fn()
    }

    await expect(
      applyTerminalFontFamily({
        clearTextureAtlas: vi.fn(),
        fit: vi.fn(),
        fontFamily: 'stale',
        isCurrent: () => false,
        term,
        warm: vi.fn().mockResolvedValue(undefined)
      })
    ).resolves.toBe(false)

    expect(term.options.fontFamily).toBe('newer')
    expect(term.refresh).not.toHaveBeenCalled()
  })
})

describe('scaledTerminalFontSize', () => {
  it('scales the base font size across Webapp UI scales and falls back cleanly on invalid inputs', () => {
    expect(scaledTerminalFontSize(1)).toBe(BASE_TERMINAL_FONT_SIZE)
    expect(scaledTerminalFontSize(1.25)).toBe(13.75)
    expect(scaledTerminalFontSize(1.5)).toBe(16.5)
    expect(scaledTerminalFontSize(0.8)).toBe(8.8)
    expect(scaledTerminalFontSize(0)).toBe(BASE_TERMINAL_FONT_SIZE)
    expect(scaledTerminalFontSize(-1)).toBe(BASE_TERMINAL_FONT_SIZE)
    expect(scaledTerminalFontSize(Number.NaN)).toBe(BASE_TERMINAL_FONT_SIZE)
  })
})
