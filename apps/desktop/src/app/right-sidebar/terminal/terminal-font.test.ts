import { describe, expect, it, vi } from 'vitest'

import {
  applyTerminalFontFamily,
  applyTerminalFontSize,
  DEFAULT_TERMINAL_FONT_FAMILY,
  DEFAULT_TERMINAL_FONT_SIZE,
  normalizeTerminalFontSize,
  prepareTerminalFontFamily,
  resolveTerminalFontFamily,
  TERMINAL_FONT_SIZE_MAX,
  TERMINAL_FONT_SIZE_MIN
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

describe('terminal font size', () => {
  it('falls back to the built-in default for absent or non-numeric config', () => {
    expect(normalizeTerminalFontSize(undefined)).toBe(DEFAULT_TERMINAL_FONT_SIZE)
    expect(normalizeTerminalFontSize('')).toBe(DEFAULT_TERMINAL_FONT_SIZE)
    expect(normalizeTerminalFontSize(null)).toBe(DEFAULT_TERMINAL_FONT_SIZE)
    expect(normalizeTerminalFontSize('coarse')).toBe(DEFAULT_TERMINAL_FONT_SIZE)
  })

  it('accepts numbers and numeric strings, rounding to whole pixels', () => {
    expect(normalizeTerminalFontSize(13)).toBe(13)
    expect(normalizeTerminalFontSize('14')).toBe(14)
    expect(normalizeTerminalFontSize(12.6)).toBe(13)
  })

  it('clamps absurd config values into the sane band', () => {
    expect(normalizeTerminalFontSize(5)).toBe(TERMINAL_FONT_SIZE_MIN)
    expect(normalizeTerminalFontSize(999)).toBe(TERMINAL_FONT_SIZE_MAX)
    expect(normalizeTerminalFontSize(0)).toBe(DEFAULT_TERMINAL_FONT_SIZE)
    expect(normalizeTerminalFontSize(-4)).toBe(DEFAULT_TERMINAL_FONT_SIZE)
  })

  it('repaints a mounted terminal with the new size', () => {
    const term = {
      options: { fontSize: DEFAULT_TERMINAL_FONT_SIZE },
      rows: 18,
      refresh: vi.fn()
    }

    const fit = vi.fn()
    const clearTextureAtlas = vi.fn()

    const applied = applyTerminalFontSize({ clearTextureAtlas, fit, isCurrent: () => true, size: 13, term })

    expect(applied).toBe(true)
    expect(term.options.fontSize).toBe(13)
    expect(fit).toHaveBeenCalledOnce()
    expect(clearTextureAtlas).toHaveBeenCalledOnce()
    expect(term.refresh).toHaveBeenCalledWith(0, 17)
  })

  it('leaves the option untouched when the repaint is stale', () => {
    const term = { options: { fontSize: DEFAULT_TERMINAL_FONT_SIZE }, rows: 18, refresh: vi.fn() }

    const applied = applyTerminalFontSize({
      clearTextureAtlas: vi.fn(),
      fit: vi.fn(),
      isCurrent: () => false,
      size: 16,
      term
    })

    expect(applied).toBe(false)
    expect(term.options.fontSize).toBe(DEFAULT_TERMINAL_FONT_SIZE)
    expect(term.refresh).not.toHaveBeenCalled()
  })
})
