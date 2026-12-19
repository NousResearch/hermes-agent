import { describe, expect, it } from 'vitest'

import { luminance, normalizeHex } from './color'
import { skinToDesktopTheme } from './skin'

const withColors = (name: string, colors: Record<string, string>) => skinToDesktopTheme({ name, colors })

describe('skinToDesktopTheme', () => {
  it('returns null without a name or colors', () => {
    expect(skinToDesktopTheme({ name: 'x' })).toBeNull()
    expect(skinToDesktopTheme({ name: '', colors: { background: '#101010' } })).toBeNull()
  })

  it('maps the accent onto every brand token and keeps a single palette', () => {
    const theme = withColors('neon', { background: '#101020', ui_accent: '#ff33aa', banner_text: '#eeeeee' })!

    expect(theme.name).toBe('neon')
    expect(theme.colors.ring).toBe(theme.colors.primary)
    expect(theme.colors.midground).toBe(theme.colors.primary)
    // A skin is single-mode: the light/dark toggle must not invert it.
    expect(theme.colors).toBe(theme.darkColors)
  })

  it('seeds the background from status_bar_bg when none is explicit', () => {
    const theme = withColors('s', { status_bar_bg: '#0b0b0b', banner_text: '#ffffff' })!

    expect(theme.colors.background).toBe('#0b0b0b')
    expect(theme.colors.foreground).toBe('#ffffff')
  })

  it('buckets dark vs light from background luminance', () => {
    const dark = withColors('d', { background: '#111111', banner_text: '#eeeeee' })!
    const light = withColors('l', { background: '#fafafa', banner_text: '#111111' })!

    expect(luminance(dark.colors.background)).toBeLessThan(0.4)
    expect(luminance(light.colors.background)).toBeGreaterThan(0.4)
  })

  it('derives a dark base from light text when no background is given', () => {
    const theme = withColors('x', { banner_text: '#eeeeee', ui_accent: '#33ccff' })!

    expect(luminance(theme.colors.background)).toBeLessThan(0.4)
  })

  it('maps ui_error to destructive', () => {
    const theme = withColors('e', { background: '#101010', ui_error: '#ff5566' })!

    expect(theme.colors.destructive).toBe(normalizeHex('#ff5566'))
  })

  it('keeps a single-mode skin identical in both slots', () => {
    const theme = withColors('solo', { background: '#1c1c1e', ui_accent: '#0a84ff' })!

    expect(theme.darkColors).toEqual(theme.colors)
  })

  it('splits a dark skin with a light_colors overlay into two modes', () => {
    const theme = skinToDesktopTheme({
      name: 'paired',
      colors: { background: '#1c1c1e', banner_text: '#ebebf5', ui_error: '#ff453a' },
      light_colors: { background: '#ffffff', banner_text: '#1d1d1f' }
    })!

    expect(luminance(theme.darkColors!.background)).toBeLessThan(0.4)
    expect(luminance(theme.colors.background)).toBeGreaterThan(0.4)
    // Keys the overlay omits fall back to the base map.
    expect(theme.colors.destructive).toBe(normalizeHex('#ff453a'))
  })

  it('splits a light skin with a dark_colors overlay into two modes', () => {
    const theme = skinToDesktopTheme({
      name: 'paired-light',
      colors: { background: '#ffffff', banner_text: '#1d1d1f' },
      dark_colors: { background: '#1c1c1e', banner_text: '#ebebf5' }
    })!

    expect(luminance(theme.colors.background)).toBeGreaterThan(0.4)
    expect(luminance(theme.darkColors!.background)).toBeLessThan(0.4)
  })
})
