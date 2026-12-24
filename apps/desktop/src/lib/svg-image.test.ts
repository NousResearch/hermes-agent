// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'

import { svgImageSrc, svgSize } from './svg-image'

describe('svgSize', () => {
  it('reads explicit pixel width/height', () => {
    expect(svgSize('<svg width="312" height="90"><rect/></svg>')).toEqual({ width: 312, height: 90 })
  })

  it('falls back to the viewBox when width is a percentage', () => {
    expect(svgSize('<svg width="100%" viewBox="0 0 260.34375 70"><rect/></svg>')).toEqual({
      width: 260.34375,
      height: 70
    })
  })

  it('falls back to the viewBox when width/height are absent', () => {
    expect(svgSize('<svg viewBox="0 0 400 100"><rect/></svg>')).toEqual({ width: 400, height: 100 })
  })

  it('falls back to a default size when nothing usable exists', () => {
    expect(svgSize('<svg><rect/></svg>')).toEqual({ width: 800, height: 600 })
  })

  it('treats mixed-unit widths as absent (not parseFloat(100) == 100)', () => {
    expect(svgSize('<svg width="100%" height="70" viewBox="0 0 500 200"><rect/></svg>')).toEqual({
      width: 500,
      height: 200
    })
  })
})

describe('svgImageSrc', () => {
  const decode = (src: null | string) =>
    decodeURIComponent((src ?? '').replace(/^data:image\/svg\+xml;charset=utf-8,/, ''))

  it('keeps <style>, <use> and SMIL, which only an image can render without leaking into the app', () => {
    const svg = `<svg viewBox="0 0 160 60"><style>.a{fill:#10b981}</style><defs><circle id="c" r="9"/></defs><use href="#c"/><rect class="a" width="9" height="9"><animate attributeName="fill" to="#7c3aed" dur="1s"/></rect></svg>`
    const out = decode(svgImageSrc(svg))

    expect(out).toContain('xmlns="http://www.w3.org/2000/svg"')
    expect(out).toMatch(/<style>\.a\{fill:#10b981\}<\/style>/)
    expect(out).toContain('<use href="#c"')
    expect(out).toContain('<animate')
    expect(out).toContain('width="160"')
    expect(out).toContain('height="60"')
  })

  it('drops comments, whose `--` XML rejects, so a divider comment still renders', () => {
    const svg = `<svg viewBox="0 0 9 9"><!-- ---- chart ---- --><rect width="9" height="9"/><!-- end ---></svg>`
    const doc = new DOMParser().parseFromString(decode(svgImageSrc(svg)), 'image/svg+xml')

    expect(doc.querySelector('parsererror')).toBeNull()
    expect(doc.querySelector('svg > rect')).not.toBeNull()
  })

  it('returns null for text with no svg in it', () => {
    expect(svgImageSrc('just a fence')).toBeNull()
  })
})
