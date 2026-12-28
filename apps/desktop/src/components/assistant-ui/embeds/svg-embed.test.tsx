import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import SvgRenderer from './svg-embed'

const ICON = '<svg viewBox="0 0 24 24" stroke="currentColor"><circle cx="12" cy="12" r="10"/></svg>'

function imageRoot(container: HTMLElement): Element {
  const src = container.querySelector('img')?.getAttribute('src') ?? ''

  return new DOMParser().parseFromString(decodeURIComponent(src.slice(src.indexOf(',') + 1)), 'image/svg+xml')
    .documentElement
}

describe('SvgRenderer', () => {
  afterEach(() => {
    cleanup()
    window.document.documentElement.classList.remove('dark')
  })

  it('draws with the surrounding text colour and font, and follows a theme change', async () => {
    const { container } = render(
      <div style={{ color: 'rgb(20, 20, 20)', fontFamily: 'system-ui, sans-serif' }}>
        <SvgRenderer code={ICON} />
      </div>
    )

    expect(imageRoot(container).getAttribute('color')).toBe('rgb(20, 20, 20)')
    expect(imageRoot(container).getAttribute('font-family')).toBe('system-ui, sans-serif')

    await act(async () => {
      ;(container.firstElementChild as HTMLElement).style.color = 'rgb(240, 240, 240)'
      window.document.documentElement.classList.add('dark')
    })

    await waitFor(() => expect(imageRoot(container).getAttribute('color')).toBe('rgb(240, 240, 240)'))
  })

  it("names the image from the SVG's own title and description, else its text", () => {
    const { container, rerender } = render(
      <SvgRenderer code="<svg><title>Sales</title><desc>By month</desc><text>Jan</text></svg>" />
    )

    expect(container.querySelector('img')?.alt).toBe('Sales — By month')

    rerender(<SvgRenderer code="<svg><g><title>tip</title><text>Jan</text></g><text>Feb</text></svg>" />)
    expect(container.querySelector('img')?.alt).toBe('Jan Feb')
  })

  it('leaves a colour and font the SVG sets itself alone', () => {
    const { container } = render(
      <div style={{ color: 'rgb(240, 240, 240)', fontFamily: 'system-ui' }}>
        <SvgRenderer code={ICON.replace('<svg ', '<svg color="#ff0000" font-family="serif" ')} />
      </div>
    )

    expect(imageRoot(container).getAttribute('color')).toBe('#ff0000')
    expect(imageRoot(container).getAttribute('font-family')).toBe('serif')
  })
})
