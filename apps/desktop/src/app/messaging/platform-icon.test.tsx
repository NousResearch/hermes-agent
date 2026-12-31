// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { PlatformSourceGlyph } from './platform-icon'

afterEach(() => {
  cleanup()
})

function glyphMarkup(platformId: string): string {
  const { container } = render(<PlatformSourceGlyph platformId={platformId} platformName={platformId} />)
  const svg = container.querySelector('svg.portal-session-source-svg')

  return svg?.innerHTML ?? ''
}

describe('onebot platform glyph', () => {
  it('renders the QQ brand glyph, not the generic fallback', () => {
    const markup = glyphMarkup('onebot')

    expect(markup).not.toBe('')
    expect(markup).toBe(glyphMarkup('qqbot'))
    expect(markup).not.toBe(glyphMarkup('unknown-platform'))
  })
})
