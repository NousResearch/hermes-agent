import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { CompactMarkdown } from './compact-markdown'

// Regression for #166225: tool detail bodies use CompactMarkdown directly,
// so it must share the text-only linkBlockPolicy while keeping URL hardening.
describe('CompactMarkdown link hardening', () => {
  afterEach(cleanup)

  it('renders unrewritten relative, protocol-relative, and unsafe links as clean inert text without literal [blocked]', () => {
    const { container } = render(
      <CompactMarkdown
        text={
          'See [plans](pricing), [guide](docs/guide.md), [dot](./docs/guide.md), [cdn](//cdn.example.com/a.js), <a href="/.//evil.com/x">dotseg</a>, <a href="/%2e//evil.com/x">encdot</a>, <a href="/x/..//evil.com/a">updot</a>, <a href="/..//evil.com/y">rootup</a>, [bad](javascript:alert(1)), and [docs](https://example.com).'
        }
      />
    )

    for (const label of ['plans', 'guide', 'dot', 'cdn', 'dotseg', 'encdot', 'updot', 'rootup', 'bad']) {
      expect(container.textContent).toContain(label)
    }
    expect(container.textContent).not.toContain('[blocked]')

    const links = screen.getAllByRole('link')
    expect(links).toHaveLength(1)
    expect(links[0]?.getAttribute('href')).toBe('https://example.com/')
  })
})
