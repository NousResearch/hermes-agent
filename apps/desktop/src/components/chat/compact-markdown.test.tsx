import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { CompactMarkdown } from './compact-markdown'

const originalHermesDesktop = window.hermesDesktop

afterEach(() => {
  window.hermesDesktop = originalHermesDesktop
})

describe('CompactMarkdown links', () => {
  it.each([
    ['https://example.com/docs?q=1', 'https://example.com/docs?q=1'],
    ['http://example.com', 'http://example.com/'],
    ['mailto:team@example.com', 'mailto:team@example.com']
  ])('routes allowlisted URL %s through ExternalLink', (rawHref, expectedHref) => {
    const openExternal = vi.fn().mockResolvedValue({ ok: true })
    window.hermesDesktop = { ...window.hermesDesktop, openExternal } as typeof window.hermesDesktop

    render(<CompactMarkdown text={`[allowed](${rawHref})`} />)

    const link = screen.getByRole('link', { name: 'allowed' })
    expect(link.getAttribute('href')).toBe(expectedHref)
    expect(link.getAttribute('target')).toBe('_blank')
    expect(link.getAttribute('rel')).toBe('noopener noreferrer')

    if (rawHref.startsWith('mailto:')) {
      fireEvent.click(link)
      expect(openExternal).toHaveBeenCalledWith(expectedHref)
    }
  })

  it.each([
    'irc://irc.libera.chat/hermes',
    'ircs://irc.libera.chat/hermes',
    'xmpp:user@example.com',
    '//evil.example/path',
    '/api/secret',
    '#/settings',
    '#section'
  ])('renders non-allowlisted href %s as inert text', rawHref => {
    const { container } = render(<CompactMarkdown text={`[label](${rawHref})`} />)

    expect(screen.getByText('label')).toBeTruthy()
    expect(container.querySelector('a')).toBeNull()
    expect(container.querySelector('[href]')).toBeNull()
  })
})
