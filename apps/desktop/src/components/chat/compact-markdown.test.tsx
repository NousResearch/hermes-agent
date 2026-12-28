import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { CompactMarkdown } from './compact-markdown'

const originalHost = window.document.documentElement.dataset.hermesDesktopHost
const originalHermesDesktop = window.hermesDesktop

afterEach(() => {
  if (originalHost === undefined) {
    delete window.document.documentElement.dataset.hermesDesktopHost
  } else {
    window.document.documentElement.dataset.hermesDesktopHost = originalHost
  }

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

  it('preserves formatted children inside blocked links', () => {
    const { container } = render(<CompactMarkdown text="[**bold** `code`](irc://irc.libera.chat/hermes)" />)

    expect(container.querySelector('[data-streamdown="strong"]')?.textContent).toBe('bold')
    expect(container.querySelector('code')?.textContent).toBe('code')
    expect(container.querySelector('a')).toBeNull()
    expect(container.querySelector('[href]')).toBeNull()
  })

  it.each([
    'data:text/plain,hello',
    'blob:https://example.com/1234',
    'javascript:alert(1)',
    'hermes://settings',
    'file:///tmp/report.md',
    'docs/guide.md'
  ])('keeps upstream-blocked href %s inert without links on native and browser hosts', rawHref => {
    for (const host of [undefined, 'browser'] as const) {
      if (host === undefined) {
        delete window.document.documentElement.dataset.hermesDesktopHost
      } else {
        window.document.documentElement.dataset.hermesDesktopHost = host
      }

      const { container, unmount } = render(<CompactMarkdown text={`[label](${rawHref})`} />)

      expect(container.textContent).toContain('label')
      expect(container.querySelector('a')).toBeNull()
      expect(container.querySelector('[href]')).toBeNull()
      unmount()
    }
  })
})
