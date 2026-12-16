// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { MarkdownTextContent } from './markdown-text'

const TEXT = [
  'Ice floats because it is less dense than water.[1][2]',
  '',
  '## Sources',
  '',
  '[1] https://example.com/ice — Why ice floats',
  '[2] https://example.org/density — Water density tables',
  '    > "liquid water is densest near four degrees"'
].join('\n')

const openExternal = vi.fn()
const fetchLinkTitle = vi.fn()
const fetchSpy = vi.fn()

beforeEach(() => {
  Object.assign(window, { hermesDesktop: { fetchLinkTitle, openExternal } })
  vi.stubGlobal('fetch', fetchSpy)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  openExternal.mockReset()
  fetchLinkTitle.mockReset()
  fetchSpy.mockReset()
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

describe('inline citation links', () => {
  it('makes each adjacent marker its own focusable link that opens its own source', async () => {
    render(<MarkdownTextContent isRunning={false} text={TEXT} />)

    const citations = screen.getAllByRole('link').filter(link => link.dataset.slot === 'citation-link')

    expect(citations.map(link => link.textContent)).toEqual(['[1]', '[2]'])
    expect(citations.map(link => link.getAttribute('href'))).toEqual([
      'https://example.com/ice',
      'https://example.org/density'
    ])

    const second = citations[1]

    second.focus()
    expect(second.ownerDocument.activeElement).toBe(second)
    expect(second.getAttribute('aria-label')).toBe('Source 2: Water density tables (example.org)')

    // Ctrl-click takes the system-browser door, whose handoff is observable here.
    fireEvent.click(second, { ctrlKey: true, metaKey: true })

    expect(openExternal).toHaveBeenCalledWith('https://example.org/density')
  })

  it('resolves a hand-written citation link against this reply only', () => {
    render(<MarkdownTextContent isRunning={false} text={`Forged [nine](#cite/9) and [two](#cite/2).\n\n${TEXT}`} />)

    const citations = screen.getAllByRole('link').filter(link => link.dataset.slot === 'citation-link')

    expect(citations.map(link => link.getAttribute('href'))).toEqual([
      'https://example.org/density',
      'https://example.com/ice',
      'https://example.org/density'
    ])
    expect(screen.getByText(/Forged/).textContent).toContain('Forged nine and [2].')
  })

  it('previews the listed entry on hover without asking the network', async () => {
    render(<MarkdownTextContent isRunning={false} text={TEXT} />)

    const second = screen.getAllByRole('link').find(link => link.dataset.citationId === '2')!

    fireEvent.pointerMove(second, { pointerType: 'mouse' })
    fireEvent.pointerEnter(second, { pointerType: 'mouse' })
    fireEvent.focus(second)
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 300))
    })

    expect(fetchSpy).not.toHaveBeenCalled()
    expect(fetchLinkTitle).not.toHaveBeenCalled()
    expect(second.ownerDocument.querySelectorAll('img').length).toBe(0)
  })

  it('keeps an authored link whose label or address holds a bracketed number one whole link', () => {
    render(
      <MarkdownTextContent
        isRunning={false}
        text={`See [Version[1]](https://example.net/version) and [docs](https://example.net/a[2]).[2]\n\n${TEXT}`}
      />
    )

    const links = screen.getAllByRole('link')
    const authored = links.filter(link => link.getAttribute('href')?.startsWith('https://example.net/'))
    const citations = links.filter(link => link.dataset.slot === 'citation-link')

    expect(authored.map(link => [link.textContent, link.getAttribute('href')])).toEqual([
      ['Version[1]', 'https://example.net/version'],
      ['docs', 'https://example.net/a%5B2%5D']
    ])
    expect(citations.map(link => link.dataset.citationId)).toEqual(['2', '1', '2'])
  })

  it('keeps a numeric reference, a multiline label and a code label authored while an adjacent marker links', () => {
    const text = [
      'Read the [manual][3], the [first',
      'release[2] notes](https://example.net/notes) and [`run` step[1]](https://example.net/run).',
      'Per [docs][ref][2].',
      '',
      '[3]: https://example.net/manual',
      '[ref]: https://example.net/docs',
      '',
      TEXT
    ].join('\n')

    render(<MarkdownTextContent isRunning={false} text={text} />)

    const links = screen.getAllByRole('link')
    const authored = links.filter(link => link.getAttribute('href')?.startsWith('https://example.net/'))
    const citations = links.filter(link => link.dataset.slot === 'citation-link')

    // Reference links resolve against definitions in a later block, and the
    // bracketed number they name never paints as a citation.
    expect(authored.map(link => [link.textContent?.replace(/\s+/g, ' '), link.getAttribute('href')])).toEqual([
      ['manual', 'https://example.net/manual'],
      ['first release[2] notes', 'https://example.net/notes'],
      ['run step[1]', 'https://example.net/run'],
      ['docs', 'https://example.net/docs']
    ])
    expect(screen.getByText(/Read the/).textContent).toContain('Read the manual, the')
    expect(citations.map(link => link.dataset.citationId)).toEqual(['2', '1', '2'])
  })
})
