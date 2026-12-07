import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { MarkdownTextContent } from './markdown-text'

// Regression for #121321: authored markdown link labels are the text the
// model wrote, and formatted labels count. An inline-code label
// ([`v1.0.1`](url)) used to be dropped by childrenToText (it only handled
// plain strings), so the link fell through to a title fetch or a URL-slug
// fallback label that title-cased the identifier (`V1.0.1`). The authored
// label must win, with its exact casing preserved. Bare URLs keep their
// identifier casing too when no title is fetched (`README.md`, not
// `README.Md`).
describe('MarkdownLink authored labels', () => {
  afterEach(cleanup)

  it('opens a validated Obsidian note on click, only in the local Desktop transcript', () => {
    const openObsidianNote = vi.fn().mockResolvedValue(undefined)
    const fetchLinkTitle = vi.fn()
    const note = 'obsidian://open?vault=Example%20Vault&file=Projects%2FRelease%20Notes.md%23Tasks'
    const text = `[Owner note](${note}) [Other action](obsidian://new?vault=Example%20Vault&file=Note.md)`

    vi.stubGlobal('hermesDesktop', { fetchLinkTitle, openObsidianNote })

    try {
      const view = render(<MarkdownTextContent isRunning={false} text={text} />)

      expect(openObsidianNote).not.toHaveBeenCalled()
      expect(fetchLinkTitle).not.toHaveBeenCalled()
      expect(screen.queryByRole('link', { name: 'Other action' })).toBeNull()
      fireEvent.click(screen.getByRole('link', { name: 'Owner note' }))
      expect(openObsidianNote).toHaveBeenCalledExactlyOnceWith(note)

      view.rerender(<MarkdownTextContent isRunning={false} previewOnly text={text} />)
      expect(screen.queryByRole('link', { name: 'Owner note' })).toBeNull()
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('preserves an inline-code link label with its exact casing', async () => {
    render(<MarkdownTextContent isRunning={false} text="Tagged [`v1.0.1`](https://example.com/releases/tag/v1.0.1)." />)

    await screen.findByText('v1.0.1')
    const anchor = screen.getByRole('link') as HTMLAnchorElement

    expect(anchor.getAttribute('href')).toBe('https://example.com/releases/tag/v1.0.1')
    expect(anchor.textContent).toContain('v1.0.1')
  })

  it('prefers the authored inline-code label over a fetched page title', async () => {
    const fetchLinkTitle = vi.fn().mockResolvedValue('Releases · example')

    ;(window as unknown as { hermesDesktop: object }).hermesDesktop = {
      fetchLinkTitle,
      openExternal: vi.fn().mockResolvedValue(undefined)
    }

    try {
      render(
        <MarkdownTextContent isRunning={false} text="Tagged [`v1.0.1`](https://example.com/releases/tag/v1.0.1)." />
      )

      await screen.findByText('v1.0.1')
      expect(fetchLinkTitle).not.toHaveBeenCalled()
    } finally {
      delete (window as unknown as { hermesDesktop?: object }).hermesDesktop
    }
  })

  it('keeps a bare URL fully visible with its exact casing', async () => {
    render(<MarkdownTextContent isRunning={false} text="See https://example.com/repository/blob/main/README.md" />)

    const anchor = (await screen.findByRole('link')) as HTMLAnchorElement

    expect(anchor.getAttribute('href')).toBe('https://example.com/repository/blob/main/README.md')
    // The full URL is the label (#121007), so its identifier casing is
    // exactly what the sender wrote — never a title-cased `README.Md`.
    expect(anchor.textContent).toContain('README.md')
    expect(anchor.textContent).not.toContain('README.Md')
  })

  it('keeps a plain authored label untouched', () => {
    render(<MarkdownTextContent isRunning={false} text="[v1.0.1](https://example.com/releases/tag/v1.0.1)" />)

    expect(screen.getByRole('link').textContent).toContain('v1.0.1')
  })

  // A GitHub pull-request link shortens only when its label restates the PR; an authored label wins.
  it('keeps an authored label on a GitHub pull-request link', () => {
    render(
      <MarkdownTextContent
        isRunning={false}
        text="[`my fix`](https://github.com/NousResearch/hermes-agent/pull/164443#discussion_r4809715896)"
      />
    )

    const anchor = screen.getByRole('link') as HTMLAnchorElement

    expect(anchor.textContent).toBe('my fix')
    expect(anchor.querySelector('code')?.textContent).toBe('my fix')
    expect(anchor.getAttribute('href')).toBe(
      'https://github.com/NousResearch/hermes-agent/pull/164443#discussion_r4809715896'
    )
  })

  it('shortens a bare GitHub pull-request URL to PR #N', () => {
    render(
      <MarkdownTextContent isRunning={false} text="See https://github.com/NousResearch/hermes-agent/pull/164443" />
    )

    expect(screen.getByRole('link').textContent).toBe('PR #164443')
  })

  // A Linear issue link shortens only when its label restates the issue; an authored label wins.
  it('keeps an authored label on a Linear issue link', () => {
    render(
      <MarkdownTextContent
        isRunning={false}
        text="[`the link preview ticket`](https://linear.app/hermes/issue/HADESK-455/link-previews#comment-1)"
      />
    )

    const anchor = screen.getByRole('link') as HTMLAnchorElement

    expect(anchor.textContent).toBe('the link preview ticket')
    expect(anchor.querySelector('code')?.textContent).toBe('the link preview ticket')
    expect(anchor.getAttribute('href')).toBe('https://linear.app/hermes/issue/HADESK-455/link-previews#comment-1')
  })

  it('shortens a bare Linear issue URL to its identifier', () => {
    render(
      <MarkdownTextContent isRunning={false} text="See https://linear.app/hermes/issue/HADESK-455/link-previews" />
    )

    expect(screen.getByRole('link').textContent).toBe('HADESK-455')
  })
})
