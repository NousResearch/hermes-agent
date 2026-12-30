import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { MarkdownTextContent, MessageTextContent } from './markdown-text'

// Regression for #82140: a plain filesystem href in assistant markdown
// (`[report](/home/user/report.md)`) rendered as a bare dead anchor —
// file:// is blocked in the renderer, and on a remote gateway the path
// isn't on this disk at all. Such links must route through the preview
// pipeline (PreviewAttachment → normalizeOrLocalPreviewTarget), which
// resolves the path at VIEW time against the session's backend: local
// connections read the file directly, remote connections fetch it over the
// authenticated /api/fs bridge. Media-extension paths keep their inline
// player instead.
describe('MarkdownLink filesystem hrefs', () => {
  afterEach(cleanup)

  // A file named mid-sentence stays link text inside its paragraph — a block
  // card there splits the sentence in two. The link is the view-time door:
  // click resolves against the session's backend and opens the preview pane.
  it('renders an absolute file path link as an inline link, not a card', async () => {
    render(<MarkdownTextContent isRunning={false} text="Wrote it: [report](/home/user/report.md) for you." />)

    const link = await screen.findByRole('link', { name: 'report' })

    expect(link.getAttribute('title')).toBe('/home/user/report.md')
    expect(link.closest('p')?.textContent).toBe('Wrote it: report for you.')
    expect(screen.queryByRole('button', { name: 'Open preview' })).toBeNull()
  })

  it('routes file:// and ~/ links the same way', async () => {
    render(
      <MarkdownTextContent isRunning={false} text={'See [notes](file:///srv/data/notes.txt) and [todo](~/todo.md)'} />
    )

    expect(await screen.findByRole('link', { name: 'notes' })).toBeTruthy()
    expect(screen.getByRole('link', { name: 'todo' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Open preview' })).toBeNull()
  })

  it('renders a MEDIA: tag mid-sentence as an inline link, and on its own line as a card', async () => {
    render(
      <MessageTextContent
        text={'Read MEDIA:/repo/README.md and the roadmap.\n\nMEDIA:/repo/roadmap.md\nMEDIA:/repo/notes.txt'}
      />
    )

    const inline = await screen.findByRole('link', { name: 'README.md' })

    expect(inline.closest('p')?.textContent).toBe('Read README.md and the roadmap.')
    // Back-to-back MEDIA: lines each keep their delivery card.
    expect(await screen.findAllByRole('button', { name: 'Open preview' })).toHaveLength(2)
  })

  it('routes angle-bracket file links whose path contains spaces', async () => {
    // CommonMark requires `<...>` destinations for paths with spaces; the
    // old FILE_LINK_RE charset `[^\)\s]*` couldn't match them, so the link
    // fell through to harden and rendered as "label [blocked]".
    render(<MarkdownTextContent isRunning={false} text={'See [notes](<~/My Notes/todo with spaces.md>)'} />)

    const link = await screen.findByRole('link', { name: 'notes' })

    expect(link.getAttribute('title')).toBe('~/My Notes/todo with spaces.md')
    expect(screen.queryByText(/blocked/)).toBeNull()
  })

  it('routes percent-encoded file links through the same preview pipeline', async () => {
    // Markdown renderers emit the href percent-encoded; the inline link keeps
    // the encoded form, and the electron side retries the decoded on-disk
    // path when the file is opened.
    render(<MarkdownTextContent isRunning={false} text={'See [notes](~/My%20Notes/todo%20with%20spaces.md)'} />)

    const link = await screen.findByRole('link', { name: 'notes' })

    expect(link.getAttribute('title')).toBe('~/My%20Notes/todo%20with%20spaces.md')
  })

  it('renders a media player for a media-extension path link', async () => {
    const { container } = render(<MarkdownTextContent isRunning={false} text="[clip](/tmp/demo.mp4)" />)

    await waitFor(() => expect(container.querySelector('video')).not.toBeNull())
    expect(container.querySelector('a[href="/tmp/demo.mp4"]')).toBeNull()
  })

  it.each([
    ['[guide](docs/guide.md)', 'guide.md'],
    ['[`main.py:42`](main.py:42)', 'main.py:42'],
    ['[`main.py:42`](~/p/main.py:42)', 'main.py:42'],
    ['[page](src/app/(auth)/page.tsx#L4 "Page")', 'page.tsx#L4'],
    ['[up](<../My Notes/todo.md>)', 'todo.md'],
    ['[clip](out/demo.mp4)', 'demo.mp4'],
    ['[setup](docs/guide.md#install)', 'guide.md']
  ])('opens %s in the preview', async (text, name) => {
    render(<MarkdownTextContent isRunning={false} relativeFileLinks text={text} />)

    await screen.findByText(name)
    expect(screen.getAllByRole('button', { name: 'Open preview' })).toHaveLength(1)
  })

  it('leaves anchors and web links alone', () => {
    render(<MarkdownTextContent isRunning={false} text="[frag](#section-2) and [site](https://example.com)" />)

    expect(screen.getAllByRole('link').map(link => link.getAttribute('href'))).toEqual([
      '#section-2',
      'https://example.com/'
    ])
  })

  it('shows a refused link as its plain label', () => {
    const { container } = render(<MarkdownTextContent isRunning={false} text="[plans](pricing) [v2](release.v2) [web](github.com/o/r/README.md) [x](javascript:alert(1))" />)

    expect(container.textContent).toBe('plans v2 web x')
    expect(container.querySelector('a')).toBeNull()
  })

  it('keeps a relative link inert in text not written in this chat, such as a room or report', () => {
    render(<MessageTextContent text="See [guide](docs/guide.md) and [report](/home/user/report.md)" />)

    expect(screen.getByText('guide').closest('a, button')).toBeNull()
    expect(screen.getByRole('link', { name: 'report' }).getAttribute('href')).toBe('/home/user/report.md')
    expect(screen.getAllByRole('link')).toHaveLength(1)
    expect(screen.queryByRole('button', { name: 'Open preview' })).toBeNull()
  })

  // Cases proposed by @hierophantos in #126734.
  it('routes a file:// link with a #L42 line fragment as an inline link', async () => {
    // The fragment is part of the href, not a separate markdown construct —
    // mediaKind() strips it before reading the extension, so a code file with
    // a line anchor still resolves to 'file' and keeps the inline link.
    render(
      <MarkdownTextContent isRunning={false} text="See [geometry.py:42](file:///Users/me/proj/geometry.py#L42)." />
    )

    const link = await screen.findByRole('link', { name: 'geometry.py:42' })

    expect(link.getAttribute('href')).toBe('file:///Users/me/proj/geometry.py#L42')
    expect(link.getAttribute('title')).toBe('file:///Users/me/proj/geometry.py#L42')
    expect(screen.queryByRole('button', { name: 'Open preview' })).toBeNull()
  })

  it('routes a bracketed file:// target containing spaces as an inline link', async () => {
    // CommonMark requires `<...>` destinations for paths with spaces (same
    // reason as the `~/My Notes/...` case above), here combined with an
    // explicit file:// scheme instead of a bare path.
    render(<MarkdownTextContent isRunning={false} text={'See [notes](<file:///Users/me/my notes/todo.md>)'} />)

    const link = await screen.findByRole('link', { name: 'notes' })

    expect(link.getAttribute('href')).toBe('file:///Users/me/my notes/todo.md')
    expect(link.getAttribute('title')).toBe('file:///Users/me/my notes/todo.md')
  })

  it('renders a file link that is the whole content of a list item as an inline link, not a card', async () => {
    // A tight list unwraps the item's paragraph, so the link becomes the
    // li's only child; it must stay the inline link, not escalate to a card.
    render(<MarkdownTextContent isRunning={false} text={'- [geometry.py](file:///Users/me/proj/geometry.py)'} />)

    const link = await screen.findByRole('link', { name: 'geometry.py' })

    expect(link.closest('li')?.textContent).toBe('geometry.py')
    expect(screen.queryByRole('button', { name: 'Open preview' })).toBeNull()
  })
})
