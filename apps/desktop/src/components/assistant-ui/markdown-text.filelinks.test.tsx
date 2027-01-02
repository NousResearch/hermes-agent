import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'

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

  it('routes an absolute file path link through the preview attachment', async () => {
    render(<MarkdownTextContent isRunning={false} text="Wrote it: [report](/home/user/report.md)" />)

    // PreviewAttachment paints the filename + an Open preview button —
    // that's the view-time door, not a dead <a>.
    await screen.findByText('report.md')
    expect(screen.getByRole('button', { name: 'Open preview' })).toBeTruthy()
    expect(document.querySelector('a[href="/home/user/report.md"]')).toBeNull()
  })

  it('routes file:// and ~/ links the same way', async () => {
    render(
      <MarkdownTextContent isRunning={false} text={'See [notes](file:///srv/data/notes.txt) and [todo](~/todo.md)'} />
    )

    await screen.findByText('notes.txt')
    await screen.findByText('todo.md')
    expect(screen.getAllByRole('button', { name: 'Open preview' })).toHaveLength(2)
  })

  it('routes angle-bracket file links whose path contains spaces', async () => {
    // CommonMark requires `<...>` destinations for paths with spaces; the
    // old FILE_LINK_RE charset `[^\)\s]*` couldn't match them, so the link
    // fell through to harden and rendered as "label [blocked]".
    render(<MarkdownTextContent isRunning={false} text={'See [notes](<~/My Notes/todo with spaces.md>)'} />)

    await screen.findByText('todo with spaces.md')
    expect(screen.getByRole('button', { name: 'Open preview' })).toBeTruthy()
    expect(screen.queryByText(/blocked/)).toBeNull()
  })

  it('routes percent-encoded file links through the same preview pipeline', async () => {
    // Markdown renderers emit the href percent-encoded; the renderer keeps
    // the encoded form in the card label, and the electron side retries the
    // decoded on-disk path when the file is opened.
    render(<MarkdownTextContent isRunning={false} text={'See [notes](~/My%20Notes/todo%20with%20spaces.md)'} />)

    await screen.findByText('todo%20with%20spaces.md')
    expect(screen.getByRole('button', { name: 'Open preview' })).toBeTruthy()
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

  it.each([
    ['[score](out/song.mid)', '/project/out/song.mid'],
    ['[score](./out/song.MIDI#intro)', '/project/out/song.MIDI']
  ])('plays %s from the owning chat on demand', async (text, path) => {
    const readFileDataUrl = vi.fn(async () => 'data:audio/midi;base64,SGVsbG8=')
    vi.stubGlobal('hermesDesktop', { readFileDataUrl })
    try {
      const view = { ...PRIMARY_SESSION_VIEW, $cwd: atom('/project') }
      render(
        <SessionViewProvider value={view}>
          <MarkdownTextContent isRunning={false} relativeFileLinks text={text} />
        </SessionViewProvider>
      )
      const play = await screen.findByRole('button', { name: 'Play MIDI' })
      expect(screen.getByRole('button', { name: 'Open preview' })).toBeTruthy()
      expect(readFileDataUrl).not.toHaveBeenCalled()
      fireEvent.click(play)
      await waitFor(() => expect(readFileDataUrl).toHaveBeenCalledWith(path, { maxBytes: 16 * 1024 * 1024 }))
      await screen.findByText('Audio playback is unavailable.')
    } finally {
      vi.unstubAllGlobals()
    }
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
    render(<MessageTextContent text="See [guide](docs/guide.md) and [report](/home/user/report.md) [score](out/song.mid)" />)

    expect(screen.getAllByRole('button', { name: 'Open preview' })).toHaveLength(1)
    expect(screen.getByText('guide')).toBeTruthy()
    expect(screen.getByText('score')).toBeTruthy()
    expect(screen.queryByLabelText('Play MIDI')).toBeNull()
  })
})
