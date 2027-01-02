import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setAlwaysExternalLinks } from '@/store/external-links'
import { $previewTabs, $visiblePreviewTabs } from '@/store/preview'
import { $connection, $selectedStoredSessionId, setSessions } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import { LocalFilePreview, MarkdownPreview } from './preview-file'

it("keeps a pinned note's diff and links on the note's machine while a local chat is open", async () => {
  const gitRoot = vi.fn(async () => '/vault')
  const fileDiff = vi.fn(async () => '@@ -1 +1 @@\n-local\n+private')

  const api = vi.fn(async ({ path }: { connectionId?: string; path: string }) => {
    if (path.startsWith('/api/fs/git-root')) {
      return { root: '/vault' }
    }

    return path.startsWith('/api/git/file-diff')
      ? { diff: '@@ -1 +1 @@\n-old\n+box line' }
      : { binary: false, byteSize: 16, language: 'markdown', text: '[next](other.md)' }
  })

  $previewTabs.set([])
  vi.stubGlobal('hermesDesktop', { api, git: { fileDiff }, gitRoot })
  $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
  setSessions([
    { connection_id: 'local', id: 'here', profile: 'default' } as SessionInfo,
    { connection_id: 'box', id: 'box-chat', profile: 'default' } as SessionInfo
  ])
  $selectedStoredSessionId.set('here')

  try {
    const path = '/vault/note.md'
    render(
      <LocalFilePreview
        reloadKey={0}
        sessionId="box-chat"
        target={{ kind: 'file', label: 'note.md', path, previewKind: 'text', source: path, url: `file://${path}` }}
      />
    )

    await screen.findByRole('button', { name: /^diff$/i })
    expect(gitRoot).not.toHaveBeenCalled()
    expect(fileDiff).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: /^preview$/i }))
    fireEvent.click(await screen.findByRole('link', { name: 'next' }))

    // Read from Box, yet shown beside the local chat.
    await waitFor(() =>
      expect($visiblePreviewTabs.get().map(tab => [tab.target.path, tab.sessionId])).toEqual([
        ['/vault/other.md', 'box-chat']
      ])
    )
    expect(new Set(api.mock.calls.map(([request]) => request.connectionId))).toEqual(new Set(['box']))
  } finally {
    cleanup()
    vi.unstubAllGlobals()
    $previewTabs.set([])
    $connection.set(null)
    $selectedStoredSessionId.set(null)
    setSessions([])
  }
})

it('opens minified JSON indented, without line refs, and keeps the real line in Source', async () => {
  const text = '{"id":12345678901234567890,"list":[1,2]}'
  vi.stubGlobal('hermesDesktop', {
    readFileText: vi.fn(async () => ({ binary: false, byteSize: text.length, language: 'json', text }))
  })

  try {
    const path = '/work/data.json'

    const { container } = render(
      <LocalFilePreview
        reloadKey={0}
        target={{ kind: 'file', label: 'data.json', path, previewKind: 'text', source: path, url: `file://${path}` }}
      />
    )

    const lines = () => [...container.querySelectorAll<HTMLElement>('[data-source-line]')]
    const code = () => container.querySelector('.preview-source-code')?.textContent

    const preview = await screen.findByRole('button', { name: /^preview$/i })
    expect(code()).toContain('\n  "id": 12345678901234567890,')
    expect(lines()).toHaveLength(7)
    expect(lines().some(line => line.draggable)).toBe(false)

    fireEvent.click(screen.getByRole('button', { name: /^source$/i }))
    expect(code()).toBe(text)
    expect(lines().map(line => line.draggable)).toEqual([true])

    fireEvent.click(preview)
    expect(lines()).toHaveLength(7)
    expect(container.querySelector('[data-find-scope="preview"]')).not.toBeNull()
  } finally {
    cleanup()
    vi.unstubAllGlobals()
  }
})

// Behavior tests for the .md file preview renderer: input markdown goes
// through normalizeFilePreviewMath -> Streamdown (+ KaTeX math plugin) and must
// come out as real rendered elements, matching what the chat transcript
// renderer produces. Guards the regression where the preview was a bare
// Streamdown pass with no math plugin and no table/img/a components.
describe('MarkdownPreview', () => {
  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
  })

  it('shows leading YAML frontmatter as metadata rows, not a rule and a paragraph', () => {
    const { container } = render(
      <MarkdownPreview text={'---\ntitle: Trip notes\ntags:\n  - travel\n  - food\n---\n\n# Day one\n\nBody.'} />
    )

    const block = container.querySelector('[data-preview-frontmatter]')
    expect(block?.textContent).toContain('Trip notes')
    expect(block?.textContent).toContain('- travel\n- food')
    expect(container.querySelector('hr')).toBeNull()
    // Its line in the file, block included: Edit opens there.
    expect(screen.getByRole('heading', { name: 'Day one' }).dataset.sourceLine).toBe('8')
    expect(screen.queryByText(/title: Trip notes/)).toBeNull()
  })

  it.each([
    ['a line that is no field', '---\nJust a thought\nstatus: draft\n---\n\n# Note', 'Just a thought'],
    ['a longer rule instead of a closing fence', '---\nstatus: draft\n----\n\n# Note', 'status: draft']
  ])('leaves the note as written when the block has %s', (_name, text, kept) => {
    const { container } = render(<MarkdownPreview text={text} />)

    expect(container.querySelector('[data-preview-frontmatter]')).toBeNull()
    expect(container.textContent).toContain(kept)
    expect(screen.getByRole('heading', { name: 'Note' })).toBeTruthy()
  })

  it('renders block and inline math through KaTeX', () => {
    // Nothing to wait for: every equation counts as in view.
    vi.stubGlobal('IntersectionObserver', undefined)

    // KaTeX marks its output; raw "$" delimiters must be gone.
    const { container } = render(
      <MarkdownPreview
        text={'Formula:\n\n$$\nx = \\frac{-b \\pm \\sqrt{b^2-4ac}}{2a}\n$$\n\nInline $a^2 + b^2 = c^2$ too.'}
      />
    )

    expect(container.querySelector('.katex')).not.toBeNull()
    expect(screen.queryByText(/\$\$/)).toBeNull()
  })

  it('renders GFM tables with header and body cells', () => {
    const { container } = render(<MarkdownPreview text={'| h1 | h2 |\n| --- | --- |\n| a | b |'} />)

    const table = container.querySelector('table')
    expect(table).not.toBeNull()
    expect(table?.querySelector('thead th')?.textContent).toBe('h1')
    expect(table?.querySelector('tbody td')?.textContent).toBe('a')
  })

  it('renders images with alt text', () => {
    const { container } = render(<MarkdownPreview text={'![a chart](https://example.com/chart.png)'} />)

    const img = container.querySelector('img')
    expect(img?.getAttribute('alt')).toBe('a chart')
    expect(img?.getAttribute('src')).toBe('https://example.com/chart.png')
  })

  it('opens an https link in the in-app browser instead of a blank window', async () => {
    $previewTabs.set([])
    setAlwaysExternalLinks(false)
    render(<MarkdownPreview text={'[docs](https://example.com/docs)'} />)

    const anchor = screen.getByRole('link', { name: 'docs' })
    const click = new MouseEvent('click', { bubbles: true, cancelable: true })

    anchor.dispatchEvent(click)
    expect(click.defaultPrevented).toBe(true)

    await waitFor(() => {
      expect(
        $previewTabs.get().some(tab => tab.target.kind === 'url' && tab.target.url === 'https://example.com/docs')
      ).toBe(true)
    })
  })

  it('scrolls a table-of-contents link to its heading without changing the app route', () => {
    $previewTabs.set([])

    const hash = window.location.hash
    const scroll = vi.fn()

    HTMLElement.prototype.scrollIntoView = scroll

    const { container } = render(
      <MarkdownPreview text={'## Managed Tiered KV Cache\n\n[jump](#managed-tiered-kv-cache)'} />
    )

    const heading = container.querySelector('#managed-tiered-kv-cache')

    expect(heading?.tagName).toBe('H2')
    fireEvent.click(screen.getByRole('link', { name: 'jump' }))
    expect(scroll).toHaveBeenCalledTimes(1)
    expect(window.location.hash).toBe(hash)
    expect($previewTabs.get()).toEqual([])
  })

  it('scrolls to a heading whose TOC link uses a different Unicode normalization', () => {
    const scroll = vi.fn()

    HTMLElement.prototype.scrollIntoView = scroll

    render(<MarkdownPreview text={'## \u30D3\n\n[jump](#\u30D2\u3099)'} />)

    fireEvent.click(screen.getByRole('link', { name: 'jump' }))
    expect(scroll).toHaveBeenCalledTimes(1)
  })

  it('opens a relative markdown link as the sibling file', async () => {
    $previewTabs.set([])
    render(<MarkdownPreview filePath="/vault/notes/index.md" text={'[next](../other.md)'} />)

    fireEvent.click(screen.getByRole('link', { name: 'next' }))

    await waitFor(() => {
      expect($previewTabs.get().some(tab => tab.target.kind === 'file' && tab.target.path === '/vault/other.md')).toBe(
        true
      )
    })
  })

  it('does not navigate a scriptable link', () => {
    $previewTabs.set([])

    const { container } = render(<MarkdownPreview text={'[bad](javascript:alert(1))'} />)

    expect(container.querySelector('a[href^="javascript:"]')).toBeNull()
    expect($previewTabs.get()).toEqual([])
  })
})
