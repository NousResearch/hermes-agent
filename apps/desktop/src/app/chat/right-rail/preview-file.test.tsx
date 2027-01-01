import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import * as client from '@/api/client'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import { PaneGroupContext } from '@/components/pane-shell/pane-visibility'
import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, activateTreePane, isPaneVisible } from '@/components/pane-shell/tree/store'
import { BROWSER_BRIDGE_STUBS } from '@/lib/browser-bridge-stubs'
import { localPreviewTarget } from '@/lib/local-preview'
import { setAlwaysExternalLinks } from '@/store/external-links'
import { selectRightRailTab } from '@/store/layout'
import { OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $previewTabs, $previewTarget, $visiblePreviewTabs, openPreview, previewTabId } from '@/store/preview'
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

it.each(['section', 'cover.png'])('resolves target.md#%s on the pinned note’s machine', async fragment => {
  const normalizePreviewTarget = vi.fn((raw: string, cwd: string) => localPreviewTarget(raw, cwd))
  const api = vi.fn(async ({ path }: { connectionId?: string; path: string }) => {
    const url = new URL(path, 'https://example.test')
    const file = url.searchParams.get('path')
    if (file === '/vault/target.md#cover.png') {
      return { dataUrl: 'data:image/png;base64,AA==' }
    }
    if (file === '/vault/target.md') {
      return { binary: false, byteSize: 10, text: '## Section' }
    }
    throw new Error('File not found')
  })
  vi.stubGlobal('hermesDesktop', { api, normalizePreviewTarget })
  $previewTabs.set([])
  $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
  setSessions([
    { connection_id: 'local', id: 'here', profile: 'default' } as SessionInfo,
    { connection_id: 'box', id: 'box-chat', profile: 'default' } as SessionInfo
  ])
  $selectedStoredSessionId.set('here')
  const scroll = vi.fn()
  const original = HTMLElement.prototype.scrollIntoView
  HTMLElement.prototype.scrollIntoView = scroll

  try {
    const path = fragment === 'section' ? '/vault/target.md' : '/vault/target.md#cover.png'
    openPreview(localPreviewTarget(path)!)
    render(<MarkdownPreview filePath="/vault/note.md" sessionId="box-chat" text={`[go](target.md#${fragment})`} />)
    fireEvent.click(screen.getByRole('link', { name: 'go' }))
    await waitFor(() =>
      expect($visiblePreviewTabs.get().map(tab => [tab.target.path, tab.sessionId, tab.pinned])).toEqual([
        [path, 'here', false],
        [path, 'box-chat', true]
      ])
    )
    const tab = $visiblePreviewTabs.get()[1]
    expect($previewTarget.get()).toBe(tab.target)
    if (fragment === 'section') {
      const { container } = render(<LocalFilePreview reloadKey={0} sessionId={tab.sessionId} target={tab.target} />)
      await waitFor(() => expect(scroll).toHaveBeenCalledOnce())
      expect(scroll.mock.contexts[0]).toBe(container.querySelector('h2#section'))
    } else {
      expect(tab.target.dataUrl).toBe('data:image/png;base64,AA==')
    }
    expect(normalizePreviewTarget).not.toHaveBeenCalled()
    expect(new Set(api.mock.calls.map(([request]) => request.connectionId))).toEqual(new Set(['box']))
    expect(api.mock.calls.some(([request]) => request.path.includes('session_id=box-chat'))).toBe(true)
  } finally {
    HTMLElement.prototype.scrollIntoView = original
    cleanup()
    vi.unstubAllGlobals()
    $previewTabs.set([])
    $connection.set(null)
    $selectedStoredSessionId.set(null)
    setSessions([])
  }
})

function Destination() {
  const target = useStore($previewTarget)

  return target ? <LocalFilePreview reloadKey={0} target={target} /> : null
}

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

  it.each(['target.md#reporting-identity', 'file:///vault/target.md#Reporting%20identity'])(
    'scrolls the destination on first and repeated clicks of %s',
    async href => {
      $previewTabs.set([])
      const hash = window.location.hash
      const scroll = vi.fn()
      const original = HTMLElement.prototype.scrollIntoView
      HTMLElement.prototype.scrollIntoView = scroll
      vi.stubGlobal('hermesDesktop', {
        normalizePreviewTarget: async (raw: string, cwd: string) =>
          raw === 'target.md' || raw.startsWith('file:') ? localPreviewTarget(raw, cwd) : { previewKind: 'missing' },
        readFileText: async (path: string) => ({ path, text: '# Target document\n\n## Reporting identity' })
      })

      try {
        render(<MarkdownPreview filePath="/vault/source.md" text={`## Reporting identity\n\n[jump](${href})`} />)
        const { container } = render(<Destination />)
        const jump = screen.getByRole('link', { name: 'jump' })

        for (const count of [1, 2]) {
          fireEvent.click(jump)
          await waitFor(() => expect($previewTarget.get()?.path).toBe('/vault/target.md'))
          await waitFor(() => expect(scroll).toHaveBeenCalledTimes(count))
          expect(scroll.mock.contexts[count - 1]).toBe(container.querySelector('h2[id="reporting-identity"]'))
          expect($previewTabs.get()).toHaveLength(1)
          expect(window.location.hash).toBe(hash)
        }
      } finally {
        HTMLElement.prototype.scrollIntoView = original
        vi.unstubAllGlobals()
      }
    }
  )

  it.each(['closed', 'files', 'overview', 'back', 'stay'])('respects the narrow sheet (%s)', async choice => {
    const previous = $narrowOverlayPaneIds.get()
    const source = localPreviewTarget('/vault/source.md')!
    const pane = `preview-tile:${previewTabId(source)}`
    const pending = Promise.withResolvers<void>()
    const normalize = vi.fn(async (raw: string, cwd: string) => {
      if (raw === 'target.md#section') {
        await pending.promise
        return { previewKind: 'missing' }
      }
      return localPreviewTarget(raw, cwd)
    })
    vi.stubGlobal('hermesDesktop', { normalizePreviewTarget: normalize })
    $previewTabs.set([])
    openPreview(source)
    $narrowOverlayPaneIds.set(new Set([pane, 'files', OVERVIEW_PANE_ID]))

    try {
      render(<MarkdownPreview filePath={source.path} text="[go](target.md#section)" />)
      fireEvent.click(screen.getByRole('link', { name: 'go' }))
      await waitFor(() => expect(normalize).toHaveBeenCalledWith('target.md#section', '/vault'))

      // Closing or switching tools leaves the selected preview unchanged. The first id is the pane on screen.
      if (choice === 'closed') {
        $narrowOverlayPaneIds.set(new Set())
      } else if (choice !== 'stay') {
        $narrowOverlayPaneIds.set(new Set([choice === 'overview' ? OVERVIEW_PANE_ID : 'files', pane]))
      }
      if (choice === 'back' || choice === 'stay') {
        $narrowOverlayPaneIds.set(new Set([pane, 'files']))
      }
      expect($previewTarget.get()).toBe(source)
      await act(async () => pending.resolve())
      expect($previewTarget.get()?.path).toBe(choice === 'stay' ? '/vault/target.md' : source.path)
      expect($previewTabs.get()).toHaveLength(choice === 'stay' ? 2 : 1)
    } finally {
      $narrowOverlayPaneIds.set(previous)
      $previewTabs.set([])
    }
  })

  it('keeps the Markdown scroll position when the file watch rechecks the same note', async () => {
    const target = localPreviewTarget('/vault/target.md')!
    let text = '## Reporting identity'
    vi.stubGlobal('hermesDesktop', { readFileText: async (path: string) => ({ path, text }) })

    try {
      const view = render(<LocalFilePreview reloadKey={0} target={target} />)
      const heading = await screen.findByRole('heading', { name: 'Reporting identity' })
      const scroller = heading.closest<HTMLElement>('[data-find-scope="preview"]')!
      scroller.scrollTop = 320

      text += '\n\nUpdated below the heading'
      view.rerender(<LocalFilePreview autoReloadKey={1} reloadKey={0} target={target} />)
      const updated = await screen.findByText('Updated below the heading')
      expect(updated.closest('[data-find-scope="preview"]')?.scrollTop).toBe(320)
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('prefers an existing filename containing a literal hash after .md', async () => {
    $previewTabs.set([])
    vi.stubGlobal('hermesDesktop', {
      normalizePreviewTarget: async (raw: string, cwd: string) => localPreviewTarget(raw, cwd)
    })

    try {
      render(<MarkdownPreview filePath="/vault/source.md" text="[file](target.md#draft)" />)
      fireEvent.click(screen.getByRole('link', { name: 'file' }))
      await waitFor(() => expect($previewTarget.get()?.path).toBe('/vault/target.md#draft'))
    } finally {
      vi.unstubAllGlobals()
    }
  })

  describe.each(['browser', 'remote'])('%s without file size metadata', host => {
    beforeEach(() => {
      $previewTabs.set([])
      if (host === 'browser') {
        window.document.documentElement.dataset.hermesDesktopHost = 'browser'
        vi.stubGlobal('hermesDesktop', BROWSER_BRIDGE_STUBS)
      } else {
        $connection.set({ mode: 'remote' } as never)
        vi.stubGlobal('hermesDesktop', {
          normalizePreviewTarget: async (raw: string) => localPreviewTarget(raw, '/vault')
        })
      }
    })

    afterEach(() => {
      $previewTabs.set([])
      $connection.set(null)
      delete window.document.documentElement.dataset.hermesDesktopHost
      vi.restoreAllMocks()
      vi.unstubAllGlobals()
    })

    it.each([
      ['png', 'read'],
      ['pdf', 'stat'],
      ['png', 'fallback'],
      ['pdf', 'back']
    ])('keeps the later tab selection during a slow %s %s', async (ext, stage) => {
      const source = localPreviewTarget('/vault/source.md')!
      const draft = localPreviewTarget('/vault/target.md#draft')!
      openPreview(draft)
      openPreview(source)
      const tabs = $previewTabs.get()
      const pending = Promise.withResolvers<void>()
      const started = vi.fn()
      vi.spyOn(client, 'hermesApi').mockImplementation(async request => {
        const url = new URL(request.path, 'https://example.test')
        const op = url.pathname.split('/').pop()
        if (op === 'read-data-url' && (stage === 'read' || stage === 'back')) {
          started()
          await pending.promise
          return { dataUrl: 'data:application/octet-stream;base64,AA==' }
        }
        if (op === 'stat' && stage === 'stat') {
          started()
          await pending.promise
          return { size: 20_000_000 }
        }
        if (op === 'read-text' && url.searchParams.get('path') === '/vault/target.md') {
          started()
          await pending.promise
          return { path: '/vault/target.md', text: '# Cover', byteSize: 7 }
        }
        throw new Error('File not found')
      })

      render(<MarkdownPreview filePath={source.path} text={`[go](target.md#cover.${ext})`} />)
      fireEvent.click(screen.getByRole('link', { name: 'go' }))
      await waitFor(() => expect(started).toHaveBeenCalledOnce())
      selectRightRailTab(previewTabId(draft))
      expect($previewTarget.get()).toBe(draft)
      if (stage === 'back') {
        selectRightRailTab(previewTabId(source))
      }
      await act(async () => pending.resolve())
      expect($previewTarget.get()).toBe(stage === 'back' ? source : draft)
      expect($previewTabs.get()).toEqual(tabs)
    })

    it.each(['overview', 'back', 'fallback', 'other group'])('respects a later pane choice (%s)', async choice => {
      const source = localPreviewTarget('/vault/source.md')!
      openPreview(source)
      const pane = `preview-tile:${previewTabId(source)}`
      const side = group([pane, OVERVIEW_PANE_ID])
      const other = group(['workspace', 'files'])
      const previous = $layoutTree.get()
      const pending = Promise.withResolvers<void>()
      const started = vi.fn()
      vi.spyOn(client, 'hermesApi').mockImplementation(async request => {
        const url = new URL(request.path, 'https://example.test')
        const fallback = choice === 'fallback'
        if (url.pathname !== (fallback ? '/api/fs/read-text' : '/api/fs/read-data-url')) {
          throw new Error('File not found')
        }
        started()
        await pending.promise
        return fallback
          ? { path: '/vault/target.md', text: '# Cover', byteSize: 7 }
          : { dataUrl: 'data:image/png;base64,AA==' }
      })

      try {
        $layoutTree.set(split('row', [other, side]))
        render(
          <PaneGroupContext.Provider value={side.id}>
            <MarkdownPreview filePath={source.path} text="[go](target.md#cover.png)" />
          </PaneGroupContext.Provider>
        )
        fireEvent.click(screen.getByRole('link', { name: 'go' }))
        await waitFor(() => expect(started).toHaveBeenCalledOnce())
        if (choice === 'other group') {
          activateTreePane(other.id, 'files')
          expect(isPaneVisible(pane)).toBe(true)
        } else {
          activateTreePane(side.id, OVERVIEW_PANE_ID)
          expect(isPaneVisible(OVERVIEW_PANE_ID)).toBe(true)
          if (choice === 'back') {
            activateTreePane(side.id, pane)
          }
        }
        // Overview changes the active pane without changing the selected preview tab.
        expect($previewTarget.get()).toBe(source)
        await act(async () => pending.resolve())
        expect($previewTarget.get()?.path).toBe(choice === 'other group' ? '/vault/target.md#cover.png' : source.path)
        expect($previewTabs.get()).toHaveLength(choice === 'other group' ? 2 : 1)
      } finally {
        $layoutTree.set(previous)
      }
    })

    it('falls back to the note when both the media read and stat fail', async () => {
      vi.spyOn(client, 'hermesApi').mockImplementation(async request => {
        const url = new URL(request.path, 'https://example.test')
        if (url.searchParams.get('path') === '/vault/target.md') {
          return { path: '/vault/target.md', text: '# Cover', byteSize: 7 }
        }
        throw new Error('File not found')
      })
      render(<MarkdownPreview filePath="/vault/source.md" text="[go](target.md#cover.pdf)" />)
      fireEvent.click(screen.getByRole('link', { name: 'go' }))
      await waitFor(() => expect($previewTarget.get()?.path).toBe('/vault/target.md'))
    })

    it('honors the last link clicked before either read finishes', async () => {
      const first = Promise.withResolvers<void>()
      const last = Promise.withResolvers<void>()
      const read = vi.spyOn(client, 'hermesApi').mockImplementation(async request => {
        const url = new URL(request.path, 'https://example.test')
        await (url.searchParams.get('path')?.endsWith('.png') ? first : last).promise
        return { dataUrl: 'data:application/octet-stream;base64,AA==' }
      })
      render(<MarkdownPreview filePath="/vault/source.md" text="[first](a.md#cover.png) [last](b.md#cover.pdf)" />)
      fireEvent.click(screen.getByRole('link', { name: 'first' }))
      fireEvent.click(screen.getByRole('link', { name: 'last' }))
      await waitFor(() => expect(read).toHaveBeenCalledTimes(2))
      await act(async () => first.resolve())
      expect($previewTabs.get()).toHaveLength(0)
      await act(async () => last.resolve())
      expect($previewTarget.get()?.path).toBe('/vault/b.md#cover.pdf')
      expect($previewTabs.get()).toHaveLength(1)
    })

    it.each([
      ['png', 'image', true],
      ['png', 'image', false],
      ['pdf', 'pdf', true],
      ['pdf', 'pdf', false]
    ] as const)('opens target.md#cover.%s as %s (target.md present: %s)', async (ext, previewKind, hasNote) => {
      const name = `target.md#cover.${ext}`
      const path = `/vault/${name}`
      vi.spyOn(client, 'hermesApi').mockImplementation(async request => {
        const url = new URL(request.path, 'https://example.test')
        const file = url.searchParams.get('path')
        if (file === path && url.pathname === '/api/fs/read-data-url') {
          return { dataUrl: `data:${ext === 'png' ? 'image/png' : 'application/pdf'};base64,AA==` }
        }
        if (hasNote && file === '/vault/target.md') {
          return { path: file, text: '# Cover', byteSize: 7 }
        }
        throw new Error('File not found')
      })

      render(<MarkdownPreview filePath="/vault/source.md" text={`[go](${name})`} />)
      fireEvent.click(screen.getByRole('link', { name: 'go' }))
      await waitFor(() => expect($previewTabs.get()).toHaveLength(1))
      expect($previewTarget.get()).toMatchObject({ path, previewKind })
    })
  })

  it('does not navigate a scriptable link', () => {
    $previewTabs.set([])

    const { container } = render(<MarkdownPreview text={'[bad](javascript:alert(1))'} />)

    expect(container.querySelector('a[href^="javascript:"]')).toBeNull()
    expect($previewTabs.get()).toEqual([])
  })
})
