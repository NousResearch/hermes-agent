import { cleanup, render, screen, waitFor } from '@testing-library/react'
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

  it('routes workspace-relative file links (including #fragment) to preview while keeping anchors and web links', async () => {
    const { container } = render(
      <MarkdownTextContent
        isRunning={false}
        text={
          '[frag](#section-2) and [rel](docs/guide.md) and [project TODO list](docs/project-status.md#todo) and [site](https://example.com)'
        }
      />
    )

    await screen.findByText('guide.md')
    await screen.findByText('project-status.md')
    expect(screen.getAllByRole('button', { name: 'Open preview' })).toHaveLength(2)
    expect(container.textContent).not.toContain('[blocked]')

    const anchors = screen.getAllByRole('link').map(link => link.getAttribute('href'))
    expect(anchors).toEqual(['#section-2', 'https://example.com/'])
  })

  it('passes fragment-stripped relative paths to normalizePreviewTarget for cwd resolution', async () => {
    const previousDesktop = window.hermesDesktop
    const normalizePreviewTarget = vi.fn(async (target: string) => ({
      kind: 'file' as const,
      label: target.split('/').pop() ?? target,
      path: `/workspace/${target}`,
      previewKind: 'text' as const,
      source: target,
      url: `file:///workspace/${target}`
    }))

    window.hermesDesktop = { normalizePreviewTarget } as never

    try {
      render(
        <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $cwd: atom('/workspace/project') }}>
          <MarkdownTextContent
            isRunning={false}
            text={'Added items to [project TODO list](docs/project-status.md#todo) and [notes](~/notes.md#intro).'}
          />
        </SessionViewProvider>
      )

      await screen.findByText('project-status.md')
      await screen.findByText('notes.md')
      await waitFor(() => {
        expect(normalizePreviewTarget).toHaveBeenCalledWith('docs/project-status.md', '/workspace/project')
        expect(normalizePreviewTarget).toHaveBeenCalledWith('~/notes.md', '/workspace/project')
      })
    } finally {
      window.hermesDesktop = previousDesktop
    }
  })

  it('renders unrewritten non-file relative, protocol-relative, and dangerous-scheme links as inert text without literal [blocked]', () => {
    const previousDesktop = window.hermesDesktop
    const normalizePreviewTarget = vi.fn()
    window.hermesDesktop = { normalizePreviewTarget } as never

    try {
      const { container } = render(
        <MarkdownTextContent
          isRunning={false}
          text={
            'See [plans](pricing), [release](release.v2), [overview](docs/getting-started), [dot](./docs/getting-started), [up](../getting-started), [cdn](//cdn.example.com/a.js), [unc](//server/share/a.md), [mixed](/\\server/share/a.md), [js](javascript:alert(1)), [data](data:text/html,<script>alert(1)</script>), [vbs](vbscript:msgbox(1)), and <a href="javascript:alert(1)">raw</a>.'
          }
        />
      )

      expect(screen.queryByRole('button', { name: 'Open preview' })).toBeNull()
      expect(screen.queryByRole('link')).toBeNull()
      expect(container.querySelector('a')).toBeNull()
      expect(normalizePreviewTarget).not.toHaveBeenCalled()
      for (const label of ['plans', 'release', 'overview', 'dot', 'up', 'cdn', 'unc', 'mixed', 'js', 'raw']) {
        expect(container.textContent).toContain(label)
      }
      expect(container.textContent).not.toContain('[blocked]')
    } finally {
      window.hermesDesktop = previousDesktop
    }
  })

  it('routes inline-code labels, titled links, nested brackets, balanced parens, angle destinations, and same-block references', async () => {
    render(
      <MarkdownTextContent
        isRunning={false}
        text={[
          'Edit [`src/app.tsx`](src/app.tsx#L10), [`code`](<My Docs/code.ts>), [guide](docs/guide.md "Guide"), [see [notes]](docs/notes.md), (see [final](docs/report_(final).md)), and [spaced](<My Docs/spaced.md#sec>).',
          '',
          '> [ref]: docs/draft.md#todo',
          '>',
          '> Review [draft][ref].'
        ].join('\n')}
      />
    )

    await screen.findByText('app.tsx')
    await screen.findByText('code.ts')
    await screen.findByText('guide.md')
    await screen.findByText('notes.md')
    await screen.findByText('report_(final).md')
    await screen.findByText('spaced.md')
    await screen.findByText('draft.md')
    expect(screen.getAllByRole('button', { name: 'Open preview' })).toHaveLength(7)
  })

  it('rejects host-like paths, remote file://, UNC, dot-segment bypasses, and obfuscated HTML links without auto-statting', async () => {
    const previousDesktop = window.hermesDesktop
    const normalizePreviewTarget = vi.fn()
    window.hermesDesktop = { normalizePreviewTarget } as never

    try {
      const { container } = render(
        <MarkdownTextContent
          isRunning={false}
          text={`${String.raw`Check [host](example.com/guide.md), [gh](github.com/org/repo/README.md), [remote](file://evil/share/a.md), [local](file://localhost/tmp/a.md), [quad](file:////evil/share/a.md), [unc](\\\\evil\\share\\a.md), [crafted](#preview/%5C%5Cevil%5Cshare%5Ca.md), <a href="\\evil\share\a.md">rawunc</a>, <a href="/&#9;/evil.com/x">tab</a>, <a href="&#160;//evil.com/x">nbsp</a>, <a href="/.//evil.com/x">dotseg</a>, <a href="/%2e//evil.com/x">encdot</a>, <a href="/x/..//evil.com/a">updot</a>, <a href="/..//evil.com/y">rootup</a>, `}[zwsp](\u200b//evil.com/a.md), and <a href="file://evil/share/a.md">rawfile</a>.`}
        />
      )

      expect(screen.queryByRole('button', { name: 'Open preview' })).toBeNull()
      expect(container.querySelector('a')).toBeNull()
      expect(normalizePreviewTarget).not.toHaveBeenCalled()
      for (const label of [
        'host',
        'gh',
        'remote',
        'local',
        'quad',
        'unc',
        'crafted',
        'rawunc',
        'tab',
        'nbsp',
        'dotseg',
        'encdot',
        'updot',
        'rootup',
        'zwsp',
        'rawfile'
      ]) {
        expect(container.textContent).toContain(label)
      }
      expect(container.textContent).not.toContain('[blocked]')
    } finally {
      window.hermesDesktop = previousDesktop
    }
  })

  it('preserves trailing prose after non-link or paragraph-interrupting angle tags like <script>', () => {
    const { container } = render(
      <MarkdownTextContent
        isRunning={false}
        text={[
          'Oops ](<script>) hidden one two',
          '',
          String.raw`See [foo \](<script>) visible`,
          '',
          'Para line',
          '[a]: <script>',
          'trailing prose'
        ].join('\n')}
      />
    )

    expect(container.querySelector('script')).toBeNull()
    expect(container.querySelector('a')).toBeNull()
    expect(container.textContent).toContain('hidden one two')
    expect(container.textContent).toContain('visible')
    expect(container.textContent).toContain('trailing prose')
  })

  it('keeps relative file links and crafted #preview/ targets inert in sessionless MessageTextContent and previewOnly mode', async () => {
    const previousDesktop = window.hermesDesktop
    const normalizePreviewTarget = vi.fn(async (target: string) => ({
      kind: 'file' as const,
      path: target,
      url: `file://${target}`
    }))
    window.hermesDesktop = { normalizePreviewTarget } as never

    try {
      const { container, rerender } = render(
        <MessageTextContent
          text={
            'See [rel](docs/guide.md), [crafted](#preview/docs%2Fguide.md), [abs](/home/user/report.md), and [site](https://example.com).'
          }
        />
      )

      await screen.findByText('report.md')
      expect(screen.getAllByRole('button', { name: 'Open preview' })).toHaveLength(1)
      expect(screen.queryByText('guide.md')).toBeNull()
      expect(container.textContent).toContain('rel')
      expect(container.textContent).toContain('crafted')
      expect(container.textContent).not.toContain('[blocked]')
      expect(normalizePreviewTarget).not.toHaveBeenCalledWith('docs/guide.md', expect.anything())

      normalizePreviewTarget.mockClear()
      rerender(
        <MessageTextContent
          media={false}
          previewOnly
          text={
            'See [rel](docs/guide.md), [abs](/home/user/report.md), [file](file:///srv/notes.md), and [site](https://example.com).'
          }
        />
      )

      expect(screen.queryByRole('button', { name: 'Open preview' })).toBeNull()
      expect(normalizePreviewTarget).not.toHaveBeenCalled()
      expect(container.textContent).not.toContain('[blocked]')
      const links = screen.getAllByRole('link').map(link => link.getAttribute('href'))
      expect(links).toEqual(['https://example.com/'])
    } finally {
      window.hermesDesktop = previousDesktop
    }
  })

  // A `MEDIA:` tag is the other door into the preview pipeline. Without an
  // owning session there is no cwd to resolve a relative path against, so it
  // must stay as inert as a relative link does (#166225).
  it('keeps relative MEDIA: paths inert in sessionless MessageTextContent while absolute ones still preview', async () => {
    const previousDesktop = window.hermesDesktop
    const normalizePreviewTarget = vi.fn(async (target: string) => ({
      kind: 'file' as const,
      path: target,
      url: `file://${target}`
    }))
    window.hermesDesktop = { normalizePreviewTarget } as never

    try {
      const { container } = render(
        <MessageTextContent
          text={
            'MEDIA:docs/guide.md\n\nMEDIA:out/chart.png\n\n[crafted](#media:notes%2Ftodo.md)\n\n' +
            // Drive-relative and colon-in-name paths look like a URI scheme but still need a cwd.
            '[drive](#media:C%3Adocs%5Cdrive.md)\n\n[colon](#media:notes%3Av1%2Fcolon.md)\n\n[blank](#media:%20)\n\n' +
            // A lone leading backslash, an unknown scheme and a data: URI are not locations either.
            '[bslash](#media:%5Cdocs%5Cbslash.md)\n\n[scheme](#media:notes%3A%2F%2Fv1%2Fscheme.md)\n\n' +
            '[datauri](#media:data%3Atext%2Fplain%2Cdatauri.md)\n\n' +
            // Malformed file: forms and a dot-segment backslash path are not locations, and a remote
            // share has no session to open it through.
            '[frel](#media:file%3Adocs%2Ffrel.md)\n\n[dotseg](#media:%5C.%5C%5Cdocs%5Cdotseg.md)\n\n' +
            '[furl](#media:file%3A%2F%2F%2FC%3Adocs%2Ffurl.md)\n\n[fimg](#media:file%3A%2F%2F%2FC%3Adocs%2Ffimg.png)\n\n' +
            '[unc](#media:%5C%5Cnas%5Cshare%5Cunc.md)\n\n' +
            // The image loader does not know `~\`, a NUL is never a path, and an empty or
            // undecodable target names nothing.
            '[winhome](#media:~%5CPictures%5Cwinhome.png)\n\n[nul](#media:file%3A%2F%2F%2Ftmp%2F%2500.png)\n\n' +
            '[empty](#media:)\n\n[badenc](#media:%E0%A4%A)\n\n' +
            // The loaders do not trim, so a padded path is not the path that was validated; a
            // file: URL is held to the same dot-segment rule as the bare path it converts to.
            '[lead](#media:%20%2Ftmp%2Flead.png)\n\n[trail](#media:%2Ftmp%2Ftrail.png%20)\n\n' +
            '[dotfile](#media:file%3A%2F%2F%2F.%255c%255cevil%2Fshare%2Fdotfile.png)\n\n' +
            '[win](#media:C%3A%5Cdocs%5Cabsolute.md)\n\nMEDIA:/home/user/report.md'
          }
        />
      )

      await screen.findByText('report.md')
      expect(screen.getAllByRole('button', { name: 'Open preview' })).toHaveLength(2)

      for (const name of ['drive.md', 'colon.md', 'bslash.md', 'scheme.md', 'datauri.md', 'frel.md', 'furl.md']) {
        expect(screen.queryByText(name), name).toBeNull()
      }

      expect(container.querySelector('[data-slot="aui_markdown-image"]')).toBeNull()
      expect(container.querySelector('img')).toBeNull()

      const inertLabels = [
        'guide.md',
        'chart.png',
        'crafted',
        'blank',
        'drive',
        'colon',
        'bslash',
        'scheme',
        'datauri',
        'frel',
        'dotseg',
        'furl',
        'fimg',
        'unc',
        'winhome',
        'nul',
        'empty',
        'badenc',
        'lead',
        'trail',
        'dotfile'
      ]

      for (const label of inertLabels) {
        expect(container.textContent, label).toContain(label)
      }

      const probed = normalizePreviewTarget.mock.calls.map(([target]) => target)
      expect(probed.length).toBeGreaterThan(0)
      expect(probed.filter(target => !/^(?:\/|C:\\)/.test(target))).toEqual([])

      // Inert means no action of any kind, not merely no preview card.
      const actions = [...screen.queryAllByRole('button'), ...screen.queryAllByRole('link')]
      const inertNames = new RegExp([...inertLabels, 'todo.md'].map(label => label.replace('.', '\\.')).join('|'))
      expect(actions.map(action => action.textContent ?? '').filter(text => inertNames.test(text))).toEqual([])
    } finally {
      window.hermesDesktop = previousDesktop
    }
  })

  it('still previews a relative MEDIA: document inside an owning session view', async () => {
    const previousDesktop = window.hermesDesktop
    const normalizePreviewTarget = vi.fn(async (target: string) => ({
      kind: 'file' as const,
      path: target,
      url: `file://${target}`
    }))
    window.hermesDesktop = { normalizePreviewTarget } as never

    try {
      render(
        <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $cwd: atom('/workspace/project') }}>
          <MarkdownTextContent isRunning={false} text={'[guide.md](#media:docs%2Fguide.md)'} />
        </SessionViewProvider>
      )

      await screen.findByText('guide.md')
      expect(screen.getAllByRole('button', { name: 'Open preview' })).toHaveLength(1)
    } finally {
      window.hermesDesktop = previousDesktop
    }
  })

  it('blocks nested dot-segment, crafted preview, bidi/invisible, template, and empty-first-definition links', () => {
    const previousDesktop = window.hermesDesktop
    const normalizePreviewTarget = vi.fn()
    window.hermesDesktop = { normalizePreviewTarget } as never

    try {
      const { container } = render(
        <MarkdownTextContent
          isRunning={false}
          text={[
            'Check [nested](/docs/..//archive/guide.md), [crafted-dot](#preview/%2Fdocs%2F..%2F%2Farchive%2Fguide.md), [crafted-file](#preview/file%3A%2F%2Fevil%2Fshare%2Fa.md), [bidi](\u202e//evil.com/a.md), [bom](\ufeff//evil.com/a.md), [lri](\u2066docs/guide.md), [tmpl](<template>) trailing template prose.',
            '',
            '[empty]: <>',
            '[empty]: docs/guide.md',
            '',
            'See [draft][empty].'
          ].join('\n')}
        />
      )

      expect(screen.queryByRole('button', { name: 'Open preview' })).toBeNull()
      expect(container.querySelector('a')).toBeNull()
      expect(container.querySelector('template')).toBeNull()
      expect(normalizePreviewTarget).not.toHaveBeenCalled()
      for (const label of [
        'nested',
        'crafted-dot',
        'crafted-file',
        'bidi',
        'bom',
        'lri',
        'trailing template prose',
        'draft'
      ]) {
        expect(container.textContent).toContain(label)
      }
      expect(container.textContent).not.toContain('[blocked]')
    } finally {
      window.hermesDesktop = previousDesktop
    }
  })

  it('routes multiline-titled inline angle links and blockquoted angle reference definitions', async () => {
    render(
      <MarkdownTextContent
        isRunning={false}
        text={[
          'See [multiline](<My Docs/multiline.md>\n  "Multiline Title").',
          '',
          '> [qref]: <My Docs/quoted.md>',
          '>',
          '> Review [quoted][qref].'
        ].join('\n')}
      />
    )

    await screen.findByText('multiline.md')
    await screen.findByText('quoted.md')
    expect(screen.getAllByRole('button', { name: 'Open preview' })).toHaveLength(2)
  })
})
