// @vitest-environment jsdom
import type { ILink, Terminal as TerminalType } from '@xterm/xterm'
import { Terminal } from '@xterm/xterm'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $previewTabs, closeRightRail } from '@/store/preview'

import { clearTerminalFileLinkCache, pathCandidates, registerTerminalFileLinks } from './file-links'

const FILES = new Set(['/repo/界.md', '/repo/src/app.ts', '/repo/README.md', '/repo/Notes.md', '/tmp/hello world.ts', '/other/a.ts'])
const DIRS = new Set(['/repo/src'])

beforeEach(() => {
  clearTerminalFileLinkCache()
  closeRightRail()
  Object.defineProperty(navigator, 'platform', { configurable: true, value: 'MacIntel' })
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      pathKind: vi.fn(async (raw: string, base?: string) => {
        const path = raw.startsWith('/') ? raw : `${base}/${raw.replace(/^\.\//, '')}`.replace(/\/$/, '')

        return FILES.has(path) ? { kind: 'file', path } : DIRS.has(path) ? { kind: 'directory', path } : null
      }),
      normalizePreviewTarget: vi.fn(async (path: string) => ({
        kind: 'file',
        label: path,
        path,
        previewKind: 'text',
        source: path,
        url: `file://${path}`
      })),
      openDir: vi.fn(),
      revealPath: vi.fn(async () => true)
    }
  })
})

async function terminalWith(
  text: string,
  {
    cols = 120,
    cwd = '/repo',
    isLocal = true,
    liveCwd
  }: { cols?: number; cwd?: string; isLocal?: boolean; liveCwd?: () => Promise<null | string> } = {}
) {
  const term = new Terminal({ allowProposedApi: true, cols, rows: 5 })
  const providers: Array<Parameters<TerminalType['registerLinkProvider']>[0]> = []
  const register = term.registerLinkProvider.bind(term)

  term.registerLinkProvider = provider => {
    providers.push(provider)

    return register(provider)
  }

  const links = registerTerminalFileLinks(term, { isLocal: () => isLocal, liveCwd })
  links.noteCwd(cwd)
  await new Promise<void>(resolve => term.write(`${text}\r\n`, resolve))

  const linksAt = (row: number) =>
    new Promise<ILink[]>(resolve => providers[0].provideLinks(row, found => resolve(found ?? [])))

  return { linksAt, noteCwd: links.noteCwd, term }
}

const linksIn = async (text: string, row = 1, options?: Parameters<typeof terminalWith>[1]) =>
  (await terminalWith(text, options)).linksAt(row)

describe('terminal file links', () => {
  it('links only exact existing paths, whole, on the cells they occupy', async () => {
    const line = '界 src/app.ts:12:3 see ./README.md, missing.ts v1.2.3 https://x.io/a.ts cat /tmp/hello\\ world.ts:2'
    const links = await linksIn(line)

    expect(links.map(link => link.text)).toEqual(['src/app.ts:12:3', './README.md', '/tmp/hello\\ world.ts:2'])
    // `界` takes two cells, so the first path starts on column 4, not 3.
    expect(links[0].range.start).toEqual({ x: 4, y: 1 })
    expect(links[2].range.end.x).toBe(line.length + 1)

    // A quoted path with a space is one lookup; `Notes.md` alone exists but is not offered.
    expect(await linksIn('modified: "docs/Release Notes.md"')).toEqual([])

    // Quotes are matched whole (apostrophes, commas inside), dot segments stay, a bare escaped name counts.
    const paths = (text: string) => pathCandidates(text).map(candidate => candidate.path)
    expect(paths(`"docs/Bob's Notes.md" "docs/a,b.md"`)).toEqual(["docs/Bob's Notes.md", 'docs/a,b.md'])
    expect(paths('cp "src/" "./dst/Release Notes.md"')).toEqual(['src/', './dst/Release Notes.md'])
    expect(paths('cd ./dir/.. && cat my\\ notes.md')).toEqual(['./dir/..', 'my notes.md'])
    expect(paths("open docs/Bob's.md, don't")).toEqual(["docs/Bob's.md"])
  })

  it('never offers a piece of a quoted run holding an escaped quote', async () => {
    // `Notes.md` exists, but it sits inside the quoted run, not after its end.
    expect(pathCandidates('cat "docs/a\\"b Notes.md"')).toEqual([])
    expect(await linksIn('cat "docs/a\\"b Notes.md"')).toEqual([])
  })

  it('links a path the terminal soft-wrapped across rows, from either row', async () => {
    // 20 columns: "see ./README.md" wraps after "./READ".
    const line = 'aaaaaaaaaaaaaa ./README.md'

    for (const row of [1, 2]) {
      const [link] = await linksIn(line, row, { cols: 20 })

      expect(link?.text).toBe('./README.md')
      expect(link?.range).toEqual({ end: { x: 6, y: 2 }, start: { x: 16, y: 1 } })
    }

    // `界` does not fit in column 20, so xterm wraps it and leaves that cell unwritten.
    const [wide] = await linksIn('aaaaaaaaaaaaaaaa ./界.md', 1, { cols: 20 })
    expect(wide?.text).toBe('./界.md')
  })

  it('resolves relative paths only on rows printed since the cwd last changed', async () => {
    // Printed in /repo, where there is no a.ts; /other has one.
    const { linksAt, noteCwd, term } = await terminalWith('./a.ts /repo/README.md')

    noteCwd('/other')
    await new Promise<void>(resolve => term.write('./a.ts\r\n', resolve))

    // The old row keeps its absolute path and never borrows the new directory.
    expect((await linksAt(1)).map(link => link.text)).toEqual(['/repo/README.md'])
    expect((await linksAt(2)).map(link => link.text)).toEqual(['./a.ts'])
  })

  it.each([
    ['Ctrl+L', '\r\n\r\n\r\n\r\n\r\n', '\x1b[H\x1b[2J'],
    ['a prompt redrawn from a row above', '', '\x1b[A\x1b[J'],
    ['a redraw starting right after the old path', '', '\x1b[3A\x1b[6C\x1b[J\r\n']
  ])('%s after a `cd` never lets an older row borrow the new directory', async (_name, gap, erase) => {
    // 5 rows: `./a.ts` printed in /repo stays above whatever is erased.
    const { linksAt, noteCwd, term } = await terminalWith(`./a.ts\r\n\r\n${gap}`)
    const write = (data: string) => new Promise<void>(resolve => term.write(data, resolve))

    noteCwd('/other')
    await write(erase)
    expect(await linksAt(1)).toEqual([])

    // Output after the erase still links.
    await write('./a.ts\r\n')
    const { baseY, cursorY } = term.buffer.active
    expect((await linksAt(baseY + cursorY)).map(link => link.text)).toEqual(['./a.ts'])
  })

  it('opens a relative link only while the shell is confirmed in its directory', async () => {
    const pathKind = vi.mocked(window.hermesDesktop.pathKind!)

    for (const [live, opens] of [['/other', false], [null, false], ['/repo', true]] as const) {
      closeRightRail()
      const liveCwd = vi.fn(async () => live)
      const { linksAt } = await terminalWith('./README.md', { liveCwd })
      const [link] = await linksAt(1)
      const lookups = pathKind.mock.calls.length

      link.activate(new MouseEvent('click', { metaKey: true }), link.text)
      await vi.waitFor(() => expect(liveCwd).toHaveBeenCalled())

      if (opens) {
        await vi.waitFor(() => expect($previewTabs.get().at(-1)?.target.path).toBe('/repo/README.md'))
      } else {
        // Moved (`cd /other` the throttled probe missed) or unconfirmed: no lookup, no preview.
        await new Promise(resolve => setTimeout(resolve, 20))
        expect(pathKind.mock.calls.length).toBe(lookups)
        expect($previewTabs.get()).toHaveLength(0)
      }
    }
  })

  it('opens a ⌘-clicked file in the preview and shows a folder; a bare click or an SSH shell opens nothing', async () => {
    const [file, folder] = await linksIn('modified:   src/app.ts src/')

    file.activate(new MouseEvent('click'), file.text)
    await Promise.resolve()
    expect($previewTabs.get()).toHaveLength(0)

    // Deleted since the hover: the click opens nothing rather than a near-name.
    FILES.delete('/repo/src/app.ts')
    file.activate(new MouseEvent('click', { metaKey: true }), file.text)
    await vi.waitFor(() => expect(window.hermesDesktop.pathKind).toHaveBeenLastCalledWith('src/app.ts', '/repo'))
    await new Promise(resolve => setTimeout(resolve, 20))
    expect($previewTabs.get()).toHaveLength(0)
    FILES.add('/repo/src/app.ts')

    file.activate(new MouseEvent('click', { metaKey: true }), file.text)
    await vi.waitFor(() => expect($previewTabs.get().at(-1)?.target.path).toBe('/repo/src/app.ts'))

    // The preview resolver answered for a different name (it trims and retries): nothing opens.
    const normalize = vi.mocked(window.hermesDesktop.normalizePreviewTarget)
    const exact = normalize.getMockImplementation()!
    normalize.mockImplementationOnce(async (raw, base) => ({ ...(await exact(raw, base))!, path: `${raw}x` }))
    const shown = $previewTabs.get().length
    file.activate(new MouseEvent('click', { metaKey: true }), file.text)
    await vi.waitFor(() => expect(normalize).toHaveBeenCalledTimes(2))
    await new Promise(resolve => setTimeout(resolve, 20))
    expect($previewTabs.get()).toHaveLength(shown)

    // The printed path now leads elsewhere (a symlink repointed after hover): the click follows it.
    const pathKind = vi.mocked(window.hermesDesktop.pathKind!)
    const hoverAnswer = pathKind.getMockImplementation()!
    pathKind.mockImplementation(async (raw, base) =>
      raw === 'src/app.ts' ? { kind: 'file', path: '/repo/next/app.ts' } : hoverAnswer(raw, base)
    )
    file.activate(new MouseEvent('click', { metaKey: true }), file.text)
    await vi.waitFor(() => expect($previewTabs.get().at(-1)?.target.path).toBe('/repo/next/app.ts'))
    pathKind.mockImplementation(hoverAnswer)

    folder.activate(new MouseEvent('click', { metaKey: true }), folder.text)
    await vi.waitFor(() => expect(window.hermesDesktop.revealPath).toHaveBeenCalledWith('/repo/src'))
    expect(window.hermesDesktop.openDir).not.toHaveBeenCalled()

    expect(await linksIn('modified:   src/app.ts', 1, { isLocal: false })).toEqual([])
  })
})
