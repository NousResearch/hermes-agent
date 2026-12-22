// @vitest-environment jsdom
import { beforeEach, expect, it, vi } from 'vitest'

vi.mock('@/i18n/runtime', () => ({
  translateNow: (key: string) => key
}))
vi.mock('@/lib/desktop-fs', () => ({
  selectDesktopPaths: vi.fn(async () => [] as string[])
}))

const STORAGE_KEY = 'hermes.desktop.projectSources.v1'
const OWNER_A = { connectionId: 'local', profile: 'default' }
const OWNER_B = { connectionId: 'other', profile: 'default' }

beforeEach(() => {
  vi.resetModules()
  localStorage.clear()
})

async function load() {
  return import('./project-sources')
}

it('accepts text files, Word and Excel documents, and links', async () => {
  const { formatProjectSourcesIndex, projectSourcesFor, setProjectSources } = await load()

  setProjectSources('proj-alpha', [
    { kind: 'file', path: '/work/notes.md' },
    { kind: 'file', path: '/work/readme.txt' },
    { kind: 'file', path: '/work/data.csv' },
    { kind: 'file', path: '/work/config.json' },
    { kind: 'file', path: '/work/spec.docx' },
    { kind: 'file', path: '/work/estimates.xlsx' },
    { kind: 'link', url: 'https://github.com/org/repo' },
    { kind: 'link', url: 'https://drive.google.com/file/d/abc/view' }
  ])

  const sources = projectSourcesFor('proj-alpha')
  expect(sources).toEqual([
    { kind: 'file', path: '/work/notes.md' },
    { kind: 'file', path: '/work/readme.txt' },
    { kind: 'file', path: '/work/data.csv' },
    { kind: 'file', path: '/work/config.json' },
    { kind: 'file', path: '/work/spec.docx' },
    { kind: 'file', path: '/work/estimates.xlsx' },
    { kind: 'link', url: 'https://github.com/org/repo' },
    { kind: 'link', url: 'https://drive.google.com/file/d/abc/view' }
  ])

  const index = formatProjectSourcesIndex(sources)
  expect(index).toContain('/work/spec.docx')
  expect(index).toContain('/work/estimates.xlsx')
})

it('dedupes and drops invalid, credential-bearing or malformed records', async () => {
  const { projectSourcesFor, setProjectSources } = await load()

  setProjectSources('proj-alpha', [
    { kind: 'file', path: '/work/a.md' },
    { kind: 'file', path: '/work/a.md' },
    { kind: 'link', url: 'https://user:***@github.com/org/repo' },
    { kind: 'link', url: 'ftp://example.com/file' },
    { kind: 'link', url: 'javascript:alert(1)' },
    { kind: 'file', path: '   ' },
    // @ts-expect-error Corrupt stored data can contain a null entry.
    null,
    // @ts-expect-error Corrupt stored data can contain a string entry.
    'not-a-source'
  ])

  expect(projectSourcesFor('proj-alpha')).toEqual([{ kind: 'file', path: '/work/a.md' }])
})

it('normalizes ordinary http(s) links and refuses credentials or other schemes', async () => {
  const { normalizeProjectLinkUrl } = await load()

  expect(normalizeProjectLinkUrl('https://github.com/org/repo')).toBe('https://github.com/org/repo')
  expect(normalizeProjectLinkUrl('https://drive.google.com/file/d/abc/view')).toBe('https://drive.google.com/file/d/abc/view')
  expect(normalizeProjectLinkUrl(' http://example.com/x ')).toBe('http://example.com/x')
  expect(normalizeProjectLinkUrl('https://user:***@example.com')).toBe(null)
  expect(normalizeProjectLinkUrl('ftp://example.com')).toBe(null)
  expect(normalizeProjectLinkUrl('javascript:alert(1)')).toBe(null)
  expect(normalizeProjectLinkUrl('not a url')).toBe(null)
  expect(normalizeProjectLinkUrl('')).toBe(null)
})

it('removes individual sources and clears the record when the list empties', async () => {
  const { projectSourcesFor, setProjectSources } = await load()

  setProjectSources('proj-alpha', [
    { kind: 'file', path: '/work/a.md' },
    { kind: 'file', path: '/work/b.md' },
    { kind: 'link', url: 'https://github.com/org/repo' }
  ])

  // Individual removal: the dialog rebuilds the draft without the dropped row.
  setProjectSources('proj-alpha', [{ kind: 'file', path: '/work/a.md' }])
  expect(projectSourcesFor('proj-alpha')).toEqual([{ kind: 'file', path: '/work/a.md' }])

  // Clearing is a valid save: the project's record leaves the store entirely.
  setProjectSources('proj-alpha', [])
  expect(projectSourcesFor('proj-alpha')).toEqual([])
  expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}')).toEqual({})
})

it('persists across an app restart and repairs corrupt storage', async () => {
  const first = await load()
  first.setProjectSources('proj-alpha', [{ kind: 'file', path: '/work/a.md' }], OWNER_A)
  first.setProjectSources('proj-alpha', [{ kind: 'link', url: 'https://github.com/org/repo' }])

  vi.resetModules()
  const restored = await load()
  expect(restored.projectSourcesFor('proj-alpha', OWNER_A)).toEqual([{ kind: 'file', path: '/work/a.md' }])
  expect(restored.projectSourcesFor('proj-alpha')).toEqual([{ kind: 'link', url: 'https://github.com/org/repo' }])

  localStorage.setItem(
    STORAGE_KEY,
    '{"proj-alpha":[{"kind":"file","path":"/work/a.md"},{"kind":"bogus"}],"x":5}'
  )
  vi.resetModules()
  const repaired = await load()
  expect(repaired.projectSourcesFor('proj-alpha')).toEqual([{ kind: 'file', path: '/work/a.md' }])
  expect(repaired.projectSourcesFor('x')).toEqual([])
})

it('keeps source lists isolated per agent owner and per project', async () => {
  const { projectSourcesFor, setProjectSources } = await load()

  // The same backend project id under two owners: each keeps its own list.
  setProjectSources('shared-id', [{ kind: 'file', path: '/work/owner-a.md' }], OWNER_A)
  setProjectSources('shared-id', [{ kind: 'file', path: '/work/owner-b.md' }], OWNER_B)
  // The classic (owner-less) record of the same id stays separate.
  setProjectSources('shared-id', [{ kind: 'file', path: '/work/classic.md' }])

  expect(projectSourcesFor('shared-id', OWNER_A)).toEqual([{ kind: 'file', path: '/work/owner-a.md' }])
  expect(projectSourcesFor('shared-id', OWNER_B)).toEqual([{ kind: 'file', path: '/work/owner-b.md' }])
  expect(projectSourcesFor('shared-id')).toEqual([{ kind: 'file', path: '/work/classic.md' }])
  // A different profile of the same connection is another owner.
  expect(projectSourcesFor('shared-id', { connectionId: 'local', profile: 'work' })).toEqual([])
  // Another project of the same owner sees nothing.
  expect(projectSourcesFor('other-id', OWNER_A)).toEqual([])
})

it('formats a compact index, bounds the entry count and the block size', async () => {
  const { PROJECT_SOURCES_MAX_ENTRIES, formatProjectSourcesIndex } = await load()

  expect(formatProjectSourcesIndex([])).toBe('')

  const index = formatProjectSourcesIndex([
    { kind: 'file', path: '/work/a.md' },
    { kind: 'link', url: 'https://github.com/org/repo' }
  ])
  expect(index).toContain('<project-sources>')
  expect(index).toContain('- file: /work/a.md')
  expect(index).toContain('- link: https://github.com/org/repo')
  expect(index.endsWith('</project-sources>')).toBe(true)

  const many = Array.from(
    { length: PROJECT_SOURCES_MAX_ENTRIES + 8 },
    (_, i) => ({ kind: 'file' as const, path: `/work/f${i}.md` })
  )
  const capped = formatProjectSourcesIndex(many)
  expect(capped).toContain('… and 8 more')
  expect(capped.match(/^- file:/gm)).toHaveLength(PROJECT_SOURCES_MAX_ENTRIES)

  const long = formatProjectSourcesIndex([{ kind: 'file', path: `/work/${'x'.repeat(3000)}.md` }])
  expect(long).toContain('…[truncated]')
})

it('derives display labels from the record, never stores them', async () => {
  const { projectSourceLabel } = await load()

  expect(projectSourceLabel({ kind: 'file', path: '/work/notes.md' })).toBe('notes.md')
  expect(projectSourceLabel({ kind: 'file', path: 'C:\\work\\notes.md' })).toBe('notes.md')
  expect(projectSourceLabel({ kind: 'file', path: '/work/' })).toBe('work')
  expect(projectSourceLabel({ kind: 'link', url: 'https://github.com/org/repo' })).toBe('github.com/org/repo')
  expect(projectSourceLabel({ kind: 'link', url: 'https://drive.google.com/' })).toBe('drive.google.com')
})

it('picks source files through the shared multi-select dialog', async () => {
  const { pickProjectSourceFiles } = await load()
  const { selectDesktopPaths } = await import('@/lib/desktop-fs')

  vi.mocked(selectDesktopPaths).mockResolvedValueOnce(['/work/a.md', '/work/b.csv'])

  expect(await pickProjectSourceFiles()).toEqual(['/work/a.md', '/work/b.csv'])
  expect(selectDesktopPaths).toHaveBeenCalledWith(expect.objectContaining({ multiple: true }))
})