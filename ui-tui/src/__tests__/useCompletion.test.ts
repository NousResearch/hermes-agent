import { completionToApplyOnSubmit } from '@hermes/shared/slash-input'
import { describe, expect, it, vi } from 'vitest'

import { setSlashCatalog } from '../app/slashCatalog.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { completionRequestForInput, offeredSlashCompletions, quoteContextCompletion } from '../hooks/useCompletion.js'

// What `complete.slash` (the classic CLI's completer) returns for `/`, trimmed, with the catalog's
// `slash_exec` for each registry name (tui_gateway/command_discovery.py).
const BACKEND = [
  'handoff',
  'worktree',
  'snapshot',
  'export',
  'import',
  'hatch',
  'palette',
  'discard',
  'tools',
  'clear',
  'status'
]
  .map(text => ({ display: `/${text}`, kind: 'command', text }))
  .concat([{ display: '/my-skill', kind: 'skill', text: 'my-skill' }])

const SLASH_EXEC: Record<string, boolean> = { status: true }

describe('offeredSlashCompletions', () => {
  it('offers only the /pet arguments Ink runs itself where the owner refuses /pet (no `hatch`)', () => {
    const args = ['toggle', 'list', 'scale', 'off', 'hatch'].map(text => ({ display: text, kind: 'command', text }))

    setSlashCatalog({ canon: {}, categories: [], commands: { '/pet': { slash_exec: false } }, pairs: [], skillCount: 0, sub: {} })

    try {
      expect(offeredSlashCompletions('/pet h', args.slice(4), true)).toEqual([])
      expect(offeredSlashCompletions('/pet ', args, true).map(i => i.text)).toEqual(['list'])
      // A standalone backend runs every /pet form in its slash worker.
      expect(offeredSlashCompletions('/pet ', args, false)).toHaveLength(args.length)
    } finally {
      setSlashCatalog(null)
    }
  })

  it('offers only what the TUI runs on the shared gateway: its own commands, owner-run ones, skills', () => {
    setSlashCatalog({
      canon: {},
      categories: [],
      commands: Object.fromEntries(
        BACKEND.filter(i => i.kind === 'command').map(i => [`/${i.text}`, { slash_exec: SLASH_EXEC[i.text] ?? false }])
      ),
      pairs: [],
      skillCount: 0,
      sub: {}
    })

    try {
      expect(offeredSlashCompletions('/', BACKEND, true).map(i => i.display)).toEqual([
        '/tools',
        '/clear',
        '/status',
        '/my-skill'
      ])
      // A standalone backend runs them in its slash worker: nothing is dropped.
      expect(offeredSlashCompletions('/', BACKEND, false)).toHaveLength(BACKEND.length)
      // Argument completions are not command names.
      expect(offeredSlashCompletions('/handoff ', BACKEND, true)).toHaveLength(BACKEND.length)
    } finally {
      setSlashCatalog(null)
    }
  })

  it("drops a retired name on any backend: the catalog's and Ink's own folded /details /density", () => {
    const items = ['battery', 'details', 'density', 'statusbar', 'verbose'].map(text => ({
      display: `/${text}`,
      kind: 'command',
      text: `/${text}`
    }))

    setSlashCatalog({
      canon: {},
      categories: [],
      commands: {},
      pairs: [],
      retired: { '/battery': '`/battery` is now `/statusbar battery`.' },
      skillCount: 0,
      sub: {}
    })

    try {
      for (const canonical of [true, false]) {
        expect(offeredSlashCompletions('/', items, canonical).map(i => i.display)).toEqual(['/statusbar', '/verbose'])
      }
    } finally {
      setSlashCatalog(null)
    }
  })
})

describe('completionRequestForInput', () => {
  it('routes real slash commands to slash completion', () => {
    expect(completionRequestForInput('/help')).toMatchObject({
      method: 'complete.slash',
      params: { text: '/help' },
      replaceFrom: 1
    })
  })

  it('does not route absolute paths through slash completion', () => {
    expect(
      completionRequestForInput('/home/d/Desktop/agenda/CrimsonRed/.hermes/plans/2026-05-04-HANDOFF-NEXT.md')
    ).toMatchObject({
      method: 'complete.path',
      params: { word: '/home/d/Desktop/agenda/CrimsonRed/.hermes/plans/2026-05-04-HANDOFF-NEXT.md' },
      replaceFrom: 0
    })
  })

  it('keeps path completion for trailing absolute path tokens', () => {
    expect(completionRequestForInput('read /home/d/Desktop/file.md')).toMatchObject({
      method: 'complete.path',
      params: { word: '/home/d/Desktop/file.md' },
      replaceFrom: 5
    })
  })

  it('leaves plain text alone', () => {
    expect(completionRequestForInput('hello there')).toBeNull()
  })

  // The shared gateway's own cwd is its daemon folder: the listing must name the session's.
  it('lists paths in the session folder, else the launch folder', () => {
    try {
      vi.stubEnv('HERMES_CWD', '/launch/dir')
      patchUiState({ info: { cwd: '/work/repo' } as never })
      expect(completionRequestForInput('read @file:sr')).toMatchObject({
        method: 'complete.path',
        params: { word: '@file:sr', cwd: '/work/repo' }
      })
      resetUiState()
      expect(completionRequestForInput('./sr')).toMatchObject({ params: { word: './sr', cwd: '/launch/dir' } })
    } finally {
      resetUiState()
      vi.unstubAllEnvs()
    }
  })

  it('names the asking session, whose folder the shared gateway lists', () => {
    try {
      patchUiState({ sid: 'sess-1' })
      expect(completionRequestForInput('read @file:sr')).toMatchObject({
        method: 'complete.path',
        params: { word: '@file:sr', session_id: 'sess-1' }
      })
      resetUiState()
      expect(completionRequestForInput('./sr')?.params).not.toHaveProperty('session_id')
    } finally {
      resetUiState()
      vi.unstubAllEnvs()
    }
  })
})

describe('quoteContextCompletion', () => {
  it('quotes @file:/@folder: values that would not parse back whole', () => {
    expect(quoteContextCompletion('@file:report (final).txt')).toBe('@file:`report (final).txt`')
    expect(quoteContextCompletion('@folder:my docs/')).toBe('@folder:`my docs/`')
    expect(quoteContextCompletion('@file:notes.')).toBe('@file:`notes.`')
    expect(quoteContextCompletion('@file:notes?')).toBe('@file:`notes?`')
    expect(quoteContextCompletion('@file:foo:10')).toBe('@file:`foo:10`')
    expect(quoteContextCompletion('@file:foo:10-20')).toBe('@file:`foo:10-20`')
    expect(quoteContextCompletion('@file:a)')).toBe('@file:`a)`')
  })

  it('keeps no-space paren, bracket, and apostrophe paths unquoted so typing on keeps browsing', () => {
    expect(quoteContextCompletion('@folder:app/(auth)/')).toBe('@folder:app/(auth)/')
    expect(quoteContextCompletion('@folder:apps/docs/src/app/docs/[lang]/')).toBe(
      '@folder:apps/docs/src/app/docs/[lang]/'
    )
    expect(quoteContextCompletion('@file:app/[id]/edit/page.tsx')).toBe('@file:app/[id]/edit/page.tsx')
    expect(quoteContextCompletion("@file:it's.txt")).toBe("@file:it's.txt")
  })

  it('falls back through quote delimiters when the value contains backticks or double quotes', () => {
    expect(quoteContextCompletion('@file:weird `name` (1).md')).toBe('@file:"weird `name` (1).md"')
    expect(quoteContextCompletion('@file:a `b` "c".md')).toBe("@file:'a `b` \"c\".md'")
    expect(quoteContextCompletion('@folder:`weird`/')).toBe('@folder:"`weird`/"')
  })

  it('leaves plain refs, empty starters, profiles, plugins, slash commands, and bare paths unchanged', () => {
    expect(quoteContextCompletion('@file:src/main.ts')).toBe('@file:src/main.ts')
    expect(quoteContextCompletion('@folder:src/')).toBe('@folder:src/')
    expect(quoteContextCompletion('@file:')).toBe('@file:')
    expect(quoteContextCompletion('@folder:')).toBe('@folder:')
    expect(quoteContextCompletion('@diff')).toBe('@diff')
    expect(quoteContextCompletion('@hermes')).toBe('@hermes')
    expect(quoteContextCompletion('@plugin:my item')).toBe('@plugin:my item')
    expect(quoteContextCompletion('/exit')).toBe('/exit')
    expect(quoteContextCompletion('src/my file.ts')).toBe('src/my file.ts')
  })

  it('lets Enter submit when the highlighted row already equals the quoted input', () => {
    const quoted = quoteContextCompletion('@file:report (final).txt')

    expect(completionToApplyOnSubmit(quoted, quoted, 0)).toBeNull()
    expect(completionToApplyOnSubmit('@file:re', quoted, 0)).toBe('@file:`report (final).txt`')
  })
})
