import { afterEach, describe, expect, it, vi } from 'vitest'

import { setSlashCatalog } from '../app/slashCatalog.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { completionRequestForInput, localizeCompletionItems, offeredSlashCompletions } from '../hooks/useCompletion.js'
import { resetLocale } from '../i18n/runtime.js'

import { activateZh } from './localeFixture.js'

afterEach(resetLocale)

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

describe('localized completion metadata', () => {
  it('uses stable presentation keys while preserving English wire fallbacks', () => {
    const item = {
      text: '@file:',
      display: '@file:',
      meta: 'attach file',
      meta_key: 'completion.attachFile'
    }

    activateZh()
    expect(localizeCompletionItems([item])[0]).toMatchObject({ text: '@file:', display: '@file:', meta: '附加文件' })
    resetLocale()
    expect(localizeCompletionItems([item])[0]).toMatchObject({ text: '@file:', display: '@file:', meta: 'attach file' })
  })

  it('interpolates dynamic argument metadata', () => {
    const item = {
      text: 'expanded',
      display: 'expanded',
      meta: 'set thinking',
      meta_key: 'completion.setSection',
      meta_vars: { section: 'thinking' }
    }

    activateZh()
    expect(localizeCompletionItems([item])[0]?.meta).toBe('设置 thinking')
  })
})

it('keeps the gateway description for a newer completion key the client does not know', () => {
  const item = {
    text: 'new-option',
    meta: 'New gateway option',
    meta_key: 'completion.futureOption'
  }

  expect(localizeCompletionItems([item])[0].meta).toBe('New gateway option')
})
