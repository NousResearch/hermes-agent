// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { $projectTree } from '@/store/projects'
import { $cronSessions, $messagingSessions, $sessions, $unlistedSessionOwnerRows } from '@/store/session'
import { setPortalPreferred } from '@/store/shell-variant'
import type { SessionInfo } from '@/types/hermes'

import { tileAwaitsTitle, tileStoredRow, tileTitle } from './session-tile'
import { listTileSessionRow } from './session-tile-actions'

const STORED = 'tg-chat-1'
const TITLE = 'Debug the office sensor'

function row(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    cwd: null,
    ended_at: null,
    id: STORED,
    input_tokens: 0,
    is_active: true,
    last_active: 1,
    message_count: 466,
    model: null,
    output_tokens: 0,
    parent_session_id: null,
    preview: null,
    source: 'telegram',
    started_at: 1,
    title: TITLE,
    tool_call_count: 0,
    ...overrides
  }
}

/** A tab for a gateway conversation used to read "New session" forever.
 *  The sidebar fetch splits its rows into three source-scoped slices, and
 *  recents EXCLUDES every messaging/cron source — so a telegram tab's row is
 *  only ever in `$messagingSessions`. `tileStoredRow` searched recents alone,
 *  missed it, and `tileTitle` fell through to NEW_SESSION_TITLE. No amount of
 *  activity could fix it: the row is never eligible for recents. */
describe('tileStoredRow resolves across every sidebar slice', () => {
  afterEach(() => {
    $sessions.set([])
    $cronSessions.set([])
    $messagingSessions.set([])
    $unlistedSessionOwnerRows.set([])
    $projectTree.set([])
    setPortalPreferred(false)
  })

  it('resolves a local recents row', () => {
    $sessions.set([row({ source: 'desktop' })])

    expect(tileStoredRow(STORED)?.title).toBe(TITLE)
  })

  it('resolves a telegram row listed only in the messaging slice', () => {
    $messagingSessions.set([row()])

    expect(tileStoredRow(STORED)?.title).toBe(TITLE)
  })

  it.each(['/new', '/new Quarterly planning', '/RESET', '/clear'])(
    'keeps the old tab title when %s opens a different chat',
    preview => {
      // A project chat outside the recents page has a title but no $sessions row.
      const chat = row({ source: 'desktop', title_source: 'llm' })
      $projectTree.set([
        { id: 'p', label: 'Project', path: '/work', repos: [], sessionCount: 1, previewSessions: [chat] }
      ])
      expect(tileTitle(STORED)).toBe(TITLE)

      listTileSessionRow({ preview, runtimeId: 'rt', sessions: $sessions.get(), storedSessionId: STORED })

      expect(tileTitle(STORED)).toBe(TITLE)
      expect($sessions.get()).toEqual([])
    }
  )

  it('resolves a cron row listed only in the cron slice', () => {
    $cronSessions.set([row({ source: 'cron', title: 'nightly-report' })])

    expect(tileStoredRow(STORED)?.title).toBe('nightly-report')
  })

  it('matches a messaging row across compression by lineage root', () => {
    $messagingSessions.set([row({ _lineage_root_id: STORED, id: 'tg-chat-1-compressed-2' })])

    expect(tileStoredRow(STORED)?.title).toBe(TITLE)
  })

  it('still misses an id no slice holds, so the placeholder path survives', () => {
    $messagingSessions.set([row({ id: 'someone-else' })])

    expect(tileStoredRow(STORED)).toBeUndefined()
  })

  it('names an unlisted tab from the Portal draft copy, not the classic placeholder', () => {
    setPortalPreferred(true)

    expect(tileTitle('no-row-yet')).toBe('Untitled chat')
  })

  it('keeps a hidden unlisted Bot Chat tile named by its real title', () => {
    const hidden = row({ hidden: true })
    $unlistedSessionOwnerRows.set([hidden])

    expect(tileAwaitsTitle(hidden)).toBe(false)
    expect(tileTitle(STORED)).toBe(TITLE)
  })

  it('still treats a blank unlisted stub as an unsent draft', () => {
    const stub = row({ title: null })
    $unlistedSessionOwnerRows.set([stub])

    expect(tileAwaitsTitle(stub)).toBe(true)
  })
})
