import { describe, expect, it } from 'vitest'

import type { SessionInfo } from '@/hermes'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { type FolderMatchProject, matchActiveFolderPortalProject } from '@/store/portal-project-folder-match'
import { backendProjectOwnerMapForAgent } from '@/store/portal-project-owner-map'
import type { PortalProjectBackendSessions } from '@/store/portal-projects'
import { findLiveSessionByIdentity } from '@/store/portal-projects-carried'

// The indexes behind the sidebar's project resolution answer exactly what the scans they replaced
// answered. Each `scan*` below is that former linear definition.

function mulberry(seed: number) {
  let state = seed

  return () => {
    state = (state + 0x6d2b79f5) | 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t

    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const row = (id: string, root?: null | string, ids?: null | string[]) =>
  ({ _lineage_ids: ids, _lineage_root_id: root, id }) as unknown as SessionInfo

function scanLiveSession(allById: ReadonlyMap<string, SessionInfo>, id: string) {
  return (
    allById.get(id) ??
    [...allById.values()].find(entry => entry._lineage_root_id === id || entry._lineage_ids?.includes(id))
  )
}

describe('findLiveSessionByIdentity', () => {
  it('matches the linear scan for direct, root, lineage and missing ids', () => {
    const random = mulberry(7)
    const pick = () => `s${Math.floor(random() * 60)}`

    for (let round = 0; round < 60; round += 1) {
      const rows = Array.from({ length: 25 }, () =>
        row(
          pick(),
          random() < 0.4 ? pick() : random() < 0.5 ? null : undefined,
          random() < 0.4 ? [pick(), pick()] : random() < 0.5 ? null : undefined
        )
      )
      const allById = new Map(rows.map(entry => [entry.id, entry]))

      for (let i = 0; i < 62; i += 1) {
        expect(findLiveSessionByIdentity(allById, `s${i}`)).toBe(scanLiveSession(allById, `s${i}`))
      }
    }
  })

  it('prefers a direct id over an alias, and the first loaded row between two aliases', () => {
    const rows = [row('tip-a', 'root'), row('tip-b', 'root', ['mid']), row('mid')]
    const allById = new Map(rows.map(entry => [entry.id, entry]))

    expect(findLiveSessionByIdentity(allById, 'root')).toBe(rows[0])
    expect(findLiveSessionByIdentity(allById, 'mid')).toBe(rows[2])
    expect(findLiveSessionByIdentity(allById, 'gone')).toBeUndefined()
  })

  it('answers from the new map after the loaded rows change', () => {
    const before = new Map([['tip', row('tip', 'root')]])
    expect(findLiveSessionByIdentity(before, 'root')?.id).toBe('tip')

    const after = new Map([['tip-2', row('tip-2', 'root', ['tip'])]])
    expect(findLiveSessionByIdentity(after, 'root')?.id).toBe('tip-2')
    expect(findLiveSessionByIdentity(after, 'tip')?.id).toBe('tip-2')
    expect(findLiveSessionByIdentity(new Map(), 'root')).toBeUndefined()
  })
})

describe('matchActiveFolderPortalProject', () => {
  const projects: FolderMatchProject[] = [
    { folders: ['/work/repo/'], id: 'repo' },
    { folders: ['/work/repo/packages/core', '/other'], id: 'core' },
    { archived: true, folders: ['/work/repo/packages/core/src'], id: 'archived' },
    { folders: [], id: 'path-only', path: '/solo/' },
    { folders: ['/work/repo'], id: 'tied-later' },
    { folders: ['C:\\Users\\Dev\\Repo\\'], id: 'win' },
    { folders: ['c:/users/dev/repo/Stra\u00dfe'], id: 'win-nested' },
    { folders: ['C:\\Users\\Dev\\I\u0307stanbul', 'C:\\Users\\Dev\\\u0131lk'], id: 'win-turkish' },
    { folders: ['\\\\NAS\\Share\\Team'], id: 'unc' },
    { folders: ['/caf\u00e9'], id: 'nfc' },
    { folders: ['', '   ', '/'], id: 'blank' }
  ]

  const cases: [targets: (null | string | undefined)[], expected: null | string][] = [
    [['/work/repo/src'], 'repo'],
    [['/work/repo'], 'repo'],
    [['/work/repository'], null],
    [['/WORK/repo'], null],
    [['/work/repo/packages/core/src/deep/'], 'core'],
    [['/work/repo/x', '/work/repo/packages/core'], 'core'],
    [['/other/x', '/solo/x'], 'core'],
    [[null, undefined, '  ', '/solo/x'], 'path-only'],
    [['c:\\users\\DEV\\repo\\src'], 'win'],
    [['C:/Users/Dev/Repo/STRASSE/x'], 'win-nested'],
    [['c:\\users\\dev\\\u0130stanbul\\x'], 'win-turkish'],
    [['c:\\users\\dev\\ilk'], null],
    [['//nas/share/TEAM/x'], 'unc'],
    [['/cafe\u0301/menu'], 'nfc'],
    [['/'], null],
    [[], null]
  ]

  it.each(cases)('files %j under %s, first call and repeat', (targets, expected) => {
    expect(matchActiveFolderPortalProject(projects, targets)).toBe(expected)
    expect(matchActiveFolderPortalProject(projects, targets)).toBe(expected)
  })

  it('follows a replaced project list (folder edit, archive, delete)', () => {
    const list = [
      { folders: ['/a'], id: 'a' },
      { folders: ['/a/b'], id: 'b' }
    ]
    expect(matchActiveFolderPortalProject(list, ['/a/b/c'])).toBe('b')
    expect(matchActiveFolderPortalProject([list[0], { ...list[1], archived: true }], ['/a/b/c'])).toBe('a')
    expect(matchActiveFolderPortalProject([{ ...list[0], folders: ['/z'] }], ['/a/b/c'])).toBeNull()
    expect(matchActiveFolderPortalProject(list, ['/a/b/c'])).toBe('b')
  })
})

describe('backendProjectOwnerMapForAgent', () => {
  const owner = { connectionId: 'nas', profile: 'work' }
  const entry = (...sessionIds: string[]) => ({ sessionIds }) as PortalProjectBackendSessions

  it('gives a chat cached under two projects to the entry cached first, whatever the project order', () => {
    const key = (id: string) => `${agentSidebarKey(owner)}::${id}`
    const cache = {
      [key('p2')]: entry('shared', 'two'),
      [`${agentSidebarKey({ connectionId: 'nas', profile: 'other' })}::p1`]: entry('foreign'),
      [key('gone')]: entry('orphan'),
      [key('p1')]: entry('shared', 'one', '')
    }

    for (const ids of [
      ['p1', 'p2', 'never-cached'],
      ['p2', 'p1']
    ]) {
      expect([...backendProjectOwnerMapForAgent(cache, owner, new Set(ids))]).toEqual([
        ['shared', 'p2'],
        ['two', 'p2'],
        ['one', 'p1']
      ])
    }

    const { [key('p2')]: _dropped, ...rest } = cache
    expect(backendProjectOwnerMapForAgent(rest, owner, new Set(['p1', 'p2'])).get('shared')).toBe('p1')
  })
})
