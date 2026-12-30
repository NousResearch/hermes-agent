import { describe, expect, it } from 'vitest'

import { registry } from '@/contrib/registry'

import {
  appViewForPath,
  contributedRoutes,
  NEW_CHAT_ROUTE,
  primaryRouteSelectedSessionId,
  ROUTES_AREA,
  routeSessionId,
  routeSessionOwnerFromHash,
  sessionRoute,
  sessionRouteOwner,
  SETTINGS_ROUTE
} from './routes'

const SESS_A = 'sess-a'
const SESS_B = 'sess-b'

describe('workspace page aliases', () => {
  it('reserves a case-insensitive builtin path and rejects a plugin that shadows it', () => {
    const path = '/ARTIFACTS'
    const routes = [{ area: ROUTES_AREA, id: 'shadow-artifacts', data: { path }, render: () => null }]

    expect(contributedRoutes(routes)).toEqual([])
    expect(appViewForPath(`${path}?profile=research`, routes, true)).toBe('artifacts')
    expect(routeSessionId(path, routes)).toBeNull()
  })

  it('reserves plugin aliases without changing the casing of a genuine session ID', () => {
    const dispose = registry.register({
      area: ROUTES_AREA,
      id: 'late-board',
      data: { path: '/late-board' },
      render: () => null
    })

    try {
      const page = '/LATE-BOARD/?profile=research'
      expect(appViewForPath(page, undefined, true)).toBe('extension')
      expect(routeSessionId(page)).toBeNull()
      expect(routeSessionOwnerFromHash('#/%6Cate-board?profile=research')).toBeNull()
      expect(routeSessionId('/LATE-BOARD-snapshot')).toBe('LATE-BOARD-snapshot')
    } finally {
      dispose()
    }
  })
})

describe('primaryRouteSelectedSessionId', () => {
  it('prefers the routed session id over a stale/different store selection (#59305)', () => {
    // The route already committed to B while the store selection hasn't
    // caught up yet (still reads A) — the route wins.
    expect(primaryRouteSelectedSessionId(sessionRoute(SESS_B), SESS_A)).toBe(SESS_B)
  })

  it('returns null on the new-chat route even with a leftover selection from the previous chat', () => {
    expect(primaryRouteSelectedSessionId(NEW_CHAT_ROUTE, SESS_A)).toBeNull()
  })

  it('falls back to the store selection on a non-chat route (settings, overlays)', () => {
    expect(primaryRouteSelectedSessionId(SETTINGS_ROUTE, SESS_A)).toBe(SESS_A)
  })
})

describe('sessionRoute owner encoding', () => {
  it('encodes and parses remote and non-default local session route owners', () => {
    const remote = sessionRoute('session-1', { connectionId: 'dados-fly', profile: 'default' })
    expect(remote).toBe('/session-1?connection=dados-fly&profile=default')
    expect(routeSessionId(remote)).toBe('session-1')
    expect(appViewForPath(remote)).toBe('chat')
    expect(sessionRouteOwner('?connection=dados-fly&profile=default')).toEqual({
      connectionId: 'dados-fly',
      profile: 'default'
    })
    expect(routeSessionOwnerFromHash(`#${remote}`)).toEqual({
      connectionId: 'dados-fly',
      profile: 'default'
    })

    const localNamed = sessionRoute('session-1', { connectionId: 'local', profile: 'home' })
    expect(localNamed).toBe('/session-1?profile=home')
    expect(routeSessionOwnerFromHash(`#${localNamed}`)).toEqual({
      connectionId: 'local',
      profile: 'home'
    })

    const localDefault = sessionRoute('session-1', { connectionId: 'local', profile: 'default' })
    expect(localDefault).toBe('/session-1?profile=default')
    expect(routeSessionOwnerFromHash(`#${localDefault}`)).toEqual({
      connectionId: 'local',
      profile: 'default'
    })
    expect(sessionRoute('session-1', { connectionId: 'local', profile: '' })).toBe('/session-1')
    expect(sessionRouteOwner('?connection=dados-fly')).toEqual({
      connectionId: 'dados-fly',
      profile: 'default'
    })
    expect(sessionRouteOwner('?e2e-route-churn=1')).toBeNull()
    expect(routeSessionOwnerFromHash('#/settings?profile=work')).toBeNull()
  })
})
