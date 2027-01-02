// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'
import { browserApi } from '@/lib/browser-transport'
import { $agentStarters, agentStartersKey, resetAgentStarters } from '@/store/agent-starters'

import { $apiRequestScope } from './client'
import { checkCatalogPlugin, getCatalogProfiles, getCatalogSetup, updateCatalogProfile } from './profiles'

const bridge = window.hermesDesktop
const previous = $apiRequestScope.get()
const owner = { connectionId: 'local', profile: 'studio-two' }
const id = 'studio'
const check = { id, plugin: 'sprites', ref: 'b'.repeat(40), phase: 'prepare' as const }

afterEach(() => {
  window.hermesDesktop = bridge
  $apiRequestScope.set(previous)
  resetAgentStarters()
  vi.unstubAllGlobals()
})

it('sends a catalog-only preview and an explicit installed profile through the real browser transport', async () => {
  const bootstrap = { authRequired: true, basePath: '/web', privateSession: false, token: '' }
  const fetcher = vi.fn(async (_url: URL, _request: RequestInit) => Response.json({}))
  vi.stubGlobal('fetch', fetcher)
  const api = vi.fn((request: HermesApiRequest) => browserApi(bootstrap, request))
  window.hermesDesktop = { api } as unknown as Window['hermesDesktop']
  $apiRequestScope.set({ connectionId: 'other', profile: 'primary' })
  await getCatalogSetup(id, { ...owner, profile: 'work' }, false)
  await getCatalogSetup(id, owner, true)
  await checkCatalogPlugin(owner, check)
  await updateCatalogProfile(owner, id, 'reviewed', { keepRunning: [], acceptSource: false })
  await updateCatalogProfile(owner, id, 'reviewed', { keepRunning: ['weekly'], acceptSource: true })
  expect(api.mock.calls.every(([call]) => call.connectionId === 'local')).toBe(true)
  expect(
    fetcher.mock.calls.map(([url, request]) => {
      const parsed = new URL(url)
      return [
        request.method,
        parsed.pathname,
        Object.fromEntries(parsed.searchParams),
        request.body ? JSON.parse(String(request.body)) : null
      ]
    })
  ).toEqual([
    ['GET', '/web/api/profiles/catalog/setup', { id, profile: 'work' }, null],
    ['GET', '/web/api/profiles/catalog/setup', { id, profile: owner.profile, name: owner.profile }, null],
    ['POST', '/web/api/profiles/catalog/setup', { profile: owner.profile }, { ...check, name: owner.profile }],
    [
      'POST',
      '/web/api/profiles/catalog/update',
      { profile: owner.profile },
      { id, name: owner.profile, expected_token: 'reviewed' }
    ],
    [
      'POST',
      '/web/api/profiles/catalog/update',
      { profile: owner.profile },
      {
        id,
        name: owner.profile,
        expected_token: 'reviewed',
        keep_running: ['weekly'],
        accept_source: true
      }
    ]
  ])
})

it('never dispatches a setup or update for an empty route or the default profile', () => {
  const api = vi.fn()
  window.hermesDesktop = { api } as unknown as Window['hermesDesktop']
  for (const route of [
    { ...owner, connectionId: '' },
    { ...owner, profile: '' },
    { ...owner, profile: 'default' }
  ]) {
    expect(() => getCatalogSetup(id, route, true)).toThrow()
    expect(() => checkCatalogPlugin(route, check)).toThrow()
    expect(() => updateCatalogProfile(route, id, 'reviewed', { keepRunning: [], acceptSource: false })).toThrow()
  }
  expect(api).not.toHaveBeenCalled()
})

it('requests include_entries=false only when asked and hydrates starters per connection', async () => {
  const bootstrap = { authRequired: true, basePath: '', privateSession: false, token: '' }
  const starters = [{ label: 'Weigh two options', prompt: 'Compare A and B.' }]
  const fetcher = vi
    .fn()
    .mockResolvedValueOnce(Response.json({ installed: [{ id: 'coach', name: 'coach', starters }] }))
    .mockResolvedValueOnce(
      Response.json({ installed: [{ id: 'coach', name: 'coach', recalled: 'Removed', starters }], entries: [] })
    )
  vi.stubGlobal('fetch', fetcher)
  window.hermesDesktop = {
    api: (request: HermesApiRequest) => browserApi(bootstrap, request)
  } as unknown as Window['hermesDesktop']

  await getCatalogProfiles({ connectionId: 'local', profile: 'coach' }, { includeEntries: false })
  expect($agentStarters.get()[agentStartersKey('local', 'coach')]).toEqual(starters)
  expect($agentStarters.get()[agentStartersKey('lab', 'coach')]).toBeUndefined()

  await getCatalogProfiles({ connectionId: 'local', profile: 'coach' })
  expect($agentStarters.get()[agentStartersKey('local', 'coach')]).toEqual([])

  expect(fetcher.mock.calls.map(([url]) => new URL(String(url)).search)).toEqual([
    '?include_entries=false&profile=coach',
    '?profile=coach'
  ])
})
