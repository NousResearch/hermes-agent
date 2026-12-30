import { describe, expect, it, vi } from 'vitest'

import { normalizeRegistry, REGISTRY_VERSION } from './connection-registry'
import { hasPinnedRegistrySessionSource } from './profile-session-routing'
import { mergeRegistrySessionRows } from './registry-session-merge'
import { collectRegistrySessionSources, reusedPrimarySshDescriptor } from './registry-session-sources'
import { resolveSharedSshProfileBackend, sharedSshProfiles } from './ssh-shared-profile-backend'

// Box (SSH) is the window's primary; a URL remote is connected as a registry
// gateway. Box's registry routes reuse the primary descriptor, so the pool only
// holds the URL remote.
const primary = { baseUrl: 'http://127.0.0.1:4310', mode: 'remote', remoteKind: 'ssh', profile: 'default' }
const lan = { baseUrl: 'http://127.0.0.1:4320', mode: 'remote', remoteKind: 'url' }

const rowsByHost: Record<string, unknown[]> = {
  [primary.baseUrl]: [
    { id: 'box-default-1', profile: 'default', last_active: 3 },
    { id: 'box-gamma-1', profile: 'gamma', last_active: 2 }
  ],
  [lan.baseUrl]: [{ id: 'lan-eps-1', profile: 'eps', last_active: 1 }]
}

async function getJson(descriptor: unknown, path: string) {
  const rows = rowsByHost[(descriptor as { baseUrl: string }).baseUrl] ?? []

  return path.startsWith('/api/profiles/sessions') ? { sessions: rows, total: rows.length } : { sessions: [], total: 0 }
}

describe('registry session sources with the SSH primary reused', () => {
  it('keeps the primary SSH gateway in the All-profiles aggregate after a named profile rides it', async () => {
    // Selecting box/gamma: gamma rides the default backend, which is the primary.
    const gamma = await resolveSharedSshProfileBackend({ id: 'box', kind: 'ssh' }, 'gamma', {
      ensureDefault: async () => ({ ...primary, connectionId: 'box' }),
      listProfiles: async () => ({ profiles: [{ name: 'default' }, { name: 'gamma' }] })
    })

    expect(gamma?.baseUrl).toBe(primary.baseUrl)

    const sources = await collectRegistrySessionSources(
      {
        connections: [
          { id: 'local', kind: 'local' },
          { id: 'box', kind: 'ssh' },
          { id: 'lan', kind: 'remote' }
        ],
        pool: [['conn:lan::default', { connectionPromise: Promise.resolve(lan) }]],
        scopePrefix: id => `conn:${id}::`,
        reusedPrimary: async id => (id === 'box' ? primary : null),
        installId: async id => `install-${id}`,
        sharedProfiles: sharedSshProfiles
      },
      true
    )

    expect(hasPinnedRegistrySessionSource('box', 'gamma', sources, false)).toBe(true)

    const merged: unknown[] = []
    await mergeRegistrySessionRows(sources, new URLSearchParams('limit=50'), getJson, merged, {})

    const scopes = merged.map(row => {
      const { connection_id, id } = row as { connection_id: string; id: string }

      return `${connection_id}/${id}`
    })

    expect(scopes.sort()).toEqual(['box/box-default-1', 'box/box-gamma-1', 'lan/lan-eps-1'])
  })
})

describe('reusedPrimarySshDescriptor', () => {
  const registry = normalizeRegistry({
    version: REGISTRY_VERSION,
    primary: 'box',
    launchMode: 'primary',
    lastUsed: 'box',
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'box', kind: 'ssh', label: 'Box', host: 'box' }
    ]
  })

  const boxPrimary = { connectionId: 'box', mode: 'remote' as const, remoteKind: 'ssh' as const, ssh: { host: 'box' } }

  it('stands the running primary in for the SSH connection it serves', async () => {
    expect(await reusedPrimarySshDescriptor(registry, 'box', Promise.resolve(boxPrimary))).toBe(boxPrimary)
  })

  it('never lends the primary to another connection, a non-SSH primary or a primary still dialing', async () => {
    expect(await reusedPrimarySshDescriptor(registry, 'local', Promise.resolve(boxPrimary))).toBeNull()
    expect(
      await reusedPrimarySshDescriptor(registry, 'box', Promise.resolve({ ...boxPrimary, remoteKind: 'url' as const }))
    ).toBeNull()
    expect(await reusedPrimarySshDescriptor(registry, 'box', null)).toBeNull()

    vi.useFakeTimers()

    try {
      const dialing = reusedPrimarySshDescriptor(registry, 'box', new Promise(() => {}))
      await vi.advanceTimersByTimeAsync(2_000)
      expect(await dialing).toBeNull()
    } finally {
      vi.useRealTimers()
    }
  })
})
