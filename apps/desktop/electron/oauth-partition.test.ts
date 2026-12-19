import { describe, expect, it } from 'vitest'

import {
  connectionOauthPartition,
  LEGACY_OAUTH_PARTITION,
  legacyJarHostShared,
  oauthJarsToClearOnRemoval,
  resolveOauthPartition
} from './oauth-partition'

// #92183 — two basic-auth (cookie-flow) gateways registered in the v2
// connections registry must not share one cookie jar. Chromium cookie jars
// ignore the port, so two gateways on the same VPN host (different ports)
// evict each other's `hermes_session*` cookies when they ride the single
// shared `persist:hermes-remote-oauth` partition — and, worse, gateway A's
// cookie is silently PRESENTED to gateway B on every request. The resolver
// under test keys the jar on the registry connection's identity instead.

const registry = (primary: string, connections: any[]) => ({ primary, connections })

const remote = (id: string, url: string, extra: Record<string, unknown> = {}) => ({
  id,
  kind: 'remote',
  label: id,
  url,
  authMode: 'oauth',
  ...extra
})

describe('resolveOauthPartition (#92183 per-connection cookie jars)', () => {
  it('gives two same-host different-port registry gateways DISTINCT partitions (eviction fix)', () => {
    const reg = registry('local', [
      { id: 'local', kind: 'local' },
      remote('conn-a', 'https://10.27.27.7:9119'),
      remote('conn-b', 'https://10.27.27.7:9220')
    ])

    const a = resolveOauthPartition('https://10.27.27.7:9119', { registry: reg })
    const b = resolveOauthPartition('https://10.27.27.7:9220', { registry: reg })

    expect(a).not.toBe(LEGACY_OAUTH_PARTITION)
    expect(b).not.toBe(LEGACY_OAUTH_PARTITION)
    // Fail closed: B's requests must never ride a jar that can hold A's cookie.
    expect(a).not.toBe(b)
  })

  it('scopes a full request URL (REST/ws-ticket path) to its connection jar via longest base-url prefix', () => {
    const reg = registry('local', [
      remote('conn-a', 'https://gw.example.com'),
      remote('conn-b', 'https://gw.example.com/team-b')
    ])

    const a = resolveOauthPartition('https://gw.example.com/api/auth/ws-ticket', { registry: reg })
    const b = resolveOauthPartition('https://gw.example.com/team-b/api/auth/ws-ticket', { registry: reg })

    expect(a).not.toBe(b)
    expect(b).toContain('conn-b')
  })

  it('keeps the v1 primary remote on the LEGACY partition so upgrades do not sign the user out', () => {
    const reg = registry('mig-1', [remote('mig-1', 'https://gw-a.example.com')])

    expect(
      resolveOauthPartition('https://gw-a.example.com', {
        registry: reg,
        v1RemoteUrl: 'https://gw-a.example.com'
      })
    ).toBe(LEGACY_OAUTH_PARTITION)
  })

  it('keeps the registry PRIMARY connection on the legacy partition', () => {
    const reg = registry('conn-a', [
      remote('conn-a', 'https://gw-a.example.com'),
      remote('conn-b', 'https://gw-b.example.com')
    ])

    expect(resolveOauthPartition('https://gw-a.example.com/api/status', { registry: reg })).toBe(LEGACY_OAUTH_PARTITION)
    expect(resolveOauthPartition('https://gw-b.example.com/api/status', { registry: reg })).not.toBe(
      LEGACY_OAUTH_PARTITION
    )
  })

  it('keeps cloud connections on the legacy partition (silent portal cascade needs the shared jar)', () => {
    const reg = registry('local', [
      { id: 'cloud-1', kind: 'cloud', url: 'https://agent.nousresearch.com', authMode: 'oauth' }
    ])

    expect(resolveOauthPartition('https://agent.nousresearch.com/api/status', { registry: reg })).toBe(
      LEGACY_OAUTH_PARTITION
    )
  })

  it('keeps token-auth registry remotes on the legacy partition (no cookies involved)', () => {
    const reg = registry('local', [remote('tok-1', 'https://gw-t.example.com', { authMode: 'token' })])

    expect(resolveOauthPartition('https://gw-t.example.com', { registry: reg })).toBe(LEGACY_OAUTH_PARTITION)
  })

  it('clears a proxy remote’s private jar and shared host cookies on removal', () => {
    const proxy = remote('proxy-a', 'https://gw.example.com', { authMode: 'proxy' })
    const before = registry('local', [proxy])

    expect(oauthJarsToClearOnRemoval('proxy-a', before, before)).toEqual([
      { partition: connectionOauthPartition('proxy-a'), url: 'https://gw.example.com', scope: 'all' },
      { partition: LEGACY_OAUTH_PARTITION, url: 'https://gw.example.com', scope: 'host' }
    ])
  })

  it('gives a non-primary auth-proxy registry remote its own partition; primary stays legacy', () => {
    const secondary = registry('local', [
      remote('proxy-a', 'https://gw-a.example.com', { authMode: 'proxy' }),
      remote('proxy-b', 'https://gw-b.example.com', { authMode: 'proxy' })
    ])

    const a = resolveOauthPartition('https://gw-a.example.com/api/status', { registry: secondary })
    const b = resolveOauthPartition('https://gw-b.example.com/api/status', { registry: secondary })

    expect(a).not.toBe(LEGACY_OAUTH_PARTITION)
    expect(b).not.toBe(LEGACY_OAUTH_PARTITION)
    expect(a).not.toBe(b)

    const primary = registry('proxy-a', [
      remote('proxy-a', 'https://gw-a.example.com', { authMode: 'proxy' }),
      remote('proxy-b', 'https://gw-b.example.com', { authMode: 'proxy' })
    ])

    expect(resolveOauthPartition('https://gw-a.example.com/api/status', { registry: primary })).toBe(
      LEGACY_OAUTH_PARTITION
    )
    expect(resolveOauthPartition('https://gw-b.example.com/api/status', { registry: primary })).toContain('proxy-b')
  })

  it('matches ws(s) request URLs to the same cookie-auth partition as their http(s) origin', () => {
    const reg = registry('local', [remote('proxy-a', 'https://gw-a.example.com', { authMode: 'proxy' })])

    expect(resolveOauthPartition('wss://gw-a.example.com/api/ws?token=t', { registry: reg })).toBe(
      resolveOauthPartition('https://gw-a.example.com/api/ws?token=t', { registry: reg })
    )
    expect(resolveOauthPartition('ws://gw-a.example.com/api/ws', { registry: reg })).toBe(LEGACY_OAUTH_PARTITION)
  })

  it('falls back to the legacy partition for unmatched, portal, and malformed inputs', () => {
    const reg = registry('local', [remote('conn-a', 'https://gw-a.example.com')])

    expect(resolveOauthPartition('https://portal.nousresearch.com/api/agents', { registry: reg })).toBe(
      LEGACY_OAUTH_PARTITION
    )
    expect(resolveOauthPartition('not a url', { registry: reg })).toBe(LEGACY_OAUTH_PARTITION)
    expect(resolveOauthPartition('', { registry: reg })).toBe(LEGACY_OAUTH_PARTITION)
    expect(resolveOauthPartition('https://gw-a.example.com', { registry: null as any })).toBe(LEGACY_OAUTH_PARTITION)
    expect(
      resolveOauthPartition('https://gw-a.example.com', { registry: { primary: 'x', connections: 'junk' } as any })
    ).toBe(LEGACY_OAUTH_PARTITION)
  })

  it('does not treat a hostname PREFIX as a base-url match', () => {
    const reg = registry('local', [remote('conn-a', 'https://gw.example.com')])

    expect(resolveOauthPartition('https://gw.example.com.evil.tld/login', { registry: reg })).toBe(
      LEGACY_OAUTH_PARTITION
    )
  })

  it('normalizes trailing slashes and default ports when matching entry URLs', () => {
    const reg = registry('local', [remote('conn-a', 'https://gw-a.example.com:443/')])

    const got = resolveOauthPartition('https://gw-a.example.com/api/auth/ws-ticket', { registry: reg })

    expect(got).not.toBe(LEGACY_OAUTH_PARTITION)
    expect(got).toContain('conn-a')
  })

  it('produces a deterministic, partition-safe name from hostile connection ids', () => {
    const reg = registry('local', [remote('we ird/id:€', 'https://gw-a.example.com')])

    const got = resolveOauthPartition('https://gw-a.example.com', { registry: reg })

    expect(got.startsWith('persist:')).toBe(true)
    expect(got).not.toMatch(/[\s/€]/)
    expect(resolveOauthPartition('https://gw-a.example.com', { registry: reg })).toBe(got)
  })

  it('keeps the on-disk path component colon-free and %-free (Windows cookie-store regression)', () => {
    // Electron escapes ':' in a partition name to '%3A' for the folder name.
    // A Windows profile folder containing '%3A' gets a cookie store that reads
    // empty and never persists, so every cookie-auth connection would 401 and
    // re-prompt for sign-in on each dial. The partition path component must
    // therefore never need escaping, for ANY connection id.
    for (const id of ['10-0-0-88-9119', 'we ird/id:€', 'a:b/c%3Ad']) {
      const reg = registry('local', [remote(id, 'https://gw-a.example.com')])

      const pathComponent = resolveOauthPartition('https://gw-a.example.com/api/auth/ws-ticket', {
        registry: reg
      }).slice('persist:'.length)

      expect(pathComponent).not.toContain(':')
      expect(pathComponent).not.toContain('%')
    }
  })

  it('breaks same-URL ties deterministically (identical jar for identical gateway)', () => {
    const reg = registry('local', [
      remote('zeta', 'https://gw-a.example.com'),
      remote('alpha', 'https://gw-a.example.com')
    ])

    const got = resolveOauthPartition('https://gw-a.example.com', { registry: reg })

    expect(got).toContain('alpha')
  })
})

// The registry editor can sign a draft in BEFORE it is saved. The login window
// must then write to the jar the saved entry will read — an unsaved draft has
// no on-disk entry to URL-match, so identity (connectionId) decides instead.
describe('resolveOauthPartition with connectionId (pre-save sign-in identity)', () => {
  it('sends a pending (unsaved) cookie-auth remote draft to its own jar, not the legacy shared one', () => {
    const reg = registry('local', [{ id: 'local', kind: 'local' }])

    const got = resolveOauthPartition('https://macmini.lan:9119', {
      registry: reg,
      connectionId: 'macmini',
      pendingAuthMode: 'oauth',
      pendingKind: 'remote'
    })

    expect(got).not.toBe(LEGACY_OAUTH_PARTITION)
    expect(got).toContain('conn-macmini')
    // Deterministic across calls — the saved entry must read the jar the login wrote.
    expect(
      resolveOauthPartition('https://macmini.lan:9119', {
        registry: reg,
        connectionId: 'macmini',
        pendingAuthMode: 'oauth',
        pendingKind: 'remote'
      })
    ).toBe(got)
  })

  it('keeps a pending same-host sign-in out of an existing gateway’s jar (no #92183 eviction)', () => {
    const reg = registry('local', [{ id: 'local', kind: 'local' }, remote('conn-a', 'https://10.27.27.7:9119')])

    const pending = resolveOauthPartition('https://10.27.27.7:9220', {
      registry: reg,
      connectionId: 'conn-b',
      pendingAuthMode: 'oauth',
      pendingKind: 'remote'
    })

    const existing = resolveOauthPartition('https://10.27.27.7:9119', { registry: reg })

    expect(pending).not.toBe(LEGACY_OAUTH_PARTITION)
    expect(pending).not.toBe(existing)
    expect(existing).toContain('conn-a')
    expect(pending).toContain('conn-b')
  })

  it('resolves an existing entry by identity even when the URL was edited but not yet saved', () => {
    const reg = registry('local', [{ id: 'local', kind: 'local' }, remote('conn-a', 'https://old.example.com')])

    const got = resolveOauthPartition('https://new.example.com', { registry: reg, connectionId: 'conn-a' })

    expect(got).toContain('conn-a')
    expect(got).not.toBe(LEGACY_OAUTH_PARTITION)
  })

  it('honors a pending draft shape when an existing entry switches to proxy or cloud before saving', () => {
    const reg = registry('local', [
      { id: 'local', kind: 'local' },
      remote('tok-1', 'https://gw.example.com', { authMode: 'token' }),
      remote('oauth-1', 'https://cloud.example.com', { authMode: 'oauth' })
    ])

    // token → proxy: the saved entry will ride a private jar.
    expect(
      resolveOauthPartition('https://gw.example.com', {
        registry: reg,
        connectionId: 'tok-1',
        pendingAuthMode: 'proxy',
        pendingKind: 'remote'
      })
    ).toBe(connectionOauthPartition('tok-1'))

    // oauth remote → cloud: cloud entries keep the legacy portal jar.
    expect(
      resolveOauthPartition('https://cloud.example.com', {
        registry: reg,
        connectionId: 'oauth-1',
        pendingAuthMode: 'oauth',
        pendingKind: 'cloud'
      })
    ).toBe(LEGACY_OAUTH_PARTITION)
  })

  it('keeps the primary, the local entry, cloud, and token-auth identities on the legacy jar', () => {
    const reg = registry('conn-a', [
      { id: 'local', kind: 'local' },
      remote('conn-a', 'https://gw-a.example.com'),
      remote('tok-1', 'https://gw-t.example.com', { authMode: 'token' }),
      { id: 'cloud-1', kind: 'cloud', url: 'https://agent.nousresearch.com', authMode: 'oauth' }
    ])

    expect(resolveOauthPartition('https://gw-a.example.com', { registry: reg, connectionId: 'conn-a' })).toBe(
      LEGACY_OAUTH_PARTITION
    )
    expect(resolveOauthPartition('https://gw-a.example.com', { registry: reg, connectionId: 'local' })).toBe(
      LEGACY_OAUTH_PARTITION
    )
    expect(resolveOauthPartition('https://gw-t.example.com', { registry: reg, connectionId: 'tok-1' })).toBe(
      LEGACY_OAUTH_PARTITION
    )
    expect(resolveOauthPartition('https://agent.nousresearch.com', { registry: reg, connectionId: 'cloud-1' })).toBe(
      LEGACY_OAUTH_PARTITION
    )
  })

  it('keeps a v1-migrated entry on the legacy jar even when named by id', () => {
    const reg = registry('local', [{ id: 'local', kind: 'local' }, remote('mig-1', 'https://gw-a.example.com')])

    expect(
      resolveOauthPartition('https://gw-a.example.com', {
        registry: reg,
        connectionId: 'mig-1',
        v1RemoteUrl: 'https://gw-a.example.com'
      })
    ).toBe(LEGACY_OAUTH_PARTITION)
  })

  it('ignores blank or non-string connectionIds and falls back to URL matching', () => {
    const reg = registry('local', [remote('conn-a', 'https://gw-a.example.com')])

    for (const junk of ['', '   ', 42, null, undefined]) {
      expect(resolveOauthPartition('https://gw-a.example.com', { registry: reg, connectionId: junk })).toContain(
        'conn-a'
      )
    }
  })

  // The unknown-id shortcut must grant a private jar ONLY to the draft
  // shapes that earn one after the save. Before this gate, ANY unsaved id got
  // its own jar — so a pre-save CLOUD sign-in wrote its portal session into
  // `persist:hermes-remote-oauth-conn-<id>` while the saved cloud entry kept
  // reading the shared `persist:hermes-remote-oauth` (the silent per-agent
  // cascade jar): a successful-looking sign-in that bounces straight back to
  // signed-out, plus an orphan jar. The invariant below is the contract: for
  // every draft shape, the jar the login writes equals the jar the saved
  // entry reads.
  it('pins the login-jar == saved-read-jar invariant for every draft shape', () => {
    const draftUrl = 'https://gw-draft.example.com'

    const shapes = [
      ['remote', 'oauth'],
      ['remote', 'proxy'],
      ['remote', 'token'],
      ['cloud', 'oauth']
    ] as const

    for (const [kind, authMode] of shapes) {
      const draftReg = registry('local', [{ id: 'local', kind: 'local' }])

      const loginJar = resolveOauthPartition(draftUrl, {
        registry: draftReg,
        connectionId: 'draft-1',
        pendingAuthMode: authMode,
        pendingKind: kind
      })

      const savedReg = registry('local', [
        { id: 'local', kind: 'local' },
        kind === 'remote' ? remote('draft-1', draftUrl, { authMode }) : { id: 'draft-1', kind, url: draftUrl, authMode }
      ])

      const readJar = resolveOauthPartition(draftUrl, { registry: savedReg })

      expect(loginJar).toBe(readJar)
    }
  })

  it('keeps a pending proxy draft whose URL IS the v1 remote on the legacy jar (migration)', () => {
    const reg = registry('local', [{ id: 'local', kind: 'local' }])

    const got = resolveOauthPartition('https://gw-a.example.com', {
      registry: reg,
      connectionId: 'proxy-mig-draft',
      pendingAuthMode: 'proxy',
      pendingKind: 'remote',
      v1RemoteUrl: 'https://gw-a.example.com'
    })

    expect(got).toBe(LEGACY_OAUTH_PARTITION)
  })

  it('keeps a pending cloud draft on the legacy shared jar (portal cascade)', () => {
    const reg = registry('local', [{ id: 'local', kind: 'local' }])

    const got = resolveOauthPartition('https://team.hermes.cloud', {
      registry: reg,
      connectionId: 'team-cloud',
      pendingAuthMode: 'oauth',
      pendingKind: 'cloud'
    })

    expect(got).toBe(LEGACY_OAUTH_PARTITION)
  })

  it('keeps a pending token-auth remote draft on the legacy jar (no cookies)', () => {
    const reg = registry('local', [{ id: 'local', kind: 'local' }])

    const got = resolveOauthPartition('https://gw-t.example.com', {
      registry: reg,
      connectionId: 'tok-draft',
      pendingAuthMode: 'token',
      pendingKind: 'remote'
    })

    expect(got).toBe(LEGACY_OAUTH_PARTITION)
  })

  it('keeps a pending draft whose URL IS the v1 remote on the legacy jar (migration)', () => {
    const reg = registry('local', [{ id: 'local', kind: 'local' }])

    const got = resolveOauthPartition('https://gw-a.example.com', {
      registry: reg,
      connectionId: 'mig-draft',
      pendingAuthMode: 'oauth',
      pendingKind: 'remote',
      v1RemoteUrl: 'https://gw-a.example.com'
    })

    expect(got).toBe(LEGACY_OAUTH_PARTITION)
  })

  it('fails closed for an unknown-id sign-in with no pending shape: legacy jar, never a private one', () => {
    // A stale renderer can still name an id without the draft shape. The
    // resolver must never hand such a sign-in a private jar the saved entry
    // would not read — the legacy jar is the safe pre-PR behavior.
    const reg = registry('local', [{ id: 'local', kind: 'local' }])

    expect(resolveOauthPartition('https://gw.example.com', { registry: reg, connectionId: 'ghost' })).toBe(
      LEGACY_OAUTH_PARTITION
    )
  })

  it('sanitizes hostile pending ids into partition-safe names', () => {
    const reg = registry('local', [{ id: 'local', kind: 'local' }])

    const got = resolveOauthPartition('https://gw.example.com', {
      registry: reg,
      connectionId: 'we ird/id:€',
      pendingAuthMode: 'oauth',
      pendingKind: 'remote'
    })

    expect(got.startsWith('persist:')).toBe(true)
    expect(got).not.toMatch(/[\s/€]/)
  })
})

// #98242 — re-adding a removed remote gateway read the old sign-in as live. A
// connection rides its own jar while secondary and the shared legacy jar while
// primary, so removal must name both, and touch only its host in the shared one.
describe('oauthJarsToClearOnRemoval (#98242 stale auth state on re-add)', () => {
  const own = connectionOauthPartition('conn-a')
  const legacyHost = { partition: LEGACY_OAUTH_PARTITION, url: 'https://gw.example.com', scope: 'host' }
  const ownAll = { partition: own, url: 'https://gw.example.com', scope: 'all' }

  it('names its own jar and its host in the legacy jar, primary or secondary alike', () => {
    for (const primary of ['local', 'conn-a']) {
      const before = registry(primary, [{ id: 'local', kind: 'local' }, remote('conn-a', 'https://gw.example.com')])
      const after = registry('local', [{ id: 'local', kind: 'local' }])

      expect(oauthJarsToClearOnRemoval('conn-a', before, after)).toEqual([ownAll, legacyHost])
    }
  })

  it('leaves the legacy jar alone when a remaining gateway, Cloud or the Portal on that host rides it', () => {
    const before = registry('conn-b', [
      remote('conn-a', 'https://gw.example.com:9119'),
      remote('conn-b', 'https://gw.example.com:9220')
    ])

    const after = registry('conn-b', [remote('conn-b', 'https://gw.example.com:9220')])
    const alone = registry('local', [remote('conn-a', 'https://gw.example.com')])
    const cloud = registry('local', [{ id: 'cloud-1', kind: 'cloud', url: 'https://gw.example.com/agent' }])

    expect(oauthJarsToClearOnRemoval('conn-a', before, after)).toEqual([
      { ...ownAll, url: 'https://gw.example.com:9119' }
    ])
    expect(oauthJarsToClearOnRemoval('conn-a', alone, cloud)).toEqual([ownAll])
    expect(
      oauthJarsToClearOnRemoval('conn-a', alone, registry('local', []), {
        sharedUrls: ['https://gw.example.com/portal']
      })
    ).toEqual([ownAll])
    // A non-primary oauth gateway on that host has its own jar: the legacy share is still ours.
    const secondary = registry('local', [remote('conn-c', 'https://gw.example.com:9220')])
    expect(oauthJarsToClearOnRemoval('conn-a', alone, secondary)).toEqual([ownAll, legacyHost])
  })

  it('returns nothing for connections that never rode a cookie jar', () => {
    const reg = registry('local', [
      remote('tok-1', 'https://gw-t.example.com', { authMode: 'token' }),
      { id: 'ssh-1', kind: 'ssh', host: 'gw.example.com' },
      { id: 'cloud-1', kind: 'cloud', url: 'https://agent.nousresearch.com', authMode: 'oauth' },
      { id: 'local', kind: 'local' },
      remote('bad', '')
    ])

    for (const id of ['tok-1', 'ssh-1', 'cloud-1', 'local', 'bad', 'missing']) {
      expect(oauthJarsToClearOnRemoval(id, reg, reg)).toEqual([])
    }

    expect(oauthJarsToClearOnRemoval('conn-a', null, null)).toEqual([])
  })
})

// A refused request names only its URL: the saved address it is under is that gateway itself,
// and any other owner of that host's cookies in the legacy jar makes the host shared.
it('legacyJarHostShared: a request counts every other legacy-jar owner on its host, never its own address', () => {
  const ticket = 'http://10.0.0.7:9220/api/auth/ws-ticket'
  const primary = registry('conn-b', [remote('conn-b', 'http://10.0.0.7:9220')])

  expect(legacyJarHostShared(ticket, primary, { sharedUrls: ['http://10.0.0.7:9220'] })).toBe(false)
  // A saved v1 remote on another port of that host rides the same jar.
  expect(legacyJarHostShared(ticket, primary, { sharedUrls: ['http://10.0.0.7:9119'] })).toBe(true)
  // Seen from the v1 remote, the list's primary on that host is the other owner.
  expect(legacyJarHostShared('http://10.0.0.7:9119/api/status', primary)).toBe(true)
  // A gateway with its own jar and an address on another host own nothing here.
  const others = registry('conn-b', [...primary.connections, remote('conn-c', 'http://10.0.0.7:9300')])

  expect(legacyJarHostShared(ticket, others, { sharedUrls: ['https://portal.example.test'] })).toBe(false)
})

// Two saved gateways can sit on one host and port, one under a path of the other. A request
// under the inner one is under both addresses, so "its own address" does not name one gateway.
it('legacyJarHostShared: a request under two different saved addresses is on a shared host', () => {
  const ticket = 'http://10.0.0.7:9119/team/api/auth/ws-ticket'
  const primary = registry('conn-a', [remote('conn-a', 'http://10.0.0.7:9119')])

  expect(legacyJarHostShared(ticket, primary, { sharedUrls: ['http://10.0.0.7:9119/team'] })).toBe(true)
  // The same gateway saved twice (the list's primary and the v1 remote) is still one owner.
  expect(legacyJarHostShared(ticket, primary, { sharedUrls: ['http://10.0.0.7:9119/'] })).toBe(false)
})
