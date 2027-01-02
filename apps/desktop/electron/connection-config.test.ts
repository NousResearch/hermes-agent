/**
 * Tests for electron/connection-config.ts.
 *
 * Run with: node --test electron/connection-config.test.ts
 * (Wire into pnpm run test:desktop:platforms in package.json.)
 *
 * These are the pure helpers behind the remote-gateway connection settings:
 * URL normalization, WS-URL construction (token vs OAuth ticket), auth-mode
 * classification from /api/status, the coerce-time auth-mode resolution rules,
 * and the OAuth session-cookie detector.
 */

import assert from 'node:assert/strict'

import { test } from 'vitest'

import { httpStatusError } from './api-transport'
import { resolveRemoteOauthTicket } from './remote-oauth-ticket'
import {
  apiRequestRegistryConnectionId,
  authModeFromStatus,
  buildGatewayWsUrl,
  buildGatewayWsUrlWithTicket,
  cookiesHaveLiveSession,
  cookiesHaveSession,
  gatewayErrorDetail,
  gatewayTicketFailure,
  gatewayWsUrlIpcResult,
  isGatewayAuthRejection,
  isGatewayTerminalRejection,
  localProfileEntry,
  modeIsRemoteLike,
  normalizeRemoteBaseUrl,
  normalizeRemoteHeaders,
  normalizeSshConfig,
  pathForRegistryBackendRequest,
  pathWithGlobalRemoteProfile,
  pathWithProfileScope,
  profileHasRemoteConnection,
  profileRemoteOverride,
  profileSshOverride,
  remoteRequestMatchesBaseUrl,
  resolveAuthMode,
  resolveProfileApiRequest,
  resolveProfileBackendRoute,
  resolveRemoteSshDashboardProfile,
  resolveTestWsUrl,
  sanitizeRemoteHeaderValue,
  savedProfileSsh,
  tokenPreview,
  translateSelfProfileQuery,
  withTransientRetries
} from './connection-config'
import { mintGatewayWsTicket } from './oauth-rest-request'

// --- resolveRemoteSshDashboardProfile ---
test('resolveRemoteSshDashboardProfile never sends a conn: pool key to the remote', () => {
  // Clicking Mac Mini / Spark default used `remoteProfile || poolKey`, which
  // spawned a dashboard for the fictional profile "conn:mac-mini::default".
  assert.equal(resolveRemoteSshDashboardProfile('', 'conn:mac-mini::default'), '')
  assert.equal(resolveRemoteSshDashboardProfile(undefined, 'conn:spark::default'), '')
  assert.equal(resolveRemoteSshDashboardProfile('', 'conn:mac-mini::dixie'), 'dixie')
  assert.equal(resolveRemoteSshDashboardProfile('', 'bob'), 'bob')
  assert.equal(resolveRemoteSshDashboardProfile('', 'default'), '')
  assert.equal(resolveRemoteSshDashboardProfile('writer', 'conn:mac-mini::default'), 'writer')
  assert.equal(resolveRemoteSshDashboardProfile('default', 'mac-mini'), '')
})

test('normalizeRemoteHeaders keeps safe proxy headers and drops transport/auth headers', () => {
  assert.deepEqual(
    normalizeRemoteHeaders({
      ' CF-Access-Client-Id ': { encoding: 'plain', value: 'id' },
      'CF-Access-Client-Secret': 'secret',
      Authorization: { encoding: 'plain', value: 'bearer' },
      Cookie: { encoding: 'plain', value: 'a=b' },
      Host: { encoding: 'plain', value: 'example.com' },
      'X-Hermes-Session-Token': { encoding: 'plain', value: 'token' },
      'Bad Header': { encoding: 'plain', value: 'bad' },
      Empty: { encoding: 'plain', value: '' }
    }),
    {
      'CF-Access-Client-Id': { encoding: 'plain', value: 'id' },
      'CF-Access-Client-Secret': { encoding: 'plain', value: 'secret' }
    }
  )
})

test('sanitizeRemoteHeaderValue strips CR/LF so a pasted token cannot split a request', () => {
  // Clipboard pastes of access-proxy service tokens routinely carry a trailing
  // newline; a bare CR/LF inside the value is a request-splitting vector once
  // it reaches setHeader / loadURL extraHeaders.
  assert.equal(sanitizeRemoteHeaderValue('client-secret\r\n'), 'client-secret')
  assert.equal(sanitizeRemoteHeaderValue('  client-secret\r  '), 'client-secret')
  assert.equal(sanitizeRemoteHeaderValue('a\r\nX-Injected: evil'), 'aX-Injected: evil')
  assert.equal(sanitizeRemoteHeaderValue(undefined), '')
})

test('normalizeRemoteHeaders sanitizes plaintext values at ingest', () => {
  // A trailing newline was already handled by trim(); the gap this pins is an
  // EMBEDDED CR/LF, which trim() leaves intact and which would otherwise reach
  // the request as an injected second header.
  assert.deepEqual(normalizeRemoteHeaders({ 'CF-Access-Client-Secret': 'secret\r\nX-Injected: evil' }), {
    'CF-Access-Client-Secret': { encoding: 'plain', value: 'secretX-Injected: evil' }
  })
})

test('remoteRequestMatchesBaseUrl treats HTTPS and WSS as the same gateway origin', () => {
  assert.equal(
    remoteRequestMatchesBaseUrl(
      'wss://hermes.example.com/gateway/api/ws?ticket=abc',
      'https://hermes.example.com/gateway'
    ),
    true
  )
  assert.equal(remoteRequestMatchesBaseUrl('ws://hermes.example.com/api/ws', 'http://hermes.example.com'), true)
  assert.equal(
    remoteRequestMatchesBaseUrl('wss://hermes.example.com/other/api/ws', 'https://hermes.example.com/gateway'),
    false
  )
  assert.equal(
    remoteRequestMatchesBaseUrl('wss://other.example.com/gateway/api/ws', 'https://hermes.example.com/gateway'),
    false
  )
})

// --- profileRemoteOverride ---

test('profileRemoteOverride returns null when no profile is given', () => {
  const config = { profiles: { coder: { mode: 'remote', url: 'https://x' } } }
  assert.equal(profileRemoteOverride(config, ''), null)
  assert.equal(profileRemoteOverride(config, null), null)
  assert.equal(profileRemoteOverride(config, undefined), null)
})

test('profileRemoteOverride returns null when the profile has no entry', () => {
  const config = { profiles: { coder: { mode: 'remote', url: 'https://x' } } }
  assert.equal(profileRemoteOverride(config, 'writer'), null)
})

test('profileRemoteOverride ignores local or url-less profile entries', () => {
  assert.equal(profileRemoteOverride({ profiles: { p: { mode: 'local', url: 'https://x' } } }, 'p'), null)
  assert.equal(profileRemoteOverride({ profiles: { p: { mode: 'remote', url: '' } } }, 'p'), null)
  assert.equal(profileRemoteOverride({ profiles: { p: { mode: 'remote' } } }, 'p'), null)
})

test('profileRemoteOverride returns the per-profile remote with defaulted auth mode', () => {
  const config = {
    profiles: {
      coder: { mode: 'remote', url: '  https://coder.example.com/hermes  ', token: { value: 'sek' } }
    }
  }

  assert.deepEqual(profileRemoteOverride(config, 'coder'), {
    url: 'https://coder.example.com/hermes',
    authMode: 'token',
    token: { value: 'sek' }
  })
})

test('profileRemoteOverride preserves an explicit oauth auth mode', () => {
  const config = { profiles: { coder: { mode: 'remote', url: 'https://x', authMode: 'oauth' } } }
  assert.equal(profileRemoteOverride(config, 'coder')?.authMode, 'oauth')
})

test('profileRemoteOverride preserves normalized remote headers', () => {
  const config = {
    profiles: {
      coder: {
        mode: 'remote',
        url: 'https://x',
        headers: {
          'CF-Access-Client-Id': { encoding: 'safeStorage', value: 'encrypted-id' },
          Authorization: { encoding: 'plain', value: 'blocked' }
        }
      }
    }
  }

  assert.deepEqual(profileRemoteOverride(config, 'coder'), {
    url: 'https://x',
    authMode: 'token',
    token: undefined,
    headers: {
      'CF-Access-Client-Id': { encoding: 'safeStorage', value: 'encrypted-id' }
    }
  })
})

test('profileRemoteOverride treats a cloud entry as a remote override', () => {
  // A 'cloud' per-profile entry resolves to the same remote backend a 'remote'
  // entry would (Q6) — the override must be returned, not dropped.
  const config = {
    profiles: {
      coder: { mode: 'cloud', url: 'https://agent-1.agents.nousresearch.com', authMode: 'oauth' }
    }
  }

  assert.deepEqual(profileRemoteOverride(config, 'coder'), {
    url: 'https://agent-1.agents.nousresearch.com',
    authMode: 'oauth',
    token: undefined
  })
})

test('profileRemoteOverride tolerates a missing/!object profiles map', () => {
  assert.equal(profileRemoteOverride({}, 'coder'), null)
  assert.equal(profileRemoteOverride({ profiles: null }, 'coder'), null)
  assert.equal(profileRemoteOverride(null, 'coder'), null)
})

test('SSH remains separate from URL-shaped remote modes and preserves an explicit remote profile', () => {
  assert.equal(modeIsRemoteLike('ssh'), false)

  const config = {
    profiles: { coder: { mode: 'ssh', host: 'alice@box:2222', keyPath: '/key', remoteProfile: 'default' } }
  }

  assert.equal(profileRemoteOverride(config, 'coder'), null)

  assert.deepEqual(profileSshOverride(config, 'coder'), {
    mode: 'ssh',
    host: 'box',
    user: 'alice',
    port: 2222,
    keyPath: '/key',
    remoteProfile: 'default'
  })
})

test('profileRemoteOverride preserves an explicit remote profile mapping on a URL override', () => {
  const config = {
    profiles: { gris: { mode: 'remote', url: 'https://agent.example.com/hermes', remoteProfile: 'main-gris' } }
  }

  assert.deepEqual(profileRemoteOverride(config, 'gris'), {
    url: 'https://agent.example.com/hermes',
    authMode: 'token',
    token: undefined,
    remoteProfile: 'main-gris'
  })
})

test('profileRemoteOverride drops invalid or reserved remote profile mappings', () => {
  assert.equal(
    profileRemoteOverride({ profiles: { p: { mode: 'remote', url: 'https://x', remoteProfile: 'bad profile' } } }, 'p')
      ?.remoteProfile,
    undefined
  )
  assert.equal(
    profileRemoteOverride({ profiles: { p: { mode: 'cloud', url: 'https://x', remoteProfile: 'root' } } }, 'p')
      ?.remoteProfile,
    undefined
  )
  assert.equal(
    profileRemoteOverride({ profiles: { p: { mode: 'remote', url: 'https://x', remoteProfile: '' } } }, 'p')
      ?.remoteProfile,
    undefined
  )
})

test('normalizeSshConfig rejects unsafe remote profile mappings', () => {
  assert.deepEqual(normalizeSshConfig({ mode: 'ssh', host: 'box', remoteProfile: 'writer_2' }), {
    mode: 'ssh',
    host: 'box',
    remoteProfile: 'writer_2'
  })
  assert.deepEqual(normalizeSshConfig({ mode: 'ssh', host: 'box', remoteProfile: 'bad profile' }), {
    mode: 'ssh',
    host: 'box'
  })
  assert.deepEqual(normalizeSshConfig({ mode: 'ssh', host: 'box', remoteProfile: '' }), {
    mode: 'ssh',
    host: 'box'
  })
  assert.deepEqual(normalizeSshConfig({ mode: 'ssh', host: 'box', remoteProfile: 'root' }), {
    mode: 'ssh',
    host: 'box'
  })
  assert.deepEqual(normalizeSshConfig({ mode: 'ssh', host: 'box', remoteProfile: 'default' }), {
    mode: 'ssh',
    host: 'box',
    remoteProfile: 'default'
  })
})

test('normalizeSshConfig handles IPv6 and strict port bounds', () => {
  assert.deepEqual(normalizeSshConfig({ mode: 'ssh', host: '::1', port: 22 }), {
    mode: 'ssh',
    host: '::1'
  })
  assert.deepEqual(normalizeSshConfig({ mode: 'ssh', host: '[::1]:2222' }), {
    mode: 'ssh',
    host: '::1',
    port: 2222
  })
  assert.deepEqual(normalizeSshConfig({ mode: 'ssh', host: 'box', port: '2222junk' }), {
    mode: 'ssh',
    host: 'box'
  })
  assert.deepEqual(normalizeSshConfig({ mode: 'ssh', host: 'box', port: 65536 }), {
    mode: 'ssh',
    host: 'box'
  })
})

test('normalizeSshConfig strips a pasted "ssh " command prefix', () => {
  assert.deepEqual(normalizeSshConfig({ mode: 'ssh', host: 'ssh root@box' }), {
    mode: 'ssh',
    host: 'box',
    user: 'root'
  })
  assert.deepEqual(normalizeSshConfig({ mode: 'ssh', host: 'SSH root@box:2222' }), {
    mode: 'ssh',
    host: 'box',
    user: 'root',
    port: 2222
  })
  // "ssh " with no destination trims to a bare "ssh" host — same as the
  // legitimately-named case below; the strip only fires on "ssh <dest>".
  // A host legitimately named "ssh" (no space) is untouched.
  assert.deepEqual(normalizeSshConfig({ mode: 'ssh', host: 'ssh' }), {
    mode: 'ssh',
    host: 'ssh'
  })
})

test('localProfileEntry preserves inactive SSH drafts but drops Cloud state', () => {
  const ssh = { mode: 'ssh', host: 'box', user: 'alice', remoteHermesPath: '/hermes' }
  assert.deepEqual(localProfileEntry(ssh), { mode: 'local', savedSsh: ssh })
  assert.deepEqual(localProfileEntry({ mode: 'local', savedSsh: ssh }), {
    mode: 'local',
    savedSsh: ssh
  })
  assert.equal(localProfileEntry({ mode: 'cloud', url: 'https://agent' }), null)
})

test('saved SSH drafts are inactive and explicit overrides take precedence', () => {
  const saved = { mode: 'ssh', host: 'saved' }
  const config: any = { profiles: { coder: { mode: 'local', savedSsh: saved } } }
  assert.deepEqual(savedProfileSsh(config, 'coder'), saved)
  assert.equal(profileSshOverride(config, 'coder'), null)
  assert.equal(profileHasRemoteConnection(config, 'coder'), false)

  config.profiles.coder = { mode: 'ssh', host: 'active' }
  assert.deepEqual(profileSshOverride(config, 'coder'), { mode: 'ssh', host: 'active' })
  assert.equal(profileHasRemoteConnection(config, 'coder'), true)
})

// --- resolveProfileBackendRoute ---

const ROUTES = [
  {
    name: 'the primary profile owns the window backend',
    profile: 'default',
    opts: { primaryProfile: 'default' },
    expected: { backend: 'primary', descriptorProfile: null, scopePath: false }
  },
  {
    // #118431/#118432: the host backend this app attached to may have been
    // launched under another profile's home, so the primary's own scopable
    // REST calls must still say which profile they mean.
    name: 'the primary profile names itself on a scopable local REST request',
    profile: 'nash',
    opts: { primaryProfile: 'nash', globalRemote: false, requestMethod: 'POST', requestPath: '/api/model/set' },
    expected: { backend: 'primary', descriptorProfile: 'nash', scopePath: true }
  },
  {
    name: 'the primary profile stays unscoped on a route the server cannot scope',
    profile: 'nash',
    opts: { primaryProfile: 'nash', globalRemote: false, requestMethod: 'POST', requestPath: '/api/files/upload' },
    expected: { backend: 'primary', descriptorProfile: null, scopePath: false }
  },
  {
    name: 'a renamed primary profile on a global remote is still scoped on the wire',
    profile: ' coder ',
    opts: { primaryProfile: 'coder', globalRemote: true },
    expected: { backend: 'primary', descriptorProfile: 'coder', scopePath: true }
  },
  {
    name: 'an unset profile resolves to the primary',
    profile: '',
    opts: { primaryProfile: 'default', globalRemote: true },
    expected: { backend: 'primary', descriptorProfile: null, scopePath: false }
  },
  {
    name: 'a profile inheriting the app-global remote shares the primary backend, scoped per request',
    profile: 'coder',
    opts: { primaryProfile: 'default', globalRemote: true, profileRemoteOverride: false },
    expected: { backend: 'primary', descriptorProfile: 'coder', scopePath: true }
  },
  {
    name: 'a profile with its own remote override gets a pooled descriptor for that host',
    profile: 'coder',
    opts: { primaryProfile: 'default', globalRemote: true, profileRemoteOverride: true },
    expected: { backend: 'pool', descriptorProfile: null, scopePath: false }
  },
  {
    // THE INVARIANT this collapse must not eat: a route the server cannot
    // profile-scope has only the backend PROCESS's HERMES_HOME left as a
    // scope, so it keeps a pooled backend. /api/files/upload acts on host
    // paths and takes no `profile` even after #118275.
    name: 'a mutating local request the server cannot scope keeps its pooled backend',
    profile: 'coder',
    opts: {
      primaryProfile: 'default',
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'POST',
      requestPath: '/api/files/upload'
    },
    expected: { backend: 'pool', descriptorProfile: null, scopePath: false }
  },
  {
    // Same unscopable route, safe method: a read cannot corrupt the wrong
    // home, and holding reads back would spawn a backend per profile again.
    name: 'a read on an unscopable route still shares the host backend',
    profile: 'coder',
    opts: {
      primaryProfile: 'default',
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'GET',
      requestPath: '/api/files/upload'
    },
    expected: { backend: 'primary', descriptorProfile: 'coder', scopePath: true }
  },
  {
    // #118275 taught this handler `?profile=`, so the server CAN vouch for the
    // scope and the same destructive call rides the shared host backend.
    name: 'a destructive local request the server can scope shares the host backend',
    profile: 'coder',
    opts: {
      primaryProfile: 'default',
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'POST',
      requestPath: '/api/memory/reset'
    },
    expected: { backend: 'primary', descriptorProfile: 'coder', scopePath: true }
  },
  {
    name: 'GET /api/memory/pending scopes on the shared host backend for primary and secondary profiles',
    profile: 'coder',
    opts: {
      primaryProfile: 'coder',
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'GET',
      requestPath: '/api/memory/pending'
    },
    expected: { backend: 'primary', descriptorProfile: 'coder', scopePath: true }
  },
  {
    name: 'POST /api/memory/pending/{id}/approve shares the host backend with ?profile= scoping',
    profile: 'coder',
    opts: {
      primaryProfile: 'default',
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'POST',
      requestPath: '/api/memory/pending/2d143d90/approve'
    },
    expected: { backend: 'primary', descriptorProfile: 'coder', scopePath: true }
  },
  {
    name: 'POST /api/memory/pending/{id}/discard shares the host backend with ?profile= scoping',
    profile: 'coder',
    opts: {
      primaryProfile: 'default',
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'POST',
      requestPath: '/api/memory/pending/2d143d90/discard'
    },
    expected: { backend: 'primary', descriptorProfile: 'coder', scopePath: true }
  },
  {
    name: 'a remote sub-profile without a local entry routes through the primary remote gateway',
    profile: 'pm',
    opts: {
      primaryProfile: 'default',
      globalRemote: false,
      profileRemoteOverride: false,
      primaryRemoteActive: true,
      ownEntry: false
    },
    expected: { backend: 'primary', descriptorProfile: 'pm', scopePath: true }
  },
  {
    name: 'a sub-profile with its own local entry still pools locally under a remote primary',
    profile: 'pm',
    opts: {
      primaryProfile: 'default',
      globalRemote: false,
      profileRemoteOverride: false,
      primaryRemoteActive: true,
      ownEntry: true
    },
    expected: { backend: 'pool', descriptorProfile: null, scopePath: false }
  },
  {
    name: 'a profile-aware local REST request reuses the primary backend',
    profile: 'coder',
    opts: {
      primaryProfile: 'default',
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'GET',
      requestPath: '/api/config'
    },
    expected: { backend: 'primary', descriptorProfile: 'coder', scopePath: true }
  },
  {
    name: 'a read-only local session request reuses the primary backend',
    profile: 'coder',
    opts: {
      primaryProfile: 'default',
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'GET',
      requestPath: '/api/sessions/session-1/messages?limit=20'
    },
    expected: { backend: 'primary', descriptorProfile: 'coder', scopePath: true }
  },
  {
    // Scoped by `body.profile` (rename_session_endpoint -> `_with_db`), not by
    // the query: shares the host backend with its path left alone. Appending
    // `?profile=` here would advertise a scope the handler ignores.
    name: 'a local session write shares the host backend, scoped by its body',
    profile: 'coder',
    opts: {
      primaryProfile: 'default',
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'PATCH',
      requestPath: '/api/sessions/session-1'
    },
    expected: { backend: 'primary', descriptorProfile: null, scopePath: false }
  },
  {
    name: 'a profile-management request uses the primary without a query scope',
    profile: 'coder',
    opts: {
      primaryProfile: 'default',
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'DELETE',
      requestPath: '/api/profiles/worker'
    },
    expected: { backend: 'primary', descriptorProfile: null, scopePath: false }
  },
  {
    name: 'a stored local profile never reuses a remote primary for an eligible REST route',
    profile: 'coder',
    opts: {
      primaryProfile: 'default',
      globalRemote: false,
      profileRemoteOverride: false,
      primaryRemoteActive: true,
      ownEntry: true,
      requestMethod: 'GET',
      requestPath: '/api/config'
    },
    expected: { backend: 'pool', descriptorProfile: null, scopePath: false }
  },
  {
    name: 'HERMES_DESKTOP_ISOLATED_BACKEND keeps a local profile on its own pooled backend',
    profile: 'coder',
    opts: {
      primaryProfile: 'default',
      globalRemote: false,
      profileRemoteOverride: false,
      isolatedBackend: true
    },
    expected: { backend: 'pool', descriptorProfile: null, scopePath: false }
  }
]

for (const route of ROUTES) {
  test(`resolveProfileBackendRoute: ${route.name}`, () => {
    assert.deepEqual(resolveProfileBackendRoute(route.profile, route.opts), route.expected)
  })
}

test('provider review and confirm keep secondary profiles on the scoped host backend', () => {
  for (const [method, path] of [
    ['POST', '/api/skills/hub/review'],
    ['POST', '/api/skills/hub/confirm']
  ]) {
    const opts = { primaryProfile: 'default', globalRemote: false, requestMethod: method, requestPath: path }
    assert.deepEqual(resolveProfileBackendRoute('research', opts), { backend: 'primary', descriptorProfile: 'research', scopePath: true })
    assert.equal(pathWithGlobalRemoteProfile(path, 'research', opts), `${path}${path.includes('?') ? '&' : '?'}profile=research`)
    // A window's primary may itself be a secondary of the multiplexing owner.
    assert.deepEqual(resolveProfileBackendRoute('research', { ...opts, primaryProfile: 'research' }), { backend: 'primary', descriptorProfile: 'research', scopePath: true })
  }
})

test('GitHub PR previews keep ?profile= on the local primary, including an isolated secondary profile', () => {
  const path = '/api/git/github-pr?owner=NousResearch&repo=hermes-agent&number=165012'

  const primary = resolveProfileApiRequest('work', path, {
    globalRemote: false,
    primaryProfile: 'work',
    requestMethod: 'GET'
  })

  const isolatedSecondary = resolveProfileApiRequest('work', path, {
    globalRemote: false,
    isolatedBackend: true,
    primaryProfile: 'default',
    requestMethod: 'GET'
  })

  for (const resolved of [primary, isolatedSecondary]) {
    assert.ok(resolved.requestPath.includes('profile=work'), resolved.requestPath)
    // Served by the primary backend (no pooled per-profile backend is spawned for it).
    assert.equal(resolved.backendProfile, null)
  }
})

test('Linear issue previews keep ?profile= on the local primary, including an isolated secondary profile', () => {
  const path = '/api/linear/issue?identifier=HADESK-455&workspace=hermes'

  const primary = resolveProfileApiRequest('work', path, {
    globalRemote: false,
    primaryProfile: 'work',
    requestMethod: 'GET'
  })

  const isolatedSecondary = resolveProfileApiRequest('work', path, {
    globalRemote: false,
    isolatedBackend: true,
    primaryProfile: 'default',
    requestMethod: 'GET'
  })

  for (const resolved of [primary, isolatedSecondary]) {
    assert.ok(resolved.requestPath.includes('profile=work'), resolved.requestPath)
    assert.ok(resolved.requestPath.includes('identifier=HADESK-455'), resolved.requestPath)
    // Served by the primary backend (no pooled per-profile backend is spawned for it).
    assert.equal(resolved.backendProfile, null)
  }
})

// --- registry-pinned REST routing (cron run history on remote gateways, #87882) ---

test('apiRequestRegistryConnectionId extracts a genuinely non-local connection id', () => {
  assert.equal(apiRequestRegistryConnectionId({ connectionId: 'gw-tailscale', path: '/api/cron/jobs' }), 'gw-tailscale')
  assert.equal(apiRequestRegistryConnectionId({ connectionId: '  gw-1  ', path: '/x' }), 'gw-1')
})

test('apiRequestRegistryConnectionId preserves an explicit local registry route', () => {
  assert.equal(apiRequestRegistryConnectionId({ connectionId: 'local', path: '/x' }), 'local')
})

test('apiRequestRegistryConnectionId resolves null for unscoped legacy routes', () => {
  assert.equal(apiRequestRegistryConnectionId({ path: '/api/cron/jobs' }), null)
  assert.equal(apiRequestRegistryConnectionId({ connectionId: '', path: '/x' }), null)
  assert.equal(apiRequestRegistryConnectionId({ connectionId: null, path: '/x' }), null)
  assert.equal(apiRequestRegistryConnectionId(null), null)
  assert.equal(apiRequestRegistryConnectionId(undefined), null)
})

test('pathWithProfileScope scopes shared-remote requests to the profile unconditionally', () => {
  // A sharedRemote registry gateway serves every profile from one host; the
  // run-history read must land on the profile that owns the job's sessions.
  assert.equal(
    pathWithProfileScope('/api/cron/jobs/job-1/runs?limit=20', 'research'),
    '/api/cron/jobs/job-1/runs?limit=20&profile=research'
  )
})

test('pathWithProfileScope keeps an explicit profile query and no-ops on empty profile', () => {
  assert.equal(pathWithProfileScope('/api/cron/jobs?profile=all', 'research'), '/api/cron/jobs?profile=all')
  assert.equal(pathWithProfileScope('/api/cron/jobs', ''), '/api/cron/jobs')
  assert.equal(pathWithProfileScope('/api/cron/jobs', null), '/api/cron/jobs')
})

test('pathForRegistryBackendRequest uses the resolved registry backend scope', () => {
  assert.equal(
    pathForRegistryBackendRequest('/api/fs/read-data-url?path=%2Fsrv%2Fimage.png', 'research', {
      sharedRemote: true
    }),
    '/api/fs/read-data-url?path=%2Fsrv%2Fimage.png&profile=research'
  )
  assert.equal(
    pathForRegistryBackendRequest('/api/fs/download?path=%2Fsrv%2Freport.pdf&profile=mara', 'mara', {
      remoteProfile: 'default'
    }),
    '/api/fs/download?path=%2Fsrv%2Freport.pdf&profile=default'
  )
  assert.equal(
    pathForRegistryBackendRequest('/api/fs/download?path=%2Fsrv%2Freport.pdf', 'mara', {
      remoteProfile: 'default'
    }),
    '/api/fs/download?path=%2Fsrv%2Freport.pdf'
  )
  assert.equal(
    pathForRegistryBackendRequest(
      '/api/profiles/sessions/sidebar?recents_profile=research&recents_exclude=cron%2Cdesktop',
      'research',
      { remoteProfile: 'remote-research' }
    ),
    '/api/profiles/sessions/sidebar?recents_profile=remote-research&recents_exclude=cron%2Cdesktop'
  )
})

test('an isolated SSH backend names its profile on pending-memory review routes', () => {
  // A private `serve --isolated` runs as one profile, but a host with several
  // profiles still activates multi-profile hosting at boot: these handlers
  // refuse an unnamed profile there, so the request must carry the remote name.
  const ssh = (remoteProfile = '') => ({ mode: 'remote', remoteKind: 'ssh', remoteProfile })

  assert.equal(
    pathForRegistryBackendRequest('/api/memory/pending', 'mara', ssh('default')),
    '/api/memory/pending?profile=default'
  )
  assert.equal(
    pathForRegistryBackendRequest('/api/memory/pending', 'research', ssh()),
    '/api/memory/pending?profile=research'
  )
  assert.equal(
    pathForRegistryBackendRequest('/api/memory/pending/2d143d90/approve', 'mara', ssh('default'), 'POST'),
    '/api/memory/pending/2d143d90/approve?profile=default'
  )
  assert.equal(
    pathForRegistryBackendRequest('/api/memory/pending/2d143d90/approve', 'research', ssh(), 'POST'),
    '/api/memory/pending/2d143d90/approve?profile=research'
  )
  assert.equal(
    pathForRegistryBackendRequest('/api/memory/pending/all/discard', 'mara', ssh('default'), 'POST'),
    '/api/memory/pending/all/discard?profile=default'
  )
  assert.equal(
    pathForRegistryBackendRequest('/api/memory/pending/all/discard', 'research', ssh(), 'POST'),
    '/api/memory/pending/all/discard?profile=research'
  )

  // An alias already on the path is translated to the remote name, not doubled.
  assert.equal(
    pathForRegistryBackendRequest('/api/memory/pending/2d143d90/approve?profile=mara', 'mara', ssh('default'), 'POST'),
    '/api/memory/pending/2d143d90/approve?profile=default'
  )

  // Another route under the same server guard.
  assert.equal(
    pathForRegistryBackendRequest('/api/memory/reset', 'research', ssh(), 'POST'),
    '/api/memory/reset?profile=research'
  )
})

test('a reused primary SSH backend scopes pending memory to its live ssh profile', () => {
  // reuseMatchingPrimarySshBackend returns the booted primary unchanged: its
  // alias is only on the nested ssh block, never a top-level remoteProfile.
  const primary = { mode: 'remote', remoteKind: 'ssh', ssh: { remoteProfile: 'research' } }

  assert.equal(
    pathForRegistryBackendRequest('/api/memory/pending', 'default', primary, 'GET'),
    '/api/memory/pending?profile=research'
  )
  assert.equal(
    pathForRegistryBackendRequest('/api/memory/pending/2d143d90/approve', 'default', primary, 'POST'),
    '/api/memory/pending/2d143d90/approve?profile=research'
  )
  assert.equal(
    pathForRegistryBackendRequest('/api/memory/reset', 'default', primary, 'POST'),
    '/api/memory/reset?profile=research'
  )
})

test('an SSH backend with no request profile names the descriptor label or default', () => {
  const ssh = { mode: 'remote', remoteKind: 'ssh' }

  assert.equal(
    pathForRegistryBackendRequest('/api/memory/pending', undefined, ssh, 'GET'),
    '/api/memory/pending?profile=default'
  )
  assert.equal(
    pathForRegistryBackendRequest('/api/memory/pending', null, ssh, 'GET'),
    '/api/memory/pending?profile=default'
  )
  assert.equal(
    pathForRegistryBackendRequest('/api/memory/pending', null, { ...ssh, profile: 'research' }, 'GET'),
    '/api/memory/pending?profile=research'
  )
})

test('an isolated SSH backend scopes every query-guarded destructive route', () => {
  const ssh = { mode: 'remote', remoteKind: 'ssh' }
  const routes: ReadonlyArray<readonly [string, string]> = [
    ['POST', '/api/memory/pending/2d143d90/discard'],
    ['POST', '/api/memory/pending/all/approve'],
    ['POST', '/api/curator/run'],
    ['DELETE', '/api/webhooks/daily-digest'],
    ['POST', '/api/webapp-access/start'],
    ['POST', '/api/webapp-access/stop'],
    ['POST', '/api/webapp-access/restart'],
    ['DELETE', '/api/providers/oauth/claude/accounts/work'],
    ['POST', '/api/ops/transfer/chunk'],
    ['POST', '/api/ops/transfer/restore'],
    ['POST', '/api/ops/transfer/profiles'],
    ['POST', '/api/ops/transfer/profiles/undo'],
    ['POST', '/api/ops/import'],
    ['POST', '/api/ops/import-upload'],
    ['POST', '/api/ops/hooks'],
    ['POST', '/api/ops/checkpoints/prune'],
    ['DELETE', '/api/ops/hooks'],
    ['DELETE', '/api/credentials/pool/openai/0'],
    ['DELETE', '/api/sessions/empty'],
    ['POST', '/api/skills/hub/review'],
    ['POST', '/api/skills/hub/confirm'],
    ['POST', '/api/skills/hub/install'],
    ['POST', '/api/skills/hub/uninstall'],
    ['POST', '/api/skills/hub/update'],
    ['POST', '/api/skills/hub/update-one']
  ]

  for (const [method, path] of routes) {
    assert.equal(pathForRegistryBackendRequest(path, 'research', ssh, method), `${path}?profile=research`, path)
  }

  // Body-only guarded routes keep their existing path: a query profile cannot scope them.
  assert.equal(
    pathForRegistryBackendRequest('/api/sessions/bulk-delete', 'research', ssh, 'POST'),
    '/api/sessions/bulk-delete'
  )
})

test('a v1 per-profile SSH override names its remote profile on guarded routes', () => {
  const sshOverride = {
    globalRemote: false,
    profileRemoteOverride: true,
    profileSshOverride: true,
    requestMethod: 'POST'
  }

  assert.equal(
    pathWithGlobalRemoteProfile('/api/memory/pending/2d143d90/approve', 'mara', { ...sshOverride, backendProfile: 'default' }),
    '/api/memory/pending/2d143d90/approve?profile=default'
  )
  assert.equal(
    pathWithGlobalRemoteProfile('/api/memory/pending/all/discard', 'research', sshOverride),
    '/api/memory/pending/all/discard?profile=research'
  )

  // No request profile still names the serve's own profile.
  assert.equal(
    pathWithGlobalRemoteProfile('/api/memory/reset', '', sshOverride),
    '/api/memory/reset?profile=default'
  )

  // A URL/cloud override (or a plugin launcher) is not SSH and keeps the old path.
  assert.equal(
    pathWithGlobalRemoteProfile('/api/memory/pending', 'research', {
      globalRemote: false,
      profileRemoteOverride: true,
      requestMethod: 'GET'
    }),
    '/api/memory/pending'
  )
})

test('a file request naming a chat names its profile on that profile\'s URL override only (#174620)', () => {
  const chatFile = '/api/fs/read-data-url?path=%2Fworkspace%2Fa.png&session_id=s1'
  const override = { mode: 'remote', remoteKind: 'url', source: 'profile' }
  const routed = { primaryProfile: 'default', profileRemoteOverride: true }

  assert.equal(pathForRegistryBackendRequest(chatFile, 'second', override), `${chatFile}&profile=second`)
  assert.equal(
    pathForRegistryBackendRequest(chatFile, 'second', { ...override, remoteProfile: 'main' }),
    `${chatFile}&profile=main`
  )
  assert.equal(
    pathWithGlobalRemoteProfile(chatFile, 'second', { ...routed, profileUrlOverride: true }),
    `${chatFile}&profile=second`
  )

  // No chat named, an SSH tunnel running as the profile, and a launcher that refuses its own name.
  const file = '/api/fs/read-data-url?path=%2Fsrv%2Fa.png'
  assert.equal(pathForRegistryBackendRequest(file, 'second', override), file)
  assert.equal(pathForRegistryBackendRequest(chatFile, 'second', { ...override, remoteKind: 'ssh' }), chatFile)
  assert.equal(pathForRegistryBackendRequest(chatFile, 'second', { ...override, launcher: { plugin: 'p' } }), chatFile)
  assert.equal(pathWithGlobalRemoteProfile(chatFile, 'second', routed), chatFile)
})

test("a save naming its chat in the body reaches the profile's URL override with that profile (#174620)", () => {
  const save = { body: { content: '# Edited', path: '/workspace/a.md', session_id: 's1' }, path: '/api/fs/write-text' }
  const override = { mode: 'remote', remoteKind: 'url', source: 'profile' }
  const routed = { primaryProfile: 'default', profileRemoteOverride: true, profileUrlOverride: true }

  assert.equal(
    pathForRegistryBackendRequest(save.path, 'second', { ...override, remoteProfile: 'main' }, 'POST', save.body),
    `${save.path}?profile=main`
  )
  assert.equal(
    resolveProfileApiRequest('second', save.path, { ...routed, requestBody: save.body }).requestPath,
    `${save.path}?profile=second`
  )

  // A body naming no chat, and one for a route that is no file route.
  assert.equal(pathForRegistryBackendRequest(save.path, 'second', override, 'POST', { path: '/srv/a.md' }), save.path)
  assert.equal(pathForRegistryBackendRequest('/api/tts', 'second', override, 'POST', save.body), '/api/tts')
})

test('a /api/profiles/<name>/… path already names its profile: no ambient scope is appended (#140791)', () => {
  for (const backend of [{ mode: 'local' }, { sharedPrimary: true }, { sharedRemote: true }]) {
    for (const ambient of ['default', '__all__', 'beta']) {
      for (const path of ['/api/profiles/p2/soul', '/api/profiles/p2', '/api/profiles/p2/model',
        '/api/profiles/projects/soul', '/api/profiles/sessions/soul']) {
        assert.equal(pathForRegistryBackendRequest(path, ambient, backend), path)
      }

      // Collection routes under /api/profiles/ carry no name in the path: they still get the scope.
      for (const path of ['/api/profiles/sessions', '/api/profiles/projects/tree', '/api/profiles']) {
        assert.equal(pathForRegistryBackendRequest(path, ambient, backend), `${path}?profile=${ambient}`)
      }
    }
  }

  const catalog = '/api/profiles/catalog'
  for (const [suffix, method] of [['setup?id=studio&name=artist', 'GET'], ['setup', 'POST'], ['update', 'POST']]) {
    const path = `${catalog}/${suffix}`
    assert.equal(pathWithProfileScope(path, 'other', method), path)
    assert.equal(pathWithGlobalRemoteProfile(path, 'other', { globalRemote: true, requestMethod: method }), path)
  }
  assert.equal(pathWithProfileScope(`${catalog}/setup?id=studio`, 'other', 'GET'), `${catalog}/setup?id=studio&profile=other`)
  assert.equal(pathWithProfileScope('/api/profiles/p2/soul', 'default'), '/api/profiles/p2/soul')
  // Method-aware: PATCH/DELETE of a profile NAMED active/import/sessions names that profile.
  for (const [path, method] of [['/api/profiles/active', 'PATCH'], ['/api/profiles/import', 'DELETE'],
    ['/api/profiles/sessions', 'DELETE']]) {
    assert.equal(pathForRegistryBackendRequest(path, 'beta', { mode: 'local' }, method), path)
  }

  assert.equal(pathForRegistryBackendRequest('/api/profiles/active', 'beta', { mode: 'local' }, 'GET'),
    '/api/profiles/active?profile=beta')
})

test('registry model reads and writes retain each profile on a shared local backend', () => {
  for (const backend of [{ mode: 'local' }, { sharedPrimary: true }]) {
    for (const profile of ['research', 'default', 'research']) {
      for (const path of ['/api/model/info', '/api/model/options', '/api/model/set']) {
        assert.equal(pathForRegistryBackendRequest(path, profile, backend), `${path}?profile=${profile}`)
      }
    }
  }
})

// --- pathWithGlobalRemoteProfile ---

test('pathWithGlobalRemoteProfile appends profile in global remote mode', () => {
  assert.equal(
    pathWithGlobalRemoteProfile('/api/model/info', 'iris', {
      globalRemote: true,
      profileRemoteOverride: false
    }),
    '/api/model/info?profile=iris'
  )
})

test('pathWithGlobalRemoteProfile scopes the primary label because the dashboard launch home may differ', () => {
  assert.equal(
    pathWithGlobalRemoteProfile('/api/model/info', 'coder', {
      globalRemote: true,
      primaryProfile: 'coder',
      profileRemoteOverride: false
    }),
    '/api/model/info?profile=coder'
  )
})

test('pathWithGlobalRemoteProfile preserves existing query params', () => {
  assert.equal(
    pathWithGlobalRemoteProfile('/api/model/options?force=1', 'iris', {
      globalRemote: true,
      profileRemoteOverride: false
    }),
    '/api/model/options?force=1&profile=iris'
  )
})

test('pathWithGlobalRemoteProfile does not replace an explicit profile query', () => {
  assert.equal(
    pathWithGlobalRemoteProfile('/api/model/info?profile=default', 'iris', {
      globalRemote: true,
      profileRemoteOverride: false
    }),
    '/api/model/info?profile=default'
  )
})

test('pathWithGlobalRemoteProfile scopes a shared-host local path and skips per-profile remote overrides', () => {
  // Multiplex-only: the local profile now shares the host backend, so its
  // path must name the profile or the request reads the launch home.
  assert.equal(
    pathWithGlobalRemoteProfile('/api/model/info', 'iris', {
      globalRemote: false,
      profileRemoteOverride: false
    }),
    '/api/model/info?profile=iris'
  )
  assert.equal(
    pathWithGlobalRemoteProfile('/api/model/info', 'iris', {
      globalRemote: true,
      profileRemoteOverride: true
    }),
    '/api/model/info'
  )
})

test('pathWithGlobalRemoteProfile translates a desktop SSH alias in an explicit profile query', () => {
  assert.equal(
    pathWithGlobalRemoteProfile('/api/cron/jobs?profile=mara', 'mara', {
      globalRemote: false,
      profileRemoteOverride: true,
      backendProfile: 'default'
    }),
    '/api/cron/jobs?profile=default'
  )
})

test('pathWithGlobalRemoteProfile keeps the local label when a URL override has no mapping', () => {
  // Blank remoteProfile → the label itself is the scope (historical behavior).
  assert.equal(
    pathWithGlobalRemoteProfile('/api/cron/jobs?profile=gris', 'gris', {
      globalRemote: false,
      profileRemoteOverride: true,
      backendProfile: undefined
    }),
    '/api/cron/jobs?profile=gris'
  )
})

test('pathWithGlobalRemoteProfile preserves cross-profile selectors when translating an SSH alias', () => {
  const opts = {
    globalRemote: false,
    profileRemoteOverride: true,
    backendProfile: 'default'
  }

  assert.equal(pathWithGlobalRemoteProfile('/api/cron/jobs?profile=all', 'mara', opts), '/api/cron/jobs?profile=all')
  assert.equal(
    pathWithGlobalRemoteProfile('/api/cron/jobs?profile=worker', 'mara', opts),
    '/api/cron/jobs?profile=worker'
  )
})

// --- translateSelfProfileQuery (registry SSH-scoped hermes:api contract) ---

test('translateSelfProfileQuery rewrites the self-profile filter into the backend namespace', () => {
  assert.equal(
    translateSelfProfileQuery('/api/cron/jobs?profile=mara', 'mara', 'default'),
    '/api/cron/jobs?profile=default'
  )
  assert.equal(
    translateSelfProfileQuery('/api/cron/blueprints/instantiate?profile=mara', 'mara', 'default'),
    '/api/cron/blueprints/instantiate?profile=default'
  )
})

test('translateSelfProfileQuery rewrites sidebar recents_profile aliases for managed SSH', () => {
  assert.equal(
    translateSelfProfileQuery(
      '/api/profiles/sessions/sidebar?recents_profile=research&recents_limit=20&cron_limit=50&messaging_limit=100',
      'research',
      'remote-research'
    ),
    '/api/profiles/sessions/sidebar?recents_profile=remote-research&recents_limit=20&cron_limit=50&messaging_limit=100'
  )
})

test('translateSelfProfileQuery leaves cross-profile and unfiltered paths untouched', () => {
  assert.equal(translateSelfProfileQuery('/api/cron/jobs?profile=all', 'mara', 'default'), '/api/cron/jobs?profile=all')
  assert.equal(
    translateSelfProfileQuery('/api/profiles/sessions/sidebar?recents_profile=all', 'mara', 'default'),
    '/api/profiles/sessions/sidebar?recents_profile=all'
  )
  assert.equal(
    translateSelfProfileQuery('/api/cron/jobs?profile=worker', 'mara', 'default'),
    '/api/cron/jobs?profile=worker'
  )
  assert.equal(translateSelfProfileQuery('/api/cron/jobs', 'mara', 'default'), '/api/cron/jobs')
})

test('translateSelfProfileQuery no-ops when alias and backend profile agree or are missing', () => {
  assert.equal(translateSelfProfileQuery('/api/cron/jobs?profile=mara', 'mara', 'mara'), '/api/cron/jobs?profile=mara')
  assert.equal(translateSelfProfileQuery('/api/cron/jobs?profile=mara', 'mara', ''), '/api/cron/jobs?profile=mara')
  assert.equal(translateSelfProfileQuery('/api/cron/jobs?profile=mara', '', 'default'), '/api/cron/jobs?profile=mara')
})

test('pathWithGlobalRemoteProfile appends the profile scope on the shared host backend', () => {
  assert.equal(
    pathWithGlobalRemoteProfile('/api/config', 'iris', {
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'GET',
      requestPath: '/api/config'
    }),
    '/api/config?profile=iris'
  )
  assert.equal(
    pathWithGlobalRemoteProfile('/api/memory/reset', 'iris', {
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'POST',
      requestPath: '/api/memory/reset'
    }),
    '/api/memory/reset?profile=iris'
  )
  // Still ineligible: the managed-files routes act on host paths, not a profile home.
  assert.equal(
    pathWithGlobalRemoteProfile('/api/files/upload', 'iris', {
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'POST',
      requestPath: '/api/files/upload'
    }),
    '/api/files/upload'
  )
  // The profile-management family names its target in the path and must not
  // be self-scoped.
  assert.equal(
    pathWithGlobalRemoteProfile('/api/profiles/worker', 'iris', {
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'DELETE',
      requestPath: '/api/profiles/worker'
    }),
    '/api/profiles/worker'
  )
})

test('pathWithGlobalRemoteProfile skips empty profile/path safely', () => {
  assert.equal(
    pathWithGlobalRemoteProfile('/api/model/info', '', {
      globalRemote: true,
      profileRemoteOverride: false
    }),
    '/api/model/info'
  )
  assert.equal(
    pathWithGlobalRemoteProfile('', 'iris', {
      globalRemote: true,
      profileRemoteOverride: false
    }),
    ''
  )
})

// --- resolveProfileApiRequest ---

test('resolveProfileApiRequest keeps eligible local REST on the primary backend', () => {
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/config?view=desktop', {
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'GET'
    }),
    {
      backendProfile: null,
      requestPath: '/api/config?view=desktop&profile=iris'
    }
  )
})

test('resolveProfileApiRequest scopes read-only session probes without spawning a profile backend', () => {
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/sessions/stored-session?include_compacted=true', {
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'GET'
    }),
    {
      backendProfile: null,
      requestPath: '/api/sessions/stored-session?include_compacted=true&profile=iris'
    }
  )
})

test('resolveProfileApiRequest scopes destructive profile-owned routes to the shared backend', () => {
  // These handlers used to read the process home directly, so they had to ride a
  // per-profile backend. No per-profile backend exists any more, and they now take
  // `?profile=` and refuse an unnamed profile while several are served, so the
  // query param is what reaches the right home.
  for (const [method, path] of [
    ['POST', '/api/memory/reset'],
    ['POST', '/api/curator/run'],
    ['PUT', '/api/curator/paused'],
    ['POST', '/api/webhooks'],
    ['DELETE', '/api/webhooks/alerts'],
    ['DELETE', '/api/ops/hooks'],
    ['POST', '/api/ops/checkpoints/prune']
  ]) {
    assert.deepEqual(
      resolveProfileApiRequest('iris', path, {
        globalRemote: false,
        profileRemoteOverride: false,
        requestMethod: method
      }),
      { backendProfile: null, requestPath: `${path}?profile=iris` }
    )
  }
})

test('resolveProfileApiRequest keeps an unscopable mutating route on a process-scoped backend', () => {
  // The load-bearing half of the collapse: a route the server cannot scope has
  // nothing left but the backend process's own HERMES_HOME, so it must NOT fall
  // through to the shared primary. Live proof of the failure mode this pins:
  // `POST /api/memory/reset?profile=beta` on an unfixed server deleted ALPHA's
  // MEMORY.md and returned ok:true.
  for (const [method, path] of [
    ['POST', '/api/files/upload'],
    ['DELETE', '/api/files/managed'],
    // A hypothetical future route: the gate is derived from
    // localPrimaryRequestScope(), not from a hardcoded list, so an endpoint
    // nobody has taught `profile` is held back the day it is added.
    ['POST', '/api/not-a-real-route/destroy']
  ]) {
    assert.deepEqual(
      resolveProfileApiRequest('iris', path, {
        globalRemote: false,
        profileRemoteOverride: false,
        requestMethod: method
      }),
      { backendProfile: 'iris', requestPath: path },
      `${method} ${path} must keep its own backend`
    )
  }

  // ...and the gate is about SCOPE, not about the word "destructive": the same
  // unscopable paths read fine on the shared backend.
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/files/managed', {
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'GET'
    }),
    { backendProfile: null, requestPath: '/api/files/managed?profile=iris' }
  )
})

test('resolveProfileApiRequest leaves a body-scoped session write unqueried on the shared backend', () => {
  // PATCH /api/sessions/{id} reads its target DB from `body.profile`; the query
  // is ignored. apps/desktop/src/api/sessions.ts always names the owner in the
  // body (sessionWriteProfile), so this rides the shared host backend.
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/sessions/session-1', {
      globalRemote: false,
      profileRemoteOverride: false,
      requestMethod: 'PATCH'
    }),
    { backendProfile: null, requestPath: '/api/sessions/session-1' }
  )
})

test('resolveProfileApiRequest uses exact method and path eligibility for mixed families', () => {
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/skills', {
      requestMethod: 'GET'
    }),
    { backendProfile: null, requestPath: '/api/skills?profile=iris' }
  )
  // Only `GET /api/skills` is eligible: the exact method matters, and an
  // unlisted mutating method keeps its own process-scoped backend.
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/skills', {
      requestMethod: 'POST'
    }),
    { backendProfile: 'iris', requestPath: '/api/skills' }
  )
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/config/defaults', {
      requestMethod: 'GET'
    }),
    { backendProfile: null, requestPath: '/api/config/defaults?profile=iris' }
  )
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/model/recommended-default?provider=nous', {
      requestMethod: 'GET'
    }),
    {
      backendProfile: null,
      requestPath: '/api/model/recommended-default?provider=nous&profile=iris'
    }
  )
})

test('resolveProfileApiRequest scopes complete safe families according to their contracts', () => {
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/tools/toolsets/image_gen/config', {
      requestMethod: 'GET'
    }),
    {
      backendProfile: null,
      requestPath: '/api/tools/toolsets/image_gen/config?profile=iris'
    }
  )
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/profiles/worker', {
      requestMethod: 'DELETE'
    }),
    {
      backendProfile: null,
      requestPath: '/api/profiles/worker'
    }
  )
})

test('resolveProfileApiRequest keeps gateway lifecycle verbs on the primary with the profile scope', () => {
  // A local sub-profile's gateway verbs must reach a backend that (a) receives
  // `?profile=X` so the handler can answer "served by the multiplexer" (409 /
  // restart the multiplexer) and (b) is the backend the gateway-restart status
  // poll asks. A pooled `--profile X serve` gets neither: unscoped, it spawned a
  // `-p X gateway restart` that exited 78 while the primary-routed poll read
  // "no such action" as success.
  for (const verb of ['restart', 'start', 'stop']) {
    assert.deepEqual(resolveProfileApiRequest('iris', `/api/gateway/${verb}`, { requestMethod: 'POST' }), {
      backendProfile: null,
      requestPath: `/api/gateway/${verb}?profile=iris`
    })
  }

  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/actions/gateway-restart/status?lines=200', { requestMethod: 'GET' }),
    { backendProfile: null, requestPath: '/api/actions/gateway-restart/status?lines=200&profile=iris' }
  )
})

test('resolveProfileApiRequest routes action-status polls with the action-spawning routes', () => {
  // /api/actions/{name}/status must land on the SAME backend as the endpoints
  // that spawn actions (skills hub install/uninstall/update):
  // _spawn_hermes_action registers the dynamic action name only in
  // the spawning process. Splitting the pair 404s the poll with
  // "Unknown action: skills-install-<slug>-<hash>".
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/actions/skills-install-ascii-art-dd7bccf1/status?lines=200', {
      requestMethod: 'GET'
    }),
    {
      backendProfile: null,
      requestPath: '/api/actions/skills-install-ascii-art-dd7bccf1/status?lines=200&profile=iris'
    }
  )
  // The spawn side (hub install) and the poll side must agree on the backend.
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/skills/hub/install', {
      requestMethod: 'POST'
    }),
    { backendProfile: null, requestPath: '/api/skills/hub/install?profile=iris' }
  )
})

test('resolveProfileApiRequest preserves remote routing precedence', () => {
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/memory/reset', {
      globalRemote: true,
      profileRemoteOverride: false,
      requestMethod: 'POST'
    }),
    {
      backendProfile: null,
      requestPath: '/api/memory/reset?profile=iris'
    }
  )
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/config', {
      globalRemote: true,
      profileRemoteOverride: true,
      requestMethod: 'GET'
    }),
    {
      backendProfile: 'iris',
      requestPath: '/api/config'
    }
  )
})

test('resolveProfileApiRequest keeps a stored local profile off a remote primary', () => {
  assert.deepEqual(
    resolveProfileApiRequest('iris', '/api/config', {
      primaryRemoteActive: true,
      ownEntry: true,
      requestMethod: 'GET'
    }),
    {
      backendProfile: 'iris',
      requestPath: '/api/config'
    }
  )
})

// --- normalizeRemoteBaseUrl ---

test('normalizeRemoteBaseUrl strips trailing slashes, hash, and query', () => {
  assert.equal(normalizeRemoteBaseUrl('https://gw.example.com/'), 'https://gw.example.com')
  assert.equal(normalizeRemoteBaseUrl('https://gw.example.com/hermes/'), 'https://gw.example.com/hermes')
  assert.equal(normalizeRemoteBaseUrl('https://gw.example.com/hermes?x=1#frag'), 'https://gw.example.com/hermes')
})

test('normalizeRemoteBaseUrl rejects empty input', () => {
  assert.throws(() => normalizeRemoteBaseUrl(''), /required/)
  assert.throws(() => normalizeRemoteBaseUrl('   '), /required/)
})

test('normalizeRemoteBaseUrl rejects non-http(s) protocols', () => {
  assert.throws(() => normalizeRemoteBaseUrl('ftp://host'), /http:\/\/ or https:\/\//)
  assert.throws(() => normalizeRemoteBaseUrl('file:///etc/passwd'), /http:\/\/ or https:\/\//)
})

test('normalizeRemoteBaseUrl rejects garbage', () => {
  assert.throws(() => normalizeRemoteBaseUrl('not a url'), /not valid/)
})

test('normalizeRemoteBaseUrl auto-prepends http:// for scheme-less host:port input', () => {
  assert.equal(normalizeRemoteBaseUrl('100.64.0.1:9119'), 'http://100.64.0.1:9119')
  assert.equal(normalizeRemoteBaseUrl('mini.tailnet-1234.ts.net:9119'), 'http://mini.tailnet-1234.ts.net:9119')
  assert.equal(normalizeRemoteBaseUrl('localhost:9119'), 'http://localhost:9119')
  assert.equal(normalizeRemoteBaseUrl('gw.example.com'), 'http://gw.example.com')
  assert.equal(normalizeRemoteBaseUrl('gw.example.com/hermes/'), 'http://gw.example.com/hermes')
})

test('normalizeRemoteBaseUrl still rejects explicit non-http(s) schemes after scheme-less handling', () => {
  assert.throws(() => normalizeRemoteBaseUrl('ws://host:9119'), /http:\/\/ or https:\/\//)
  assert.throws(() => normalizeRemoteBaseUrl('ftp://host:21'), /http:\/\/ or https:\/\//)
})

// --- buildGatewayWsUrl (token) ---

test('buildGatewayWsUrl uses wss for https and bakes the token', () => {
  assert.equal(buildGatewayWsUrl('https://gw.example.com', 'tok123'), 'wss://gw.example.com/api/ws?token=tok123')
})

test('buildGatewayWsUrl uses ws for http', () => {
  assert.equal(buildGatewayWsUrl('http://127.0.0.1:9119', 'abc'), 'ws://127.0.0.1:9119/api/ws?token=abc')
})

test('buildGatewayWsUrl honors a path prefix', () => {
  assert.equal(buildGatewayWsUrl('https://host/hermes', 't'), 'wss://host/hermes/api/ws?token=t')
})

test('buildGatewayWsUrl url-encodes the token', () => {
  assert.equal(buildGatewayWsUrl('https://host', 'a/b c+d'), 'wss://host/api/ws?token=a%2Fb%20c%2Bd')
})

// --- buildGatewayWsUrlWithTicket (oauth) ---

test('buildGatewayWsUrlWithTicket uses ?ticket= not ?token=', () => {
  const url = buildGatewayWsUrlWithTicket('https://gw.example.com/hermes', 'tkt-9')
  assert.equal(url, 'wss://gw.example.com/hermes/api/ws?ticket=tkt-9')
  assert.ok(!url.includes('token='))
})

test('buildGatewayWsUrlWithTicket url-encodes the ticket', () => {
  assert.equal(buildGatewayWsUrlWithTicket('https://host', 'a+b/c'), 'wss://host/api/ws?ticket=a%2Bb%2Fc')
})

// --- authModeFromStatus ---

test('authModeFromStatus: a gate with only a session token is token auth (#167625)', () => {
  // A gated gateway whose registered provider is a provisioned credential
  // (session-token) advertises no interactive sign-in flow: its only usable
  // credential is a session token, so callers must not mint an OAuth ticket
  // against it.
  assert.equal(
    authModeFromStatus({ auth_required: true, auth_flows: ['cookie'], auth_providers: ['session-token'] }),
    'token'
  )
  assert.equal(
    authModeFromStatus({
      auth_required: true,
      auth_flows: ['cookie'],
      auth_providers: ['drain-secret', 'session-token']
    }),
    'token'
  )
})

test('authModeFromStatus: interactive flows and legacy bodies stay oauth', () => {
  assert.equal(
    authModeFromStatus({ auth_required: true, auth_flows: ['cookie', 'native_pkce'], auth_providers: ['nous'] }),
    'oauth'
  )
  // v0.19.1 to v0.20.1 omit native_pkce for a username/password gateway.
  assert.equal(authModeFromStatus({ auth_required: true, auth_flows: ['cookie'], auth_providers: ['basic'] }), 'oauth')
  // Older gateways did not advertise flows; keep the strict mapping.
  assert.equal(authModeFromStatus({ auth_required: true, auth_providers: ['nous'] }), 'oauth')
  // Malformed (non-array) flows also keep the strict mapping.
  assert.equal(
    authModeFromStatus({ auth_required: true, auth_flows: 'cookie', auth_providers: ['session-token'] }),
    'oauth'
  )
})

// --- resolveAuthMode ---

test('resolveAuthMode: explicit input wins over existing', () => {
  assert.equal(resolveAuthMode('oauth', 'token'), 'oauth')
  assert.equal(resolveAuthMode('token', 'oauth'), 'token')
})

test('resolveAuthMode: falls back to existing when input absent', () => {
  assert.equal(resolveAuthMode(undefined, 'oauth'), 'oauth')
  assert.equal(resolveAuthMode(undefined, 'token'), 'token')
  assert.equal(resolveAuthMode('', 'oauth'), 'oauth')
})

test('resolveAuthMode: defaults to token when nothing is set', () => {
  assert.equal(resolveAuthMode(undefined, undefined), 'token')
  assert.equal(resolveAuthMode(null, null), 'token')
})

test('resolveAuthMode: ignores unknown values, defaults to token', () => {
  assert.equal(resolveAuthMode('bogus', 'also-bogus'), 'token')
})

// --- cookiesHaveSession ---

test('cookiesHaveSession detects the bare access-token cookie', () => {
  assert.equal(cookiesHaveSession([{ name: 'hermes_session_at', value: 'x' }]), true)
})

test('cookiesHaveSession detects the __Host- and __Secure- prefixed variants', () => {
  assert.equal(cookiesHaveSession([{ name: '__Host-hermes_session_at', value: 'x' }]), true)
  assert.equal(cookiesHaveSession([{ name: '__Secure-hermes_session_at', value: 'x' }]), true)
})

test('cookiesHaveSession is false for an empty value', () => {
  assert.equal(cookiesHaveSession([{ name: 'hermes_session_at', value: '' }]), false)
})

test('cookiesHaveSession ignores unrelated cookies (AT-only by design)', () => {
  // cookiesHaveSession is deliberately access-token-only — a lone RT cookie
  // is NOT an access token, so this returns false. Connectivity callers must
  // use cookiesHaveLiveSession instead (see below).
  assert.equal(cookiesHaveSession([{ name: 'hermes_session_rt', value: 'x' }]), false)
  assert.equal(cookiesHaveSession([{ name: 'other', value: 'x' }]), false)
})

test('cookiesHaveSession handles non-arrays', () => {
  assert.equal(cookiesHaveSession(null), false)
  assert.equal(cookiesHaveSession(undefined), false)
  assert.equal(cookiesHaveSession([]), false)
})

test('a gateway Webapp signs in with cookies named for its gateway, and they count as a session', () => {
  // Cookies are not scoped to a port, so the gateway's Webapp names its login cookies
  // hermes_session_at_<gateway> and hermes_session_rt_<gateway>; the dashboard keeps the bare names.
  const gateway = '0123456789abcdef'
  assert.equal(cookiesHaveSession([{ name: `hermes_session_at_${gateway}`, value: 'x' }]), true)
  assert.equal(cookiesHaveSession([{ name: `__Host-hermes_session_at_${gateway}`, value: 'x' }]), true)
  assert.equal(cookiesHaveSession([{ name: `hermes_session_rt_${gateway}`, value: 'x' }]), false)
  assert.equal(cookiesHaveLiveSession([{ name: `__Secure-hermes_session_rt_${gateway}`, value: 'x' }]), true)
  assert.equal(cookiesHaveSession([{ name: 'hermes_session_at_other', value: 'x' }]), false)
  assert.equal(cookiesHaveLiveSession([{ name: `hermes_webapp_signin_${gateway}`, value: 'x' }]), false)
})

// --- cookiesHaveLiveSession (AT or RT — the connectivity check) ---

test('cookiesHaveLiveSession is true for a live access-token cookie', () => {
  assert.equal(cookiesHaveLiveSession([{ name: 'hermes_session_at', value: 'x' }]), true)
  assert.equal(cookiesHaveLiveSession([{ name: '__Host-hermes_session_at', value: 'x' }]), true)
  assert.equal(cookiesHaveLiveSession([{ name: '__Secure-hermes_session_at', value: 'x' }]), true)
})

test('cookiesHaveLiveSession is true for an RT cookie even with NO access-token cookie', () => {
  // This is the bug-fix case: the AT cookie has lapsed (dropped from the jar)
  // but the 24h RT cookie is still alive. The session is still connectable —
  // the gateway rotates a fresh AT from the RT on the next request.
  assert.equal(cookiesHaveLiveSession([{ name: 'hermes_session_rt', value: 'x' }]), true)
  assert.equal(cookiesHaveLiveSession([{ name: '__Host-hermes_session_rt', value: 'x' }]), true)
  assert.equal(cookiesHaveLiveSession([{ name: '__Secure-hermes_session_rt', value: 'x' }]), true)
})

test('cookiesHaveLiveSession is false for empty values', () => {
  assert.equal(cookiesHaveLiveSession([{ name: 'hermes_session_at', value: '' }]), false)
  assert.equal(cookiesHaveLiveSession([{ name: 'hermes_session_rt', value: '' }]), false)
  assert.equal(
    cookiesHaveLiveSession([
      { name: 'hermes_session_at', value: '' },
      { name: 'hermes_session_rt', value: '' }
    ]),
    false
  )
})

test('cookiesHaveLiveSession is false for unrelated cookies and non-arrays', () => {
  assert.equal(cookiesHaveLiveSession([{ name: 'other', value: 'x' }]), false)
  assert.equal(cookiesHaveLiveSession(null), false)
  assert.equal(cookiesHaveLiveSession(undefined), false)
  assert.equal(cookiesHaveLiveSession([]), false)
})

// --- tokenPreview ---

test('tokenPreview returns null for empty', () => {
  assert.equal(tokenPreview(''), null)
  assert.equal(tokenPreview(null), null)
})

test('tokenPreview returns set for short tokens', () => {
  assert.equal(tokenPreview('12345678'), 'set')
})

test('tokenPreview returns a masked suffix for long tokens', () => {
  assert.equal(tokenPreview('abcdefghijklmnop'), '...klmnop')
})

// --- resolveTestWsUrl ---
//
// The "Test remote" button must exercise the same WS transport the app uses,
// and must FAIL (not skip) when an OAuth session can't mint a ws-ticket — that
// is the exact false-positive PR #39098 set out to eliminate.

test('resolveTestWsUrl (token mode) builds a ?token= URL the WS probe can use', async () => {
  const url = await resolveTestWsUrl('https://gw.example.com', 'token', 'tok123')
  assert.equal(url, 'wss://gw.example.com/api/ws?token=tok123')
})

test('resolveTestWsUrl (token mode, no token) returns null — genuine skip', async () => {
  assert.equal(await resolveTestWsUrl('https://gw.example.com', 'token', null), null)
})

test('resolveTestWsUrl (oauth, mint ok) builds a ?ticket= URL', async () => {
  const url = await resolveTestWsUrl('https://gw.example.com', 'oauth', null, {
    mintTicket: async () => 'tkt-9'
  })

  assert.equal(url, 'wss://gw.example.com/api/ws?ticket=tkt-9')
})

test('resolveTestWsUrl (oauth, auth rejected) requests sign-in and does not skip WS validation', async () => {
  const cause = Object.assign(new Error('ticket mint failed'), { statusCode: 401 })

  await assert.rejects(
    () =>
      resolveTestWsUrl('https://gw.example.com', 'oauth', null, {
        mintTicket: async () => {
          throw cause
        }
      }),
    (err: any) => {
      // Actionable, points the user at re-auth, and preserves the cause + flag
      // the boot overlay uses to offer a sign-in prompt.
      assert.match(err.message, /WebSocket ticket/i)
      assert.match(err.message, /sign in again/i)
      assert.equal(err.needsOauthLogin, true)
      assert.ok(err.cause instanceof Error)

      return true
    }
  )
})

test('resolveTestWsUrl (oauth, stale app bearer) names the app token, not the server OAuth session', async () => {
  const staleBearer = 'stale-app-bearer-do-not-log'

  const cause = await mintGatewayWsTicket('https://gw.example.com', {
    ensureNativeAccessToken: async () => staleBearer,
    fetchJson: async (_url, _token, options) => {
      assert.equal(options.bearer, staleBearer)
      throw httpStatusError(401, JSON.stringify({ reason: 'invalid_or_expired_session' }))
    },
    fetchJsonViaOauthSession: async () => {
      throw httpStatusError(401, JSON.stringify({ reason: 'no_cookie' }))
    }
  }).catch((error: unknown) => error)

  await assert.rejects(
    () =>
      resolveTestWsUrl('https://gw.example.com', 'oauth', null, {
        mintTicket: async () => {
          throw cause
        }
      }),
    (err: any) => {
      assert.match(err.message, /app token is invalid/i)
      assert.match(err.message, /saved gateway bearer/i)
      assert.doesNotMatch(err.message, /oauth session/i)
      assert.doesNotMatch(err.message, /re-authenticate/i)
      assert.equal(err.message.includes(staleBearer), false)
      assert.equal(err.needsOauthLogin, true)

      return true
    }
  )
})

test('resolveTestWsUrl (oauth, transport failure) remains a retryable connection error', async () => {
  const cause = new Error('socket timed out')

  await assert.rejects(
    () =>
      resolveTestWsUrl('https://gw.example.com', 'oauth', null, {
        mintTicket: async () => {
          throw cause
        }
      }),
    (err: any) => {
      assert.match(err.message, /could not mint a WebSocket ticket/i)
      assert.equal(err.needsOauthLogin, undefined)
      assert.equal(err.cause, cause)

      return true
    }
  )
})

test('gateway ticket failures classify only explicit auth rejection statuses as reauth', () => {
  assert.equal(isGatewayAuthRejection({ statusCode: 401 }), true)
  assert.equal(isGatewayAuthRejection({ statusCode: 403 }), true)
  assert.equal(isGatewayAuthRejection({ needsOauthLogin: true }), true)
  assert.equal(isGatewayAuthRejection({ statusCode: 500 }), false)
  assert.equal(isGatewayAuthRejection(new Error('network timeout')), false)

  const serverFailure = gatewayTicketFailure(new Error('network timeout'), 'sign in', 'retry connection') as any
  assert.equal(serverFailure.message, 'retry connection')
  assert.equal(serverFailure.needsOauthLogin, undefined)
})

test('withTransientRetries retries transport blips but not auth rejections', async () => {
  const sleeps: number[] = []
  let transportAttempts = 0

  const ticket = await withTransientRetries(
    async () => {
      transportAttempts += 1

      if (transportAttempts < 3) {
        throw Object.assign(new Error('500: unavailable'), { statusCode: 500 })
      }

      return 'tkt-ok'
    },
    {
      delaysMs: [10, 10],
      sleep: async (ms: number) => {
        sleeps.push(ms)
      }
    }
  )

  assert.equal(ticket, 'tkt-ok')
  assert.equal(transportAttempts, 3)
  assert.deepEqual(sleeps, [10, 10])

  let authAttempts = 0
  await assert.rejects(
    () =>
      withTransientRetries(
        async () => {
          authAttempts += 1
          throw Object.assign(new Error('401: rejected'), { statusCode: 401 })
        },
        {
          delaysMs: [10],
          sleep: async () => undefined
        }
      ),
    (err: any) => {
      assert.equal(err.statusCode, 401)

      return true
    }
  )
  assert.equal(authAttempts, 1)
})

test('gateway WS URL IPC result serializes success and the auth-vs-transport matrix', async () => {
  assert.deepEqual(await gatewayWsUrlIpcResult(async () => 'wss://gateway.example.com/api/ws?ticket=fresh'), {
    hermesIpc: 'ok',
    value: { ok: true, wsUrl: 'wss://gateway.example.com/api/ws?ticket=fresh' }
  })

  for (const statusCode of [401, 403]) {
    const error = Object.assign(new Error(`${statusCode}: rejected`), { statusCode })

    assert.deepEqual(await gatewayWsUrlIpcResult(async () => Promise.reject(error)), {
      hermesIpc: 'ok',
      value: { error: `${statusCode}: rejected`, needsOauthLogin: true, ok: false }
    })
  }

  for (const error of [
    Object.assign(new Error('500: unavailable'), { statusCode: 500 }),
    new Error('Timed out connecting to Hermes backend after 8000ms'),
    Object.assign(new Error('socket reset'), { code: 'ECONNRESET' })
  ]) {
    assert.deepEqual(await gatewayWsUrlIpcResult(async () => Promise.reject(error)), {
      hermesIpc: 'ok',
      value: { error: error.message, ok: false }
    })
  }
})

test('gatewayTicketFailure preserves a structured 503 statusCode as a transport failure', () => {
  const source = new Error('upstream unavailable') as any
  source.statusCode = 503

  const wrapped = gatewayTicketFailure(source, 'auth message', 'transport message')

  assert.equal(wrapped.message, 'transport message')
  assert.equal((wrapped as any).statusCode, 503)
  assert.equal((wrapped as any).needsOauthLogin, undefined)
  assert.equal((wrapped as any).cause, source)
})

test('gatewayTicketFailure only copies an integer statusCode, not a message prefix', () => {
  // A legacy "503: ..." message carries no structured statusCode; the Cloud
  // classifier (makeNousCloudBackendDownError) handles the prefix at the mint
  // boundary. The wrapper must not invent an integer from the message.
  const source = new Error('503: Service Unavailable') as any

  const wrapped = gatewayTicketFailure(source, 'auth message', 'transport message')

  assert.equal((wrapped as any).statusCode, undefined)
  assert.equal((wrapped as any).needsOauthLogin, undefined)
})

test('FIX #95701: a confirmed 401/403 ticket rejection is tagged isReauthRequired so startHermes latches it', () => {
  for (const statusCode of [401, 403]) {
    const source = Object.assign(new Error(`${statusCode}: rejected`), { statusCode })
    const wrapped = gatewayTicketFailure(source, 'auth copy', 'transport copy') as any

    assert.equal(wrapped.message, 'auth copy')
    assert.equal(wrapped.needsOauthLogin, true)
    assert.equal(wrapped.isReauthRequired, true, `a ${statusCode} mint rejection cannot self-heal`)
    assert.equal(wrapped.statusCode, statusCode)
  }

  // A pre-tagged rejection (needsOauthLogin from an upstream classifier) is
  // confirmed the same way.
  const tagged = gatewayTicketFailure({ needsOauthLogin: true }, 'auth copy', 'transport copy') as any
  assert.equal(tagged.isReauthRequired, true)
})

test('FIX #95701: transport and server failures at the ticket mint stay retryable — never reauth', () => {
  for (const source of [
    Object.assign(new Error('503: unavailable'), { statusCode: 503 }),
    new Error('Timed out connecting to Hermes backend after 8000ms'),
    Object.assign(new Error('read ECONNRESET'), { code: 'ECONNRESET' })
  ]) {
    const wrapped = gatewayTicketFailure(source, 'auth copy', 'transport copy') as any

    assert.equal(wrapped.message, 'transport copy')
    assert.equal(wrapped.needsOauthLogin, undefined)
    assert.equal(wrapped.isReauthRequired, undefined)
  }
})

test('non-auth 4xx is a terminal rejection, not a transport blip', () => {
  assert.equal(isGatewayTerminalRejection({ statusCode: 400 }), true)
  assert.equal(isGatewayTerminalRejection({ statusCode: 404 }), true)
  assert.equal(isGatewayTerminalRejection({ statusCode: 422 }), true)

  // 401/403 stay on the existing sign-in-again path.
  assert.equal(isGatewayTerminalRejection({ statusCode: 401 }), false)
  assert.equal(isGatewayTerminalRejection({ statusCode: 403 }), false)
  assert.equal(isGatewayTerminalRejection({ needsOauthLogin: true }), false)

  // Retryable 4xx, 5xx, and transport failures stay untouched.
  assert.equal(isGatewayTerminalRejection({ statusCode: 408 }), false)
  assert.equal(isGatewayTerminalRejection({ statusCode: 425 }), false)
  assert.equal(isGatewayTerminalRejection({ statusCode: 429 }), false)
  assert.equal(isGatewayTerminalRejection({ statusCode: 500 }), false)
  assert.equal(isGatewayTerminalRejection({ statusCode: 503 }), false)
  assert.equal(isGatewayTerminalRejection(new Error('network timeout')), false)
})

test('gatewayErrorDetail unwraps and consistently caps JSON and raw gateway errors', () => {
  assert.equal(
    gatewayErrorDetail(httpStatusError(404, '{"detail":"Unknown provider: \'\'"}')),
    "Unknown provider: ''"
  )
  assert.equal(gatewayErrorDetail(httpStatusError(400, '{"error":"bad request"}')), 'bad request')
  assert.equal(
    gatewayErrorDetail(httpStatusError(422, '{"detail":[{"loc":["body","code"],"msg":"field required"}]}')),
    '[{"loc":["body","code"],"msg":"field required"}]'
  )
  assert.equal(gatewayErrorDetail(httpStatusError(404, 'Not Found')), 'Not Found')
  assert.equal(gatewayErrorDetail(new Error('404: ')), '')
  assert.equal(gatewayErrorDetail(undefined), '')

  // Both raw text and JSON string details are capped at 200 chars + ellipsis.
  const longRaw = gatewayErrorDetail(httpStatusError(500, 'x'.repeat(400)))
  assert.equal(longRaw.length, 201)
  assert.ok(longRaw.endsWith('…'))

  const longJson = gatewayErrorDetail(httpStatusError(400, JSON.stringify({ detail: 'y'.repeat(400) })))
  assert.equal(longJson.length, 201)
  assert.ok(longJson.endsWith('…'))
})

test('terminal ticket rejection surfaces HTTP detail through resolveRemoteOauthTicket and IPC envelope', async () => {
  const rejection = httpStatusError(404, '{"detail":"WebSocket tickets disabled"}')

  await assert.rejects(
    () =>
      resolveRemoteOauthTicket('https://gateway.example.com', {}, {
        hasNativeSession: () => true,
        mintGatewayWsTicket: async () => {
          throw rejection
        }
      }),
    (err: any) => {
      assert.equal(err.message, 'Remote gateway rejected the request (HTTP 404): WebSocket tickets disabled')
      assert.equal(err.statusCode, 404)
      assert.equal(err.needsOauthLogin, undefined)
      assert.equal(err.isReauthRequired, undefined)
      assert.equal(err.cause, rejection)
      return true
    }
  )

  const ipc = await gatewayWsUrlIpcResult(async () => {
    await resolveRemoteOauthTicket('https://gateway.example.com', {}, {
      hasNativeSession: () => true,
      mintGatewayWsTicket: async () => {
        throw rejection
      }
    })
    return 'wss://gateway.example.com/ws'
  })

  assert.deepEqual(ipc, {
    hermesIpc: 'ok',
    value: {
      error: 'Remote gateway rejected the request (HTTP 404): WebSocket tickets disabled',
      ok: false
    }
  })
})
