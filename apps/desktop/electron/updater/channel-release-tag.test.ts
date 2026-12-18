import { createHash } from 'node:crypto'

import { describe, expect, test } from 'vitest'

import type { ActiveChannel, ChannelManifest, RetiredChannel } from './channel-protocol'
import {
  DEFAULT_CHANNEL_PUBLIC_BASE,
  extractWindowsQuadFromPackageFullName,
  resolveChannelReleaseTag,
  windowsVersionMatches
} from './channel-release-tag'

interface MockResponseSpec {
  body: string
  status?: number
  responseUrl?: string
}

interface ChannelFixture {
  record: ActiveChannel
  manifest: ChannelManifest
  responses: Map<string, MockResponseSpec>
  requests: string[]
  fetch: typeof fetch
  publish: () => void
}

function makeResponse(spec: MockResponseSpec, requestUrl: string): Response {
  const res = new Response(spec.body, {
    status: spec.status ?? 200,
    headers: { 'Content-Type': 'application/json' }
  })
  Object.defineProperty(res, 'url', { value: spec.responseUrl ?? requestUrl })

  return res
}

function createFixture(overrides?: {
  channel?: string
  policy?: ActiveChannel['policy']
  version?: string
  sourceVersion?: string
  windowsVersion?: string
  releaseTag?: string
  publicBase?: string
}): ChannelFixture {
  const channel = overrides?.channel ?? 'stable'
  const policy = overrides?.policy ?? 'stable-release'
  const version = overrides?.version ?? '1.0.7'
  const sourceVersion = overrides?.sourceVersion ?? '1.0.7'
  const windowsVersion = overrides?.windowsVersion ?? '1.0.7.0'
  const publicBase = overrides?.publicBase ?? DEFAULT_CHANNEL_PUBLIC_BASE
  const buildId = 'c'.repeat(32)
  const prefix = `releases/channel-builds/${buildId}/`

  const identity = {
    token: '1234567890abcdef',
    displayName: 'Hermes',
    appId: 'chat.nous.hermes',
    appNamePascal: 'Hermes',
    artifactNamePascal: 'Hermes',
    cliName: 'hermes',
    windowsExecutableName: 'Hermes.exe',
    msixAppIdWithOrg: 'NousResearch.Hermes'
  }

  const releaseTag = overrides && 'releaseTag' in overrides ? overrides.releaseTag : 'v1.0.7'

  const manifest: ChannelManifest = {
    schema: 1,
    request: {
      schema: 1,
      buildId,
      channel,
      sequence: 2,
      repository: 'NousResearch/hermes-agent',
      commit: 'b'.repeat(40),
      sourceVersion,
      version,
      windowsVersion,
      publicBase,
      bundleEnv: {},
      identity,
      ...(releaseTag !== undefined ? { releaseTag } : {})
    },
    packages: [
      {
        platform: 'win32',
        arch: 'x64',
        variant: 'bundled',
        version: windowsVersion,
        identity: identity.msixAppIdWithOrg,
        publisher: 'CN=Nous Research',
        artifact: { key: `${prefix}win32/Hermes.msixbundle`, sha256: 'd'.repeat(64), size: 100 },
        feed: { key: `${prefix}win32/stable.appinstaller`, channel: 'stable' }
      }
    ]
  }

  const record: ActiveChannel = {
    schema: 1,
    name: channel,
    repository: 'NousResearch/hermes-agent',
    policy,
    state: 'active',
    revision: 2,
    nextSequence: 3,
    identity,
    head: { buildId, sequence: 2, manifestKey: `${prefix}build.json`, sha256: '' }
  }

  const responses = new Map<string, MockResponseSpec>()
  const requests: string[] = []

  const publish = (): void => {
    const manifestBody = JSON.stringify(manifest)

    if (record.head) {
      record.head.sha256 = createHash('sha256').update(manifestBody).digest('hex')
      responses.set(`${publicBase}/${record.head.manifestKey}`, { body: manifestBody })
    }

    responses.set(`${publicBase}/releases/channels/${record.name}.json`, { body: JSON.stringify(record) })
  }

  publish()

  const fakeFetch: typeof fetch = async (input): Promise<Response> => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url
    requests.push(url)
    const spec = responses.get(url)

    return spec ? makeResponse(spec, url) : makeResponse({ body: 'missing', status: 404 }, url)
  }

  return { record, manifest, responses, requests, fetch: fakeFetch, publish }
}

describe('extractWindowsQuadFromPackageFullName', (): void => {
  test('matches expected identity case-insensitively and skips earlier optional packages', (): void => {
    const packages = [
      'NousResearch.Hermes.Optional_9.9.9.0_x64__abc1234567890',
      'nousresearch.hermes_1.0.7.0_x64__abc1234567890',
      'NousResearch.Hermes_2.0.0.0_arm64__abc1234567890'
    ]

    expect(extractWindowsQuadFromPackageFullName(packages, 'NousResearch.Hermes')).toBe('1.0.7.0')
    expect(extractWindowsQuadFromPackageFullName(packages)).toBe('9.9.9.0')
  })

  test('returns null when matching identity is missing or entries are malformed', (): void => {
    const packages = [
      'not-a-package',
      'NousResearch.Hermes_1.0.7_x64__abc1234567890',
      'NousResearch.Hermes_1.0.7.0_x64__short',
      'NousResearch.Hermes_1.0.7.0_x64__UPPERCASE1234',
      'Other.App_1.0.7.0_x64__abc1234567890'
    ]

    expect(extractWindowsQuadFromPackageFullName(packages, 'NousResearch.Hermes')).toBeNull()
    expect(extractWindowsQuadFromPackageFullName(packages.slice(0, 4))).toBeNull()
  })
})

describe('windowsVersionMatches', (): void => {
  test('compares exact 4-part quads and handles leading zeros', (): void => {
    expect(windowsVersionMatches('1.0.7.0', '1.0.7.0')).toBe(true)
    expect(windowsVersionMatches('01.00.07.00', '1.0.7.0')).toBe(true)
    expect(windowsVersionMatches('1.0.7.1', '1.0.7.0')).toBe(false)
  })

  test('ignores the 4th segment when ignoreRevision is true', (): void => {
    expect(windowsVersionMatches('1.0.7.5', '1.0.7.0', true)).toBe(true)
    expect(windowsVersionMatches('1.0.6.0', '1.0.7.0', true)).toBe(false)
  })

  test('returns false for invalid, null, or undefined inputs', (): void => {
    expect(windowsVersionMatches('1.0.7', '1.0.7.0')).toBe(false)
    expect(windowsVersionMatches('1.0.7.0', '1.0.7')).toBe(false)
    expect(windowsVersionMatches('1.0.7.x', '1.0.7.0')).toBe(false)
    expect(windowsVersionMatches('1.0.7.0', null)).toBe(false)
    expect(windowsVersionMatches('1.0.7.0', undefined)).toBe(false)
  })
})

describe('resolveChannelReleaseTag', (): void => {
  test('resolves stable release tag when Windows quad matches', async (): Promise<void> => {
    const f = createFixture()

    await expect(
      resolveChannelReleaseTag({ channel: 'stable', windowsVersion: '1.0.7.0', fetch: f.fetch })
    ).resolves.toBe('v1.0.7')
  })

  test('resolves canary release tag when Windows quad matches', async (): Promise<void> => {
    const f = createFixture({
      channel: 'canary',
      policy: 'canary-release',
      version: '1.0.6+canary.20261218T064609Z',
      sourceVersion: '1.0.6',
      windowsVersion: '1.0.6.42',
      releaseTag: 'canary.20261218T064609Z-v1.0.6'
    })

    await expect(
      resolveChannelReleaseTag({ channel: 'canary', windowsVersion: '1.0.6.42', fetch: f.fetch })
    ).resolves.toBe('canary.20261218T064609Z-v1.0.6')
  })

  test('matches Store updates when only the 4th segment differs and ignoreWindowsRevision is true', async (): Promise<void> => {
    const f = createFixture()

    await expect(
      resolveChannelReleaseTag({
        channel: 'stable',
        windowsVersion: '1.0.7.3',
        ignoreWindowsRevision: true,
        fetch: f.fetch
      })
    ).resolves.toBe('v1.0.7')
  })

  test('returns null when Windows quad lags or mismatches', async (): Promise<void> => {
    const f = createFixture()

    await expect(
      resolveChannelReleaseTag({ channel: 'stable', windowsVersion: '1.0.6.0', fetch: f.fetch })
    ).resolves.toBeNull()
    await expect(
      resolveChannelReleaseTag({ channel: 'stable', windowsVersion: '1.0.7.1', fetch: f.fetch })
    ).resolves.toBeNull()
  })

  test('strips trailing /releases from publicBase', async (): Promise<void> => {
    const customBase = 'https://assets.example.com'
    const f = createFixture({ publicBase: customBase })

    await expect(
      resolveChannelReleaseTag({
        channel: 'stable',
        windowsVersion: '1.0.7.0',
        publicBase: `${customBase}/releases/`,
        fetch: f.fetch
      })
    ).resolves.toBe('v1.0.7')
    expect(f.requests[0]).toBe(`${customBase}/releases/channels/stable.json`)
  })

  test('returns null on HTTP 500, SHA-256 mismatch, redirect, retired channel, empty head, or thrown fetch', async (): Promise<void> => {
    const f = createFixture()
    const channelUrl = `${DEFAULT_CHANNEL_PUBLIC_BASE}/releases/channels/stable.json`
    const manifestUrl = `${DEFAULT_CHANNEL_PUBLIC_BASE}/${f.record.head!.manifestKey}`

    f.responses.set(channelUrl, { body: 'error', status: 500 })
    await expect(resolveChannelReleaseTag({ channel: 'stable', fetch: f.fetch })).resolves.toBeNull()

    f.publish()
    f.responses.set(manifestUrl, { body: '{}' })
    await expect(resolveChannelReleaseTag({ channel: 'stable', fetch: f.fetch })).resolves.toBeNull()

    f.publish()
    f.responses.set(channelUrl, {
      body: JSON.stringify(f.record),
      responseUrl: 'https://evil.example.com/releases/channels/stable.json'
    })
    await expect(resolveChannelReleaseTag({ channel: 'stable', fetch: f.fetch })).resolves.toBeNull()

    f.publish()
    const retired: RetiredChannel = {
      ...f.record,
      name: 'beta',
      state: 'retired',
      destination: 'stable',
      minimumVersion: '1.0.0',
      destinationHead: structuredClone(f.record.head!),
      receiverProtocol: 1,
      receiver: { kind: 'in-place' },
      lastHead: structuredClone(f.record.head!)
    }
    f.responses.set(`${DEFAULT_CHANNEL_PUBLIC_BASE}/releases/channels/beta.json`, { body: JSON.stringify(retired) })
    await expect(resolveChannelReleaseTag({ channel: 'beta', fetch: f.fetch })).resolves.toBeNull()

    f.record.head = null
    f.publish()
    await expect(resolveChannelReleaseTag({ channel: 'stable', fetch: f.fetch })).resolves.toBeNull()

    const failingFetch: typeof fetch = async (): Promise<Response> => {
      throw new Error('network down')
    }
    await expect(resolveChannelReleaseTag({ channel: 'stable', fetch: failingFetch })).resolves.toBeNull()
  })

  test.each(['buildId', 'sequence', 'channel', 'repository'] as const)(
    'returns null on manifest request binding mismatch (%s)',
    async (field): Promise<void> => {
      const f = createFixture()

      if (field === 'buildId') {
        f.manifest.request.buildId = 'e'.repeat(32)
      } else if (field === 'sequence') {
        f.manifest.request.sequence = 9
      } else if (field === 'channel') {
        f.manifest.request.channel = 'other'
      } else {
        f.manifest.request.repository = 'other/hermes-agent'
      }

      f.publish()
      await expect(resolveChannelReleaseTag({ channel: 'stable', fetch: f.fetch })).resolves.toBeNull()
    }
  )

  test.each(['http://example.com', 'not-a-url', 'https://user:pass@example.com'])(
    'returns null on invalid or non-HTTPS publicBase %j without fetching',
    async (publicBase): Promise<void> => {
      const f = createFixture()

      await expect(resolveChannelReleaseTag({ channel: 'stable', publicBase, fetch: f.fetch })).resolves.toBeNull()
      expect(f.requests).toHaveLength(0)
    }
  )
})
