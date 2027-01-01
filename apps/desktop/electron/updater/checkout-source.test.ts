import { execFile, execFileSync, type SpawnOptions } from 'node:child_process'
import * as fs from 'node:fs'
import * as http from 'node:http'
import type { AddressInfo } from 'node:net'
import * as os from 'node:os'
import * as path from 'node:path'
import { promisify } from 'node:util'

import { expect, it, vi } from 'vitest'

import { releaseTagVersion } from '../feature-flags'
import { markerPath } from '../update-marker'
import * as updaterProcess from '../updater-process'

import { type CheckoutStrategyDeps, createCheckoutStrategy } from './checkout'
import { readSourceActiveWork, readSourceUpdate, sourceChannelName, type SourceUpdate } from './checkout-source'
import * as systemProxy from './system-proxy-env'

const execute: typeof execFile.__promisify__ = promisify(execFile)
const repository: string = path.resolve(import.meta.dirname, '../../../..')
const python: string = process.env.HERMES_PYTHON || 'python3'

function buildId(channel: 'stable' | 'canary'): string {
  return (channel === 'stable' ? 'a' : 'b').repeat(32)
}

function manifestKey(channel: 'stable' | 'canary'): string {
  return `releases/channel-builds/${buildId(channel)}/build.json`
}

const crypto = await import('node:crypto')

interface FixtureIdentity {
  token: string
  displayName: string
  appNamePascal: string
  artifactNamePascal: string
  appId: string
  msixAppIdWithOrg: string
  cliName: string
  windowsExecutableName: string
}

interface FixtureHead {
  buildId: string
  sequence: number
  manifestKey: string
  sha256: string
}

interface FixtureRecord {
  schema: number
  name: string
  repository: string
  policy: 'stable-release' | 'canary-release'
  state: 'active'
  revision: number
  nextSequence: number
  identity: FixtureIdentity
  head: FixtureHead
}

interface FixtureArtifact {
  key: string
  sha256: string
  size: number
  format: string
}

interface FixturePackage {
  platform: 'darwin'
  arch: 'arm64'
  variant: 'bundled'
  identity: string
  version: string
  teamId: string
  artifact: FixtureArtifact
  feed: { channel: 'stable'; key: string }
}

interface FixtureRequest {
  schema: number
  buildId: string
  channel: 'stable' | 'canary'
  repository: string
  commit: string
  sourceVersion: string
  releaseTag: string
  sequence: number
  version: string
  windowsVersion: string
  identity: FixtureIdentity
  bundleEnv: Record<string, string>
  publicBase: string
}

interface FixtureManifest {
  schema: number
  request: FixtureRequest
  packages: FixturePackage[]
}

/** Python canonical_json: sort_keys, compact separators, trailing newline. */
function canonicalJson(value: FixtureManifest): string {
  // SAFETY: FixtureManifest is the exact wire shape; JSON.stringify emits
  // member order as written, matching the fixture builder's field order.
  return JSON.stringify(value)
}

/** R2 channel record per hermes_cli.release_channels.validate_record. */
function channelRecord(channel: 'stable' | 'canary', sequence: number): FixtureRecord {
  return {
    schema: 1,
    name: channel,
    repository: 'NousResearch/hermes-agent',
    policy: channel === 'stable' ? 'stable-release' : 'canary-release',
    state: 'active',
    revision: 1,
    nextSequence: sequence + 1,
    identity: {
      token: 'b'.repeat(16),
      displayName: channel === 'stable' ? 'Hermes Stable' : 'Hermes Canary',
      appNamePascal: 'Hermes',
      artifactNamePascal: 'Hermes',
      appId: 'chat.nous.hermes',
      msixAppIdWithOrg: 'NousResearch.Hermes',
      cliName: 'hermes',
      windowsExecutableName: 'hermes'
    },
    head: {
      buildId: 'a'.repeat(32),
      sequence,
      manifestKey: `releases/channel-builds/${'a'.repeat(32)}/build.json`,
      sha256: 'c'.repeat(64)
    }
  }
}

/** Build manifest per hermes_cli.release_channels.validate_manifest. */
function buildManifest(
  channel: 'stable' | 'canary',
  sha: string,
  tag: string,
  id: string = buildId(channel)
): FixtureManifest {
  const identity: FixtureIdentity = {
    token: 'b'.repeat(16),
    displayName: channel === 'stable' ? 'Hermes Stable' : 'Hermes Canary',
    appNamePascal: 'Hermes',
    artifactNamePascal: 'Hermes',
    appId: 'chat.nous.hermes',
    msixAppIdWithOrg: 'NousResearch.Hermes',
    cliName: 'hermes',
    windowsExecutableName: 'hermes'
  }

  const sequence: number = channel === 'stable' ? 1 : 2

  return {
    schema: 1,
    request: {
      schema: 1,
      buildId: id,
      channel,
      repository: 'NousResearch/hermes-agent',
      commit: sha,
      sourceVersion: releaseTagVersion(tag)!.split('+')[0],
      releaseTag: tag,
      sequence,
      version: releaseTagVersion(tag)!,
      windowsVersion: `0.0.${sequence}.0`,
      identity,
      bundleEnv: {},
      publicBase: 'https://hermes-assets.nousresearch.com'
    },
    packages: [
      {
        platform: 'darwin',
        arch: 'arm64',
        variant: 'bundled',
        identity: 'chat.nous.hermes',
        version: releaseTagVersion(tag)!,
        teamId: 'TESTTEAM12',
        artifact: {
          key: `releases/channel-builds/${id}/darwin-arm64.zip`,
          sha256: 'd'.repeat(64),
          size: 1,
          format: 'zip'
        },
        feed: { channel: 'stable', key: `releases/channel-builds/${id}/darwin-arm64.xml` }
      }
    ]
  }
}

// One case per channel: each round spawns ~6 cold Python checks (~0.25 s idle, ~1.5 s on a loaded
// runner), so all three in one case crossed the 30 s hang bound on busy CI runners.
it.each(['stable', 'canary', 'main'] as const)(
  'carries the %s install channel from Python publication checks into the source handoff',
  async (scenario: 'stable' | 'canary' | 'main'): Promise<void> => {
    const temporary: string = fs.mkdtempSync(path.join(os.tmpdir(), 'checkout-channel-'))
    const origin: string = path.join(temporary, 'origin')
    const root: string = path.join(temporary, 'checkout')
    const home: string = path.join(temporary, 'profile')
    const requests: string[] = []
    const responses: Map<string, string | object> = new Map<string, string | object>()

    const server: http.Server = http.createServer(
      (request: http.IncomingMessage, response: http.ServerResponse): void => {
        const url: string = request.url ?? ''
        requests.push(url)
        const body: string | object | undefined = responses.get(url)
        response.statusCode = body === undefined ? 404 : 200
        response.end(typeof body === 'string' ? body : JSON.stringify(body))
      }
    )

    function git(args: string[], cwd: string = origin): string {
      return execFileSync(
        'git',
        [
          '-c',
          'user.name=Fixture',
          '-c',
          'user.email=fixture@example.invalid',
          '-c',
          'commit.gpgsign=false',
          '-c',
          'tag.gpgsign=false',
          ...args
        ],
        { cwd, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }
      ).trim()
    }

    try {
      fs.mkdirSync(origin)
      fs.mkdirSync(home)
      git(['init', '-b', 'upstream-build'])
      const commits: string[] = []

      for (const label of ['old', 'stable', 'canary', 'unpublished']) {
        git(['commit', '--allow-empty', '-m', label])
        commits.push(git(['rev-parse', 'HEAD']))
      }

      const tags: Record<'stable' | 'canary', string> = { stable: 'v1.2.3', canary: 'canary.20260911T123456Z-v1.2.3' }

      for (const channel of ['stable', 'canary'] as const) {
        const sha: string = commits[channel === 'stable' ? 1 : 2]
        git(['tag', '-a', tags[channel], sha, '-m', channel])
        const manifest: FixtureManifest = buildManifest(channel, sha, tags[channel], buildId(channel))
        const body: string = canonicalJson(manifest)
        responses.set(
          `/releases/channels/${channel}.json`,
          JSON.stringify({
            ...channelRecord(channel, channel === 'stable' ? 1 : 2),
            head: {
              buildId: buildId(channel),
              sequence: channel === 'stable' ? 1 : 2,
              manifestKey: manifestKey(channel),
              sha256: crypto.createHash('sha256').update(body, 'utf8').digest('hex')
            }
          })
        )
        responses.set(`/${manifestKey(channel)}`, body)
        responses.set(`/repos/NousResearch/hermes-agent/releases/tags/${tags[channel]}`, {
          tag_name: tags[channel],
          draft: false,
          prerelease: channel === 'canary'
        })
        responses.set(`/repos/NousResearch/hermes-agent/commits/${tags[channel]}`, { sha })
      }

      // Stable IS the latest published GitHub release; no R2 record is consulted for it.
      responses.set('/repos/NousResearch/hermes-agent/releases/latest', {
        tag_name: tags.stable,
        draft: false,
        prerelease: false
      })
      git(['tag', 'v99.0.0'])
      git(['worktree', 'add', '-b', 'feature/gui', root])
      git(['remote', 'add', 'origin', origin])
      fs.writeFileSync(path.join(origin, 'install-stamp.json'), JSON.stringify({ updateMechanism: 'external' }))
      fs.writeFileSync(path.join(root, 'install-stamp.json'), JSON.stringify({ updateMechanism: 'self' }))
      await new Promise<void>((resolve: () => void): void => {
        server.listen(0, '127.0.0.1', resolve)
      })
      const address: AddressInfo = server.address() as AddressInfo
      // Redirect only network transport. Selection, config, tag validation and Git are real.
      fs.cpSync(path.join(repository, 'hermes_cli'), path.join(root, 'hermes_cli'), { recursive: true })
      fs.writeFileSync(
        path.join(root, 'transport.py'),
        `import sys, os
sys.path.append(${JSON.stringify(repository)})
assert not os.environ.get('HERMES_RUNTIME_DIR')
import urllib.request
from urllib.parse import urlsplit
# source_check.py runs this on import, and is imported twice (the CLI entry, then the module
# source_releases reads GitHub through): install the redirect once, or the second copy wraps the
# first and sees the already-rewritten loopback URL.
def install():
    original_build = urllib.request.build_opener
    passthrough = original_build().open
    def local(request, *args, **kwargs):
        parsed = urlsplit(request.full_url if isinstance(request, urllib.request.Request) else request)
        assert parsed.hostname in ('hermes-assets.nousresearch.com', 'api.github.com')
        url = 'http://127.0.0.1:${address.port}' + parsed.path + ('?' + parsed.query if parsed.query else '')
        # ChannelReader compares response.geturl() against the ORIGINAL request url:
        # wrap so the redirect detector still sees the un-rewritten authority.
        response = passthrough(url, *args, **kwargs)
        original_url = request.full_url if isinstance(request, urllib.request.Request) else request
        response.geturl = lambda: original_url
        return response
    urllib.request.urlopen = local
    def local_build(*args, **kwargs):
        # ChannelReader resolves through build_opener().open, not module urlopen.
        opener = original_build(*args, **kwargs)
        opener.open = local
        return opener
    urllib.request.build_opener = local_build
if not getattr(urllib.request, '_hermes_loopback', False):
    urllib.request._hermes_loopback = True
    install()
`
      )
      vi.stubEnv('HERMES_MANAGED', '')
      vi.stubEnv('HERMES_RUNTIME_DIR', path.join(temporary, 'wrong-runtime'))
      vi.stubEnv('PYTHONPATH', path.join(temporary, 'wrong-checkout'))
      vi.stubEnv('PYTHONHOME', path.join(temporary, 'wrong-python'))
      vi.stubEnv('HERMES_INSTALL_ROOT', origin)
      const sdkRoot = '/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk'
      vi.stubEnv('SDKROOT', sdkRoot)

      const environment: NodeJS.ProcessEnv = {
        ...process.env,
        HERMES_HOME: home,
        HERMES_INSTALL_ROOT: root,
        PYTHONPATH: repository,
        PYTHONHOME: '',
        HERMES_RUNTIME_DIR: ''
      }

      async function setChannel(channel: 'stable' | 'canary' | 'main', install: string = root): Promise<void> {
        await execute(
          python,
          [
            '-c',
            'import sys; from pathlib import Path; from hermes_cli.update_channel import set_install_channel; set_install_channel(sys.argv[1], Path(sys.argv[2]))',
            channel,
            install
          ],
          { cwd: root, env: environment }
        )
      }

      const checkerPath: string = path.join(root, 'hermes_cli', 'source_check.py')
      fs.writeFileSync(
        checkerPath,
        fs
          .readFileSync(checkerPath, 'utf8')
          .replace(
            'from __future__ import annotations',
            `from __future__ import annotations\nimport runpy; runpy.run_path(${JSON.stringify(path.join(root, 'transport.py'))})`
          )
      )

      const deps: CheckoutStrategyDeps = {
        hermesHome: home,
        isWindows: process.platform === 'win32',
        isMac: process.platform === 'darwin',
        defaultUpdateBranch: 'main',
        updateHandoffDwellMs: 0,
        handoffClaimTimeoutMs: 2000,
        resolveUpdateRoot: (): string => root,
        readSourceUpdate: (install: string, opts: { force?: boolean }): Promise<SourceUpdate | null> =>
          readSourceUpdate({
            python,
            git: 'git',
            updateRoot: install,
            hermesHome: home,
            force: opts.force
          }),
        resolveUpdaterBinary: (): null => null,
        remoteGatewayActive: (): boolean => false,

        emitUpdateProgress: vi.fn(),
        rememberLog: vi.fn(),
        startHermes: async (): Promise<void> => {},

        stopBackendsForUpdate: vi.fn(async (): Promise<void> => {}),
        repairMacUpdaterHelper: (): void => {},
        preflightStateDb: (): void => {},
        runningAppBundle: (): null => null,
        markQuittingForHandoff: (): void => {},
        quit: (): void => {}
      }

      const strategy: ReturnType<typeof createCheckoutStrategy> = createCheckoutStrategy(deps)
      const spawned: { command: string; args: string[]; options: SpawnOptions }[] = []
      vi.spyOn(updaterProcess, 'spawnUpdaterProcess').mockImplementation(
        (command: string, args: string[], options: SpawnOptions): updaterProcess.UpdaterChild => {
          spawned.push({ command, args, options })
          // C2: a hand-off has started only once the script takes the Desktop's
          // bridge marker in its own (live, foreign) name — do that here. Line 2
          // echoes HERMES_UPDATE_STARTED_AT as posix.sh does; a fresh clock read
          // misses the Desktop's stamp whenever the spawn lands in the next second.
          fs.writeFileSync(markerPath(home), `${process.ppid}\n${options.env?.HERMES_UPDATE_STARTED_AT}\n`)

          return { unref: (): void => {} }
        }
      )

      const scriptDirectory: string = path.join(root, 'scripts', 'desktop-update')
      const script: string = path.join(scriptDirectory, process.platform === 'win32' ? 'windows.ps1' : 'posix.sh')
      fs.mkdirSync(scriptDirectory, { recursive: true })
      fs.writeFileSync(path.join(scriptDirectory, 'runtime.ps1'), '')
      fs.mkdirSync(path.join(root, '.hermes', 'bin'), { recursive: true })
      fs.writeFileSync(path.join(root, '.hermes', 'bin', 'hermes.exe'), '')

      for (const channel of scenario === 'main' ? [] : [scenario]) {
        await setChannel(channel)
        const sha: string = commits[channel === 'stable' ? 1 : 2]
        const checked: unknown = await strategy.check()
        expect(checked, JSON.stringify({ checked, requests })).toMatchObject({
          supported: true,
          channel,
          targetSha: sha,
          updateAvailable: true
        })
        fs.rmSync(scriptDirectory, { recursive: true, force: true })
        expect(await strategy.apply()).toMatchObject({ manual: true, command: `hermes update --channel ${channel}` })
        deps.resolveUpdaterBinary = (): string => path.join(temporary, 'frozen-updater')
        expect(await strategy.apply()).toMatchObject({ manual: true, command: `hermes update --channel ${channel}` })
        expect(spawned).toHaveLength(0)
        fs.mkdirSync(scriptDirectory, { recursive: true })
        fs.writeFileSync(script, '')
        expect(await strategy.apply()).toMatchObject({ ok: true, handedOff: true })
        const handoff: (typeof spawned)[number] | undefined = spawned.pop()
        // The update ran and released its claim; the next apply starts clean.
        fs.rmSync(markerPath(home), { force: true })
        if (process.platform === 'win32') {
          const payload = JSON.parse(handoff!.options.env!.HERMES_UPDATE_HANDOFF!)
          expect(payload).toMatchObject({ script, parameters: { Channel: channel } })
          expect(payload.parameters).not.toHaveProperty('Branch')
        } else {
          expect(handoff?.args).toEqual(expect.arrayContaining([script, '--channel', channel]))
          expect(handoff?.args).not.toContain('--branch')
        }
        expect(handoff?.command).not.toBe(deps.resolveUpdaterBinary())
        expect(handoff?.options.env?.HERMES_HOME).toBe(home)
        expect(handoff?.options.env?.HERMES_INSTALL_ROOT).toBe(root)
        expect(handoff?.options.env?.PYTHONPATH).toBe('')
        expect(handoff?.options.env?.PYTHONHOME).toBe('')
        expect(handoff?.options.env?.HERMES_RUNTIME_DIR).toBeUndefined()
        expect(handoff?.options.env?.SDKROOT).toBe(process.platform === 'darwin' ? undefined : sdkRoot)
        expect(process.env.SDKROOT).toBe(sdkRoot)
        deps.resolveUpdaterBinary = (): null => null
        expect(git(['rev-parse', 'HEAD'], root)).toBe(commits[3])
        git(['checkout', '--detach', sha], root)
        expect(await strategy.check()).toMatchObject({ targetSha: sha, updateAvailable: false })
        git(['checkout', 'feature/gui'], root)
      }

      if (scenario !== 'main') {
        return
      }

      // Start where a canary round ends: canary selected, its hand-off script in place.
      await setChannel('canary')
      fs.writeFileSync(script, '')
      // The R2 record, not GitHub metadata, decides availability: retire the
      // canary object and the resolver must fail closed before any handoff.
      responses.delete(`/releases/channels/canary.json`)
      vi.mocked(deps.stopBackendsForUpdate).mockClear()
      expect(await strategy.apply()).toMatchObject({ ok: false, error: 'release-unavailable' })
      expect(deps.stopBackendsForUpdate).not.toHaveBeenCalled()
      expect(spawned).toHaveLength(0)
      await setChannel('main')
      expect(await readSourceUpdate({ python, git: 'git', updateRoot: root, hermesHome: home })).toMatchObject({
        supported: true,
        branch: 'feature/gui',
        targetSha: commits[3],
        updateAvailable: false
      })
      const count: number = requests.length
      expect(await strategy.check()).toMatchObject({
        branch: 'feature/gui',
        targetSha: commits[3],
        updateAvailable: false
      })
      expect(await strategy.apply()).toMatchObject({ ok: true, handedOff: true })
      const handoff = spawned.pop()!

      if (process.platform === 'win32') {
        const { parameters } = JSON.parse(handoff.options.env!.HERMES_UPDATE_HANDOFF!)
        expect(parameters.Branch).toBe('feature/gui')
        expect(parameters).not.toHaveProperty('Channel')
      } else {
        expect(handoff.args).toEqual(expect.arrayContaining(['--branch', 'feature/gui']))
      }
      fs.rmSync(markerPath(home), { force: true })
      fs.rmSync(scriptDirectory, { recursive: true, force: true })
      expect(await strategy.apply()).toMatchObject({ manual: true, command: 'hermes update --branch feature/gui' })
      // main IS the git branch: re-resolving it reads no channel record and makes no
      // GitHub or artifact request, so a WAF that 403s the record can't stop the update.
      expect(requests.slice(count)).toEqual([])
    } finally {
      vi.restoreAllMocks()
      vi.unstubAllEnvs()
      server.closeAllConnections()
      await new Promise<void>((resolve: () => void): void => {
        server.close((): void => resolve())
      })
      fs.rmSync(temporary, { recursive: true, force: true })
    }
  },
  30000
)

it('validates sourceChannelName for stable, canary, and main and rejects other names', (): void => {
  expect(sourceChannelName('stable')).toBe('stable')
  expect(sourceChannelName('canary')).toBe('canary')
  expect(sourceChannelName('main')).toBe('main')
  expect(() => sourceChannelName('beta')).toThrow(/stable, canary, or main/i)
  expect(() => sourceChannelName('')).toThrow(/stable, canary, or main/i)
  expect(() => sourceChannelName(null)).toThrow(/stable, canary, or main/i)
})

// The app may be served by another machine, so the installation's own interpreter is asked, and an
// answer it cannot give never blocks the update.
it.skipIf(process.platform === 'win32')('asks this installation what it is running', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'active-work-'))
  const interpreter = path.join(root, 'python')
  const log = vi.fn()
  // Finding the proxy can wait on the network; asking this machine never does.
  const proxy = vi.spyOn(systemProxy, 'updateProxyEnv').mockReturnValue(new Promise(() => {}))

  const answer = (body: string): ReturnType<typeof readSourceActiveWork> => {
    fs.writeFileSync(interpreter, `#!/bin/sh\n${body}\n`, { mode: 0o755 })

    return readSourceActiveWork({ python: interpreter, updateRoot: root, hermesHome: path.join(root, 'home') }, log)
  }

  try {
    const work = await answer(
      `printf '{"active_work": [{"kind": "chat", "args": "%s", "home": "%s"}], "can_stop": true}' "$*" "$HERMES_HOME"`
    )
    expect(work).toEqual({
      work: [{ kind: 'chat', args: '-m hermes_cli.source_active_work', home: path.join(root, 'home') }],
      canStop: true
    })
    expect(log).not.toHaveBeenCalled()

    expect(await answer('echo "No module named hermes_cli.source_active_work" >&2; exit 1')).toEqual({
      work: [],
      canStop: false
    })
    expect(log).toHaveBeenCalledTimes(1)
  } finally {
    proxy.mockRestore()
    fs.rmSync(root, { recursive: true, force: true })
  }
})
