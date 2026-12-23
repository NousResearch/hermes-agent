import { execFileSync } from 'node:child_process'
import fs from 'node:fs/promises'
import net from 'node:net'
import path from 'node:path'

import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { ensureLocalGateway } from './local-gateway'
import { attachRunningLocalGateway, installedCommit } from './local-gateway-attach'
import { shortSocketTmpDir } from './local-gateway.test-helpers'

const COMMIT = 'c'.repeat(40)
const OTHER = 'd'.repeat(40)

// A real control socket in a real home: the module's only inputs. Windows answers through its pipe client.
describe.skipIf(process.platform === 'win32')('attachRunningLocalGateway', () => {
  let home: string
  let installRoot: string
  let server: net.Server | undefined
  let asked: any[]
  let logged: string[]
  let attachedCount: number

  const endpointOf = (profile_id: string) => ({
    profile_id, instance_id: 'owner', authority_epoch: 1, runtime_protocol: 1, api_origin: 'http://127.0.0.1:4321',
    capabilities: ['session-authority-v1'], supervisor: 'none', control_home: profile_id === home ? null : home, code_sha: COMMIT
  })

  const readyVerdict = (profile_id = home) => ({
    resolve_protocol: 1, state: 'ready', reason_code: 'ready', attachable: true, update_fenced: false, install_code_sha: COMMIT,
    endpoint: { ...endpointOf(profile_id), ws_url: 'ws://127.0.0.1:4321/api/ws', ws_protocol: 'p', ticket_protocol_prefix: 't' }
  })

  const serve = async (answer: (request: any) => unknown) => {
    server = net.createServer(socket => {
      socket.on('error', () => {})
      socket.once('data', data => {
        const request = JSON.parse(data.toString())
        asked.push(request)
        socket.end(`${JSON.stringify(answer(request))}\n`)
      })
    })
    await new Promise<void>(resolve => server!.listen(path.join(home, 'gateway.sock'), resolve))
    await fs.chmod(path.join(home, 'gateway.sock'), 0o600)
  }

  const serveVerdict = (verdict: object) => serve(request => ({ ok: true, protocol: 1, id: request.id, result: verdict }))

  const attach = (query: Partial<Parameters<typeof attachRunningLocalGateway>[0]> = {}) =>
    attachRunningLocalGateway({ git: () => 'git', hermesHome: home, installRoot, profile: null, ...query }, line => logged.push(line), () => attachedCount++)

  beforeEach(async () => {
    home = await shortSocketTmpDir('gw-attach-')
    installRoot = path.join(home, 'install')
    asked = []
    logged = []
    attachedCount = 0
    await fs.chmod(home, 0o700)
    await fs.mkdir(installRoot)
    await fs.writeFile(path.join(installRoot, 'install-stamp.json'), JSON.stringify({ commit: COMMIT, source: 'ci' }))
  })

  afterEach(async () => {
    await new Promise(resolve => (server ? server.close(resolve) : resolve(null)))
    server = undefined
    await fs.rm(home, { recursive: true, force: true })
  })

  it('gives the connection `gateway ensure` would, from one resolve-profile request', async () => {
    await serveVerdict(readyVerdict())
    const ensured = await ensureLocalGateway(async () => ({ code: 0, stdout: JSON.stringify({ state: 'ready', endpoint: endpointOf(home) }) }))

    expect(await attach()).toEqual(ensured)
    expect(attachedCount).toBe(1)
    expect(asked).toEqual([{ protocol: 1, id: 1, verb: 'resolve-profile', params: { home } }])
  })

  it.each([
    ['the profile --profile names', 'work', undefined],
    ['the saved active_profile when none is named', null, 'work\n']
  ])('asks the default agent\'s gateway for %s', async (_case, profile, saved) => {
    const work = path.join(home, 'profiles', 'work')
    await fs.mkdir(work, { recursive: true })
    await fs.chmod(path.dirname(work), 0o700)
    await fs.chmod(work, 0o700)

    if (saved) {await fs.writeFile(path.join(home, 'active_profile'), saved)}
    await serveVerdict(readyVerdict(work))

    expect((await attach({ profile }))?.gatewayEndpoint).toMatchObject({ profile_id: work, control_home: home })
    expect(asked[0].params).toEqual({ home: work })
  })

  it('asks the private root gateway when a non-default profile dir is 0775 (umask 0002) with no socket of its own', async () => {
    const work = path.join(home, 'profiles', 'work')
    await fs.mkdir(work, { recursive: true })
    await fs.chmod(path.dirname(work), 0o775)
    await fs.chmod(work, 0o775)
    await serveVerdict(readyVerdict(work))

    expect((await attach({ profile: 'work' }))?.gatewayEndpoint).toMatchObject({ profile_id: work, control_home: home })
    expect(asked[0].params).toEqual({ home: work })
  })

  it('refuses a 0775 non-default profile dir when it holds a socket/pointer or when the root is not 0700', async () => {
    const work = path.join(home, 'profiles', 'work')
    await fs.mkdir(work, { recursive: true })
    await fs.chmod(path.dirname(work), 0o775)
    await fs.chmod(work, 0o775)
    await serveVerdict(readyVerdict(work))

    // Root traversable by group/other (0755): hand off to gateway ensure.
    await fs.chmod(home, 0o755)
    expect(await attach({ profile: 'work' })).toBeNull()
    expect(asked).toEqual([])
    await fs.chmod(home, 0o700)

    // A socket or pointer inside the 0775 profile dir must neither be trusted nor bypassed to root.
    await fs.writeFile(path.join(work, 'gateway.sock.path'), '/tmp/elsewhere/control.sock')
    expect(await attach({ profile: 'work' })).toBeNull()
    expect(asked).toEqual([])
    await fs.rm(path.join(work, 'gateway.sock.path'))

    const fakeServer = net.createServer()
    const fakeSock = path.join(work, 'gateway.sock')
    await new Promise<void>(resolve => fakeServer.listen(fakeSock, resolve))
    await fs.chmod(fakeSock, 0o600)
    try {
      expect(await attach({ profile: 'work' })).toBeNull()
      expect(asked).toEqual([])
    } finally {
      await new Promise(resolve => fakeServer.close(resolve))
    }
  })

  it('refuses a symlinked profile dir pointing into another root', async () => {
    const foreign = await shortSocketTmpDir('gw-foreign-')
    const foreignWork = path.join(foreign, 'profiles', 'work')
    try {
      await fs.chmod(foreign, 0o700)
      await fs.mkdir(foreignWork, { recursive: true })
      await fs.chmod(path.dirname(foreignWork), 0o700)
      await fs.chmod(foreignWork, 0o700)
      const foreignServer = net.createServer()
      await new Promise<void>(resolve => foreignServer.listen(path.join(foreign, 'gateway.sock'), resolve))
      await fs.chmod(path.join(foreign, 'gateway.sock'), 0o600)
      try {
        await fs.mkdir(path.join(home, 'profiles'), { recursive: true })
        await fs.symlink(foreignWork, path.join(home, 'profiles', 'work'))
        expect(await attach({ profile: 'work' })).toBeNull()
      } finally {
        await new Promise(resolve => foreignServer.close(resolve))
      }
    } finally {
      await fs.rm(foreign, { recursive: true, force: true })
    }
  })

  const verdicts: [string, (ready: ReturnType<typeof readyVerdict>) => object][] = [
    ['is draining for a restart', ready => ({ ...ready, state: 'draining', reason_code: 'restart_wait' })],
    ['has no endpoint', ready => ({ ...ready, state: 'absent', attachable: false, endpoint: null })],
    ['is fenced by an update', ready => ({ ...ready, update_fenced: true })],
    ['serves sessions only', ready => ({ ...ready, endpoint: { ...ready.endpoint, sessions_only: true } })],
    ['outlived an update', ready => ({ ...ready, endpoint: { ...ready.endpoint, code_sha: OTHER } })],
    ['belongs to another install', ready => ({ ...ready, install_code_sha: OTHER, endpoint: { ...ready.endpoint, code_sha: OTHER } })],
    ['cannot name its commit', ready => ({ ...ready, endpoint: { ...ready.endpoint, code_sha: null } })],
    ['names another home', ready => ({ ...ready, endpoint: { ...ready.endpoint, profile_id: '/elsewhere' } })],
    ['advertises a host that is not loopback', ready => ({ ...ready, endpoint: { ...ready.endpoint, api_origin: 'http://10.0.0.2:4321' } })]
  ]

  it.each(verdicts)('leaves a gateway that %s to `gateway ensure`', async (_case, change) => {
    await serveVerdict(change(readyVerdict()))

    expect(await attach()).toBeNull()
    expect(logged).toHaveLength(1)
    expect(attachedCount).toBe(0)
  })

  it('leaves a gateway older than the verb, and one that is not running, to `gateway ensure`', async () => {
    expect(await attach()).toBeNull()
    await serve(request => ({ ok: false, protocol: 1, id: request.id, error: "unknown verb: 'resolve-profile'" }))

    expect(await attach()).toBeNull()
  })

  it('never asks while a plugin runs a profile elsewhere, or for an install it cannot name', async () => {
    await serveVerdict(readyVerdict())
    expect(await attach({ installRoot: undefined })).toBeNull()
    await fs.mkdir(path.join(home, 'profiles_run_elsewhere'))
    await fs.writeFile(path.join(home, 'profiles_run_elsewhere', 'default.json'), '{}')

    expect(await attach()).toBeNull()
    expect(asked).toEqual([])
  })

  it('names a git checkout by its live HEAD, whatever commit its stamp recorded', async () => {
    const git = (...args: string[]) => execFileSync('git', ['-C', installRoot, '-c', 'user.name=t', '-c', 'user.email=t@example.com', ...args]).toString().trim()
    git('init', '-q')
    git('commit', '-q', '--allow-empty', '--no-gpg-sign', '-m', 'one')
    const head = git('rev-parse', 'HEAD')

    expect(await installedCommit(installRoot, () => 'git')).toBe(COMMIT)
    await fs.writeFile(path.join(installRoot, 'install-stamp.json'), JSON.stringify({ commit: COMMIT, source: 'git' }))
    expect(await installedCommit(installRoot, () => 'git')).toBe(head)
    await fs.rm(path.join(installRoot, 'install-stamp.json'))
    expect(await installedCommit(installRoot, () => 'git')).toBe(head)
    expect(await installedCommit(installRoot, () => null)).toBeNull()
  })
})
