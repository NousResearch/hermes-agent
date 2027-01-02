import { execFileSync } from 'node:child_process'
import crypto from 'node:crypto'
import fs from 'node:fs/promises'
import net from 'node:net'
import path from 'node:path'

import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { ensureLocalGateway } from './local-gateway'
import { attachRunningLocalGateway, installedCommit, profileBeforeConnect } from './local-gateway-attach'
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
    profile_id,
    instance_id: 'owner',
    authority_epoch: 1,
    runtime_protocol: 1,
    api_origin: 'http://127.0.0.1:4321',
    capabilities: ['session-authority-v1'],
    supervisor: 'none',
    control_home: profile_id === home ? null : home,
    code_sha: COMMIT
  })

  const readyVerdict = (profile_id = home) => ({
    resolve_protocol: 1,
    state: 'ready',
    reason_code: 'ready',
    attachable: true,
    update_fenced: false,
    install_code_sha: COMMIT,
    endpoint: {
      ...endpointOf(profile_id),
      ws_url: 'ws://127.0.0.1:4321/api/ws',
      ws_protocol: 'p',
      ticket_protocol_prefix: 't'
    }
  })

  const serve = async (answer: (request: any) => unknown, at = home) => {
    server = net.createServer(socket => {
      socket.on('error', () => {})
      socket.once('data', data => {
        const request = JSON.parse(data.toString())
        asked.push(request)
        socket.end(`${JSON.stringify(answer(request))}\n`)
      })
    })
    await new Promise<void>(resolve => server!.listen(path.join(at, 'gateway.sock'), resolve))
    await fs.chmod(path.join(at, 'gateway.sock'), 0o600)
  }

  const serveVerdict = (verdict: object) =>
    serve(request => ({ ok: true, protocol: 1, id: request.id, result: verdict }))

  // HOME keeps `home` a standalone root even where the temp folder sits inside the real ~/.hermes.
  const attach = ({ env, ...query }: Partial<Parameters<typeof attachRunningLocalGateway>[0]> = {}) =>
    attachRunningLocalGateway(
      { env: { HOME: home, ...env }, git: () => 'git', hermesHome: home, installRoot, profile: null, ...query },
      line => logged.push(line),
      () => attachedCount++
    )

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
    const ensured = await ensureLocalGateway(async () => ({
      code: 0,
      stdout: JSON.stringify({ state: 'ready', endpoint: endpointOf(home) })
    }))

    expect(await attach()).toEqual(ensured)
    expect(attachedCount).toBe(1)
    expect(asked).toEqual([{ protocol: 1, id: 1, verb: 'resolve-profile', params: { home } }])
  })

  it.each([
    ['the profile --profile names', 'work', undefined],
    ['the saved active_profile when none is named', null, 'work\n']
  ])("asks the default agent's gateway for %s", async (_case, profile, saved) => {
    const work = path.join(home, 'profiles', 'work')
    await fs.mkdir(work, { recursive: true })
    await fs.chmod(path.dirname(work), 0o700)
    await fs.chmod(work, 0o700)

    if (saved) {
      await fs.writeFile(path.join(home, 'active_profile'), saved)
    }
    await serveVerdict(readyVerdict(work))

    expect((await attach({ profile }))?.gatewayEndpoint).toMatchObject({ profile_id: work, control_home: home })
    expect(asked[0].params).toEqual({ home: work })
  })

  // `_under_gateway_supervisor` (hermes_cli/main.py) decides this for the `gateway ensure` child.
  it.each([
    ['INVOCATION_ID, as a systemd desktop session sets it', { INVOCATION_ID: 'a1b2' }, null, false],
    ['HERMES_SUPERVISED_CHILD', { HERMES_SUPERVISED_CHILD: '1' }, null, false],
    ['HERMES_S6_SUPERVISED_CHILD', { HERMES_S6_SUPERVISED_CHILD: '1' }, null, false],
    ['HERMES_GATEWAY_EXTERNAL_SUPERVISOR', { HERMES_GATEWAY_EXTERNAL_SUPERVISOR: ' Yes ' }, null, false],
    ['HERMES_GATEWAY_PROFILE_PIN', { HERMES_GATEWAY_PROFILE_PIN: 'on' }, null, false],
    ['a marker that is switched off', { HERMES_GATEWAY_EXTERNAL_SUPERVISOR: '0', INVOCATION_ID: '' }, null, true],
    ['a marker, but a profile named by --profile', { INVOCATION_ID: 'a1b2' }, 'work', true]
  ])('picks the profile `gateway ensure` would under %s', async (_case, env, profile, asksWork) => {
    const work = path.join(home, 'profiles', 'work')
    await fs.mkdir(work, { recursive: true })
    await fs.chmod(path.dirname(work), 0o700)
    await fs.chmod(work, 0o700)
    await fs.writeFile(path.join(home, 'active_profile'), 'work\n')
    const expected = asksWork ? work : home
    await serve(request => ({ ok: true, protocol: 1, id: request.id, result: readyVerdict(request.params.home) }))

    expect((await attach({ env, profile }))?.gatewayEndpoint.profile_id).toBe(expected)
    expect(asked.map(request => request.params.home)).toEqual([expected])
  })

  it('names the profile a window opens on only where `gateway ensure` would serve that one', async () => {
    const before = (profile: null | string, routed: string, env = {}) =>
      profileBeforeConnect({ env: { HOME: home, ...env }, hermesHome: home, profile }, routed)
    expect(before(null, 'default')).toBe('default')

    await fs.writeFile(path.join(home, 'active_profile'), 'work\n')
    // Desktop routes as `default`, `ensure` serves `work`: neither one's saved chats may show early.
    expect(before(null, 'default')).toBeNull()
    expect(before(null, 'default', { INVOCATION_ID: 'a1b2' })).toBe('default')
    expect(before('default', 'default')).toBe('default')
    expect(before('coder', 'coder')).toBe('coder')
  })

  // `_hermes_root_of` (hermes_constants.py): below the platform default root, the CLI's root is that one.
  describe('with a HERMES_HOME other than the platform default', () => {
    const layout = async (hermesHome: string, native = path.join(home, '.hermes')) => {
      await fs.mkdir(native, { recursive: true, mode: 0o700 })
      await fs.writeFile(path.join(native, 'active_profile'), 'work\n')
      await fs.mkdir(hermesHome, { recursive: true, mode: 0o700 })
      await serve(
        request => ({ ok: true, protocol: 1, id: request.id, result: readyVerdict(request.params.home) }),
        hermesHome
      )
    }

    const preview = (hermesHome: string, env = {}, profile: null | string = null) =>
      profileBeforeConnect({ env: { HOME: home, ...env }, hermesHome, profile }, profile ?? 'default')

    const shortcuts = async (hermesHome: string, env = {}) => ({
      preview: preview(hermesHome, env),
      previewNamed: preview(hermesHome, env, 'default'),
      attached: await attach({ env, hermesHome }),
      attachedNamed: await attach({ env, hermesHome, profile: 'default' }),
      asked
    })

    const deferred = { preview: null, previewNamed: null, attached: null, attachedNamed: null, asked: [] }

    it.each([
      ['a folder below it', '.hermes/sub', {}],
      ['a folder below a suffixed one', '.hermes-d/sub', { HERMES_DATA_DIR_SUFFIX: '-d' }],
      ['a profile home', 'c/profiles/w', {}]
    ])('leaves %s to `gateway ensure`', async (_case, below, env) => {
      const nested = path.join(home, below)
      await layout(nested, path.join(home, below.split('/')[0]))

      expect(await shortcuts(nested, env)).toEqual(deferred)
    })

    it('leaves a link that points below it to `gateway ensure`', async () => {
      const link = path.join(home, 'link')
      await layout(path.join(home, '.hermes', 'sub'))
      await fs.symlink(path.join(home, '.hermes', 'sub'), link)

      expect(await shortcuts(link)).toEqual(deferred)
    })

    it('leaves a folder below a linked ~/.hermes to `gateway ensure`', async () => {
      const nested = path.join(home, 'data', 'sub')
      await layout(nested, path.join(home, 'data'))
      await fs.symlink(path.join(home, 'data'), path.join(home, '.hermes'))

      expect(await shortcuts(nested)).toEqual(deferred)
    })

    it.each(['custom', '.hermes-x'])('still reads the active_profile of a standalone %s', async name => {
      const custom = path.join(home, name)
      await layout(custom)

      expect(preview(custom)).toBe('default')
      expect((await attach({ hermesHome: custom }))?.gatewayEndpoint.profile_id).toBe(custom)
      await fs.writeFile(path.join(custom, 'active_profile'), 'work\n')
      expect(preview(custom)).toBeNull()
    })

    it('still reads the active_profile of the platform default itself, linked or not yet created', async () => {
      const native = path.join(home, '.hermes')
      expect(preview(native)).toBe('default')
      await layout(native)
      await fs.symlink(native, path.join(home, 'link'))

      for (const hermesHome of [native, path.join(home, 'link')]) {
        expect(preview(hermesHome)).toBeNull()
        expect(preview(hermesHome, { INVOCATION_ID: 'a1b2' })).toBe('default')
        expect((await attach({ env: { INVOCATION_ID: 'a1b2' }, hermesHome }))?.gatewayEndpoint.profile_id).toBe(native)
      }
    })
  })

  it.each(['Work', 'no such!', '../work', 'gone', 'hermes'])(
    'leaves a saved active_profile of %j to `gateway ensure`',
    async saved => {
      // A reserved name is refused even where its folder predates the rule.
      await fs.mkdir(path.join(home, 'profiles', 'hermes'), { recursive: true, mode: 0o700 })
      await fs.writeFile(path.join(home, 'active_profile'), saved)
      await serve(request => ({ ok: true, protocol: 1, id: request.id, result: readyVerdict(request.params.home) }))

      expect(await attach()).toBeNull()
      expect(asked).toEqual([])
    }
  )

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

  it('refuses a 0775 fallback through a symlinked profile dir inside the same root', async () => {
    const profiles = path.join(home, 'profiles')
    const other = path.join(profiles, 'other')
    await fs.mkdir(other, { recursive: true })
    await fs.chmod(profiles, 0o775)
    await fs.chmod(other, 0o775)
    await fs.symlink(other, path.join(profiles, 'work'))
    await serveVerdict(readyVerdict(other))

    expect(await attach({ profile: 'work' })).toBeNull()
    expect(asked).toEqual([])
  })

  it('refuses a 0775 fallback under a non-sticky group/world-writable ancestor but allows sticky /tmp', async () => {
    // no-tmp: ok — needs a real sticky 1777 directory with no enclosing 0700 home ancestor.
    const tmp = await fs.realpath('/tmp')
    const stickyRoot = await fs.mkdtemp(path.join(tmp, 'gw-st-'))
    const openParent = await fs.mkdtemp(path.join(tmp, 'gw-op-'))
    try {
      const setup = async (rootDir: string) => {
        const work = path.join(rootDir, 'profiles', 'work')
        await fs.mkdir(work, { recursive: true })
        await fs.chmod(path.dirname(work), 0o775)
        await fs.chmod(work, 0o775)
        const srv = net.createServer(socket => {
          socket.once('data', data => {
            const req = JSON.parse(data.toString())
            asked.push(req)
            socket.end(
              `${JSON.stringify({ ok: true, protocol: 1, id: req.id, result: { ...readyVerdict(work), endpoint: { ...readyVerdict(work).endpoint, control_home: rootDir } } })}\n`
            )
          })
        })
        await new Promise<void>(resolve => srv.listen(path.join(rootDir, 'gateway.sock'), resolve))
        await fs.chmod(path.join(rootDir, 'gateway.sock'), 0o600)
        await fs.chmod(rootDir, 0o700)

        return () => new Promise(resolve => srv.close(resolve))
      }

      const closeSticky = await setup(stickyRoot)
      try {
        expect((await attach({ hermesHome: stickyRoot, profile: 'work' }))?.gatewayEndpoint.control_home).toBe(
          stickyRoot
        )
      } finally {
        await closeSticky()
      }

      for (const mode of [0o777, 0o775]) {
        const nested = path.join(openParent, `m${mode.toString(8)}`)
        await fs.mkdir(nested)
        const closeNested = await setup(nested)
        await fs.chmod(openParent, mode)
        asked = []
        try {
          expect(await attach({ hermesHome: nested, profile: 'work' })).toBeNull()
          expect(asked).toEqual([])
        } finally {
          await closeNested()
          await fs.chmod(openParent, 0o700)
        }
      }

      // Pointer target inside a non-sticky 0777 parent is also refused on the 0775 fallback.
      const work = path.join(stickyRoot, 'profiles', 'work')
      await fs.rm(path.join(stickyRoot, 'gateway.sock'), { force: true })
      const hash = crypto.createHash('sha256').update(stickyRoot).digest('hex').slice(0, 16)
      const ptrDir = path.join(openParent, `hermes-gw-${hash}`)
      await fs.mkdir(ptrDir, { mode: 0o700 })
      await fs.chmod(ptrDir, 0o700)
      const ptrSock = path.join(ptrDir, 'control.sock')
      const ptrSrv = net.createServer()
      await new Promise<void>(resolve => ptrSrv.listen(ptrSock, resolve))
      await fs.chmod(ptrSock, 0o600)
      await fs.writeFile(path.join(stickyRoot, 'gateway.sock.path'), ptrSock)
      await fs.chmod(path.join(stickyRoot, 'gateway.sock.path'), 0o600)
      await fs.chmod(openParent, 0o777)
      try {
        expect(await attach({ hermesHome: stickyRoot, profile: path.basename(work) })).toBeNull()
      } finally {
        await new Promise(resolve => ptrSrv.close(resolve))
        await fs.chmod(openParent, 0o700)
      }
    } finally {
      await fs.rm(stickyRoot, { recursive: true, force: true })
      await fs.rm(openParent, { recursive: true, force: true })
    }
  })

  const verdicts: [string, (ready: ReturnType<typeof readyVerdict>) => object][] = [
    ['is draining for a restart', ready => ({ ...ready, state: 'draining', reason_code: 'restart_wait' })],
    ['has no endpoint', ready => ({ ...ready, state: 'absent', attachable: false, endpoint: null })],
    ['is fenced by an update', ready => ({ ...ready, update_fenced: true })],
    ['serves sessions only', ready => ({ ...ready, endpoint: { ...ready.endpoint, sessions_only: true } })],
    ['outlived an update', ready => ({ ...ready, endpoint: { ...ready.endpoint, code_sha: OTHER } })],
    [
      'belongs to another install',
      ready => ({ ...ready, install_code_sha: OTHER, endpoint: { ...ready.endpoint, code_sha: OTHER } })
    ],
    ['cannot name its commit', ready => ({ ...ready, endpoint: { ...ready.endpoint, code_sha: null } })],
    ['names another home', ready => ({ ...ready, endpoint: { ...ready.endpoint, profile_id: '/elsewhere' } })],
    [
      'advertises a host that is not loopback',
      ready => ({ ...ready, endpoint: { ...ready.endpoint, api_origin: 'http://10.0.0.2:4321' } })
    ]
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
    const git = (...args: string[]) =>
      execFileSync('git', ['-C', installRoot, '-c', 'user.name=t', '-c', 'user.email=t@example.com', ...args])
        .toString()
        .trim()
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
