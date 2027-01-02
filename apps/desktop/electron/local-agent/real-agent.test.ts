/** Light's whole life with a real agent on this system: pack, serve, download, unpack, start, update, repair, remove.
 *
 *  Needs a full Desktop payload built from this checkout, so it is skipped unless these are set:
 *    HERMES_LIGHT_AGENT_PAYLOAD  an `agent-payload` folder
 *    HERMES_LIGHT_AGENT_PYTHON   Python 3.14 with the checkout's dependencies, for the packer
 *    HERMES_LIGHT_AGENT_WORK     an empty folder with about 12 GB free
 *    HERMES_LIGHT_AGENT_LOGIN=1  also turn "Start at login" on. Only on a machine that is thrown away:
 *                                it registers a real launchd agent, systemd unit or Windows task.
 */
import { execFileSync, spawn } from 'node:child_process'
import { once } from 'node:events'
import fs from 'node:fs'
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import os from 'node:os'
import path from 'node:path'

import { afterAll, beforeAll, expect, test, vi } from 'vitest'

import type { PayloadInfo } from '../payload-backend'

import type * as LightHost from './host'
import type { LocalAgentAction, LocalAgentAutostart, LocalAgentState } from './types'

const SOURCE = process.env.HERMES_LIGHT_AGENT_PAYLOAD ?? ''
const PYTHON = process.env.HERMES_LIGHT_AGENT_PYTHON ?? ''
const WORK = process.env.HERMES_LIGHT_AGENT_WORK ?? ''
const LOGIN = process.env.HERMES_LIGHT_AGENT_LOGIN === '1'
const REPO = path.resolve(import.meta.dirname, '../../../..')
const TARGET = `${process.platform}-${process.arch}`
const WINDOWS = process.platform === 'win32'
const MAC = process.platform === 'darwin'
const MINUTE = 60_000

// Stable, whose archives are under the attempt that built them.
const OLD = { tag: 'v9.0.0', archive: 'rc.1-v9.0.0', version: '9.0.0' }
const NEW = { tag: 'v9.0.1', archive: 'rc.2-v9.0.1', version: '9.0.1' }

const handlers = new Map<string, (value: unknown) => Promise<unknown>>()

vi.mock('electron', () => {
  const sender = { mainFrame: {} }

  return {
    app: { whenReady: async () => undefined },
    BrowserWindow: { fromWebContents: () => ({ webContents: sender }), getAllWindows: () => [] },
    ipcMain: {
      handle: (channel: string, run: (event: unknown, value: unknown) => Promise<unknown>) =>
        handlers.set(channel, value => run({ sender, senderFrame: sender.mainFrame }, value))
    }
  }
})

const say = (line: string) => process.stderr.write(`[real agent] ${line}\n`)

let home: string
let hermesHome: string
let server: http.Server

function pack(payload: string, { tag, archive }: typeof OLD): void {
  const manifest = JSON.parse(fs.readFileSync(path.join(payload, 'manifest.json'), 'utf8'))
  const file = path.join(payload, manifest.repo, 'install-stamp.json')
  const stamp = JSON.parse(fs.readFileSync(file, 'utf8'))
  fs.writeFileSync(file, JSON.stringify({ ...stamp, tag }))
  const out = path.join(WORK, 'releases', 'tag', archive)
  const args = ['--payload', payload, '--out', out, '--tag', tag, '--archive', archive]
  execFileSync(
    PYTHON,
    ['-m', 'scripts.releases.local_agent', 'pack', ...args, '--commit', stamp.commit, '--target', TARGET],
    { cwd: REPO, stdio: 'inherit', env: { ...process.env, PYTHONPATH: REPO } }
  )
  // What publish() does once the release is admitted.
  fs.mkdirSync(path.join(WORK, 'releases', 'tag', tag), { recursive: true })
  const name = `hermes-agent-${TARGET}.json`
  fs.renameSync(path.join(out, `staged-${name}`), path.join(WORK, 'releases', 'tag', tag, name))
}

function serve(): Promise<void> {
  server = http.createServer((req, res) => {
    const file = path.join(WORK, decodeURIComponent(req.url ?? ''))

    if (!file.startsWith(path.join(WORK, 'releases')) || !fs.existsSync(file)) {
      res.writeHead(404).end()

      return
    }

    const { size } = fs.statSync(file)
    const start = Number(/bytes=(\d+)-/.exec(req.headers.range ?? '')?.[1] ?? 0)
    const range = start ? { 'content-range': `bytes ${start}-${size - 1}/${size}` } : {}
    res.writeHead(start ? 206 : 200, { 'content-length': size - start, ...range })
    fs.createReadStream(file, { start }).pipe(res)
  })

  return new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
}

interface Light {
  host: Pick<typeof LightHost, 'prepareLocalAgentUpdate'>
  act: (action: LocalAgentAction) => Promise<LocalAgentState>
  /** Acts, then follows the job it started to its end. */
  finish: (action: LocalAgentAction) => Promise<LocalAgentState>
  autostart: (enabled?: boolean) => Promise<LocalAgentAutostart>
  payload: () => Promise<PayloadInfo>
  ensure: () => Promise<number>
}

/** A new process of the app at `tag`, as far as its modules can tell. */
async function light({ tag }: typeof OLD): Promise<Light> {
  vi.resetModules()
  vi.stubGlobal('__HERMES_INSTALL_STAMP__', { payload: 'light', tag, updateMechanism: 'external' })
  handlers.clear()
  const host = await import('./host')
  const { runGatewayEnsure } = await import('../local-gateway')
  const { bundledBackend } = await import('../payload-backend')
  const { normalizeRegistry } = await import('../connection-registry')
  const registry = normalizeRegistry({ version: 2, primary: '', connections: [] })
  host.registerLocalAgent({
    enabled: true,
    hermesHome,
    cwd: () => home,
    log: say,
    routing: {
      readRegistry: () => registry,
      writeRegistry: () => undefined,
      readConfig: () => ({}),
      writeConfig: () => undefined,
      route: () => null,
      assertCanChange: () => undefined,
      announce: () => undefined,
      resumeSetup: () => false,
      clearFailure: () => undefined,
      primaryIsRemote: () => true,
      teardownPrimary: async () => undefined,
      resetPrimary: async () => undefined,
      applyPrimary: () => undefined,
      pool: new Map()
    }
  })
  const call = (name: string, value?: unknown) => handlers.get(`hermes:local-agent:${name}`)!(value)
  const act = (action: LocalAgentAction) => call('act', action) as Promise<LocalAgentState>
  const payload = async () => (await host.runnablePayload(false, say, hermesHome))!

  return {
    host,
    act,
    payload,
    finish: async action => {
      await act(action)
      let state = await act('state')

      while (['downloading', 'installing', 'removing'].includes(state.status)) {
        await new Promise(resolve => setTimeout(resolve, 500))
        state = await act('state')
      }

      say(`${action}: ${JSON.stringify(state)}`)

      return state
    },
    autostart: enabled => call(enabled === undefined ? 'autostart' : 'set-autostart', enabled) as never,
    ensure: async () => {
      const backend = bundledBackend(await payload(), ['gateway', 'ensure', '--json'], process.env)

      // Like the app: a gateway that is still starting is asked again.
      await vi.waitFor(
        async () => {
          const done = await runGatewayEnsure(backend, home, hermesHome)
          expect([done.code, done.stdout, done.stderr]).toEqual([0, expect.stringContaining('"ready"'), expect.anything()])
        },
        { timeout: 3 * MINUTE, interval: 1000 }
      )
      say(`gateway: PID ${gatewayPid()}`)

      return gatewayPid()
    }
  }
}

const alive = (pid: number) => {
  try {
    return process.kill(pid, 0)
  } catch {
    return false
  }
}

const gatewayPid = (): number => {
  try {
    return JSON.parse(fs.readFileSync(path.join(hermesHome, 'gateway.pid'), 'utf8')).pid
  } catch {
    return 0
  }
}

const loginItems = () => {
  const dirs = WINDOWS
    ? [path.join(hermesHome, 'gateway-service')]
    : [path.join(home, MAC ? 'Library/LaunchAgents' : '.config/systemd/user')]

  return dirs
    .flatMap(dir => (fs.existsSync(dir) ? fs.readdirSync(dir).map(name => path.join(dir, name)) : []))
    .filter(file => /\.(plist|service|vbs|cmd)$/.test(file) && /hermes.gateway/i.test(path.basename(file)))
}

const loginText = () =>
  loginItems()
    .map(file => fs.readFileSync(file))
    .map(raw => raw.toString(raw[0] === 0xff && raw[1] === 0xfe ? 'utf16le' : 'utf8'))
    .join('\n')

const userPath = () =>
  execFileSync(
    'powershell.exe',
    ['-NoProfile', '-Command', "[Environment]::GetEnvironmentVariable('Path','User')"],
    { encoding: 'utf8' }
  )

/** The command a new terminal would run from this agent, or null. `shim` names it: `hermes` only in a stable build. */
function cli(store: string, shim: string): null | string {
  const command = path.join(...(WINDOWS ? [store, 'current', 'bin'] : [home, '.local', 'bin']), path.basename(shim))
  const reachable = WINDOWS ? userPath().includes(path.dirname(command)) : true

  return reachable && fs.existsSync(command) ? command : null
}

beforeAll(async () => {
  if (!SOURCE) {
    return
  }

  // A login item belongs to the account, so it needs the account's own home.
  home = LOGIN ? os.homedir() : path.join(WORK, 'user home')
  hermesHome = path.join(WORK, 'hermes home')
  fs.mkdirSync(hermesHome, { recursive: true })
  fs.mkdirSync(home, { recursive: true })
  const payload = path.join(WORK, 'source', 'agent-payload')
  fs.cpSync(SOURCE, payload, { recursive: true, verbatimSymlinks: true, mode: fs.constants.COPYFILE_FICLONE })
  pack(payload, OLD)
  pack(payload, NEW)
  await serve()
  const { port } = server.address() as AddressInfo
  fs.writeFileSync(
    path.join(hermesHome, 'config.yaml'),
    `updates:\n  desktop_feed_base_url: http://127.0.0.1:${port}\n`
  )
  vi.stubEnv('HERMES_HOME', hermesHome)

  if (!LOGIN) {
    vi.stubEnv('HOME', home)
    vi.stubEnv('USERPROFILE', home)
    vi.stubEnv('XDG_DATA_HOME', '')
    vi.stubEnv('XDG_CONFIG_HOME', '')
    vi.stubEnv('XDG_CACHE_HOME', '')
  }
}, 30 * MINUTE)

afterAll(() => {
  server?.closeAllConnections()
  server?.close()
  vi.unstubAllEnvs()
  vi.unstubAllGlobals()
})

test.runIf(SOURCE)(
  'a real agent is added, started, updated, repaired and removed',
  async () => {
    // Add.
    let app = await light(OLD)
    expect(await app.act('state')).toMatchObject({ status: 'available', size: expect.any(Number) })
    expect(await app.finish('install')).toMatchObject({ status: 'ready', version: OLD.version, error: null })
    const first = await app.payload()
    const store = path.dirname(path.dirname(first.root))
    say(`store: ${store}`)

    // The source now carries NEW's stamp; every other file must be what was packed.
    const compare = [
      'import sys; from pathlib import Path; from pm.filesystem import long_root',
      'from scripts.releases.local_agent import _tree',
      // The owner's bits only: the umask of whoever unpacks it takes the rest.
      'own = lambda v: (v[0], v[1] & 0o700, v[2]) if v[0] == "file" else v',
      'a, b = ({k: own(v) for k, v in _tree(long_root(Path(p))).items()} for p in sys.argv[1:])',
      'print(len(a), sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))[:20])'
    ].join('\n')
    const compared = execFileSync(PYTHON, ['-c', compare, path.join(WORK, 'source', 'agent-payload'), first.root], {
      cwd: REPO,
      encoding: 'utf8',
      env: { ...process.env, PYTHONPATH: REPO }
    })
    say(`compared: ${compared.trim()}`)
    expect(compared).toMatch(/^\d{4,} \['agent-payload\/[^,]*install-stamp\.json'\]\s*$/)

    if (MAC) {
      expect(execFileSync('xattr', ['-r', first.root], { encoding: 'utf8', maxBuffer: 1e8 })).not.toContain('quarantine')
      const signed = (file: string) => {
        try {
          execFileSync('codesign', ['--verify', '--strict', file], { stdio: 'pipe' })

          return true
        } catch {
          return false
        }
      }
      const python = path.relative(first.root, fs.realpathSync(first.storePython))
      expect(signed(path.join(first.root, python))).toBe(signed(path.join(WORK, 'source', 'agent-payload', python)))
    }

    const command = cli(store, first.shim)
    expect(command).not.toBeNull()
    say(execFileSync(command!, ['--version'], { encoding: 'utf8' }).trim())

    // Start, and what the user saves while it runs.
    const pid = await app.ensure()
    expect(alive(pid)).toBe(true)
    fs.writeFileSync(path.join(hermesHome, 'keep-me.txt'), 'mine')

    if (LOGIN) {
      expect(await app.autostart(true)).toMatchObject({ available: true, enabled: true })
      expect(loginText()).toContain(path.basename(path.dirname(first.root)))
    }

    // Update: the running app fetches the agent of the next one, which moves everything over.
    await app.host.prepareLocalAgentUpdate(NEW.version, () => undefined)
    expect(alive(pid)).toBe(true)
    app = await light(NEW)
    const second = await app.payload()
    expect(second.root).not.toBe(first.root)
    expect(await app.act('state')).toMatchObject({ status: 'ready', version: NEW.version })
    await vi.waitFor(() => expect([alive(pid), gatewayPid() > 0]).toEqual([false, true]), {
      timeout: 3 * MINUTE,
      interval: 1000
    })
    await app.ensure()

    if (LOGIN) {
      expect(await app.autostart()).toMatchObject({ enabled: true })
      expect(loginText()).not.toContain(path.basename(path.dirname(first.root)))
    }

    // The old build goes at a later launch at the latest, once nothing runs from it.
    await vi.waitFor(
      async () => {
        app = await light(NEW)
        await app.payload()
        await new Promise(resolve => setTimeout(resolve, 3000))
        expect(fs.existsSync(first.root)).toBe(false)
      },
      { timeout: 3 * MINUTE, interval: 1000 }
    )

    // Repair.
    fs.rmSync(path.join(second.repoDir, 'install-stamp.json'))
    app = await light(NEW)
    expect(await app.act('state')).toMatchObject({ status: 'damaged' })
    expect(await app.finish('repair')).toMatchObject({ status: 'ready', version: NEW.version, error: null })
    const third = await app.payload()
    const running = await app.ensure()

    // Another program in the agent's files refuses removal, which changes nothing.
    const holder = spawn(third.storePython, ['-I', '-c', 'import time; print("up", flush=True); time.sleep(600)'])
    await once(holder.stdout, 'data')
    expect(await app.finish('remove')).toMatchObject({ status: 'ready', error: 'in-use' })
    expect(alive(running)).toBe(true)
    holder.kill()
    await once(holder, 'exit')

    // Remove.
    expect(await app.finish('remove')).toMatchObject({ status: 'available', error: null })
    expect([alive(running), gatewayPid()]).toEqual([false, 0])
    expect(loginItems()).toEqual([])
    expect(cli(store, first.shim)).toBeNull()
    expect(fs.existsSync(store) ? fs.readdirSync(store) : []).toEqual([])
    expect(fs.readFileSync(path.join(hermesHome, 'keep-me.txt'), 'utf8')).toBe('mine')
    expect(fs.existsSync(path.join(hermesHome, 'state.db'))).toBe(true)
    app = await light(NEW)
    expect(await app.act('state')).toMatchObject({ status: 'available' })

    // A full Desktop here is used in place of a download, and outlives being taken out of Light.
    if (MAC) {
      const resources = path.join(home, 'Applications', 'Hermes Light Proof.app', 'Contents', 'Resources')
      const payload = path.join(resources, 'agent-payload')
      fs.mkdirSync(resources, { recursive: true })
      fs.renameSync(path.join(WORK, 'source', 'agent-payload'), payload)
      app = await light(NEW)
      expect(await app.act('state')).toMatchObject({ status: 'existing' })
      expect(await app.finish('install')).toMatchObject({ status: 'ready', borrowed: true })
      const borrowed = await app.ensure()
      expect(await app.finish('remove')).toMatchObject({ error: null })
      expect([alive(borrowed), fs.existsSync(payload)]).toEqual([true, true])
      process.kill(borrowed)
      fs.rmSync(path.dirname(path.dirname(resources)), { recursive: true, force: true })
    }
  },
  45 * MINUTE
)
