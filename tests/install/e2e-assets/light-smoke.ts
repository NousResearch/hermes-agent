/**
 * Fresh-install smoke for Hermes Light, which carries no agent. The gateway is a real
 * `hermes serve` this driver starts from the checkout, under its own home; the installed app
 * connects to it through the welcome screen, chats, quits, then relaunches still connected
 * and chats again. Nothing Light owns may run or contain an agent.
 */
import { type ChildProcess, spawn } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import net from 'node:net'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'

import { runDesktopChatSmoke, waitForChatReady } from '../../../tests-js/scripts/desktop-chat-smoke.ts'
import { _electron, type ElectronApplication, type Page, z } from '../../../tests-js/scripts/e2e-driver-deps.ts'
import { writeEnvFile, writeMockProviderConfig } from '../../../tests-js/scripts/mock-provider-config.ts'
import { startMockServer } from '../../../tests-js/scripts/mock-server.ts'

import { captureFailureScreens, gracefulClose, redact, withinDeadline } from './desktop-smoke.ts'
import { isolatedKeychainArgs, smokeEnvironment } from './smoke-env.mjs'

const require = createRequire(import.meta.url)
const { pickAppWindow }: { pickAppWindow: (app: ElectronApplication, log: (message: string) => void) => Promise<Page> } = require('./update-ui.cjs')
const { prepareWindowForInput }: { prepareWindowForInput: (app: ElectronApplication, page: Page) => Promise<void> } = require('./window-input.cjs')
const REPO_ROOT = fileURLToPath(new URL('../../..', import.meta.url))

const absolutePath = z.string().refine(path.isAbsolute, 'Expected an absolute path')

const optionsSchema = z.object({
  exe: absolutePath, python: absolutePath, work: absolutePath, out: absolutePath,
  'expect-commit': z.string().regex(/^[0-9a-f]{40}$/),
})

type LightSmokeOptions = z.infer<typeof optionsSchema>
type LightPhase = 'installed' | 'relaunch'

interface Gateway {
  url: string
  token: string
  home: string
  stop: () => Promise<void>
}

interface LightWindow extends Window {
  hermesDesktop?: {
    getConnection: () => Promise<{ baseUrl: string; mode?: string }>
    remoteOnlyBackend?: boolean
  }
}

async function freePort(): Promise<number> {
  const server = net.createServer()
  await new Promise<void>((resolve, reject): void => { server.once('error', reject).listen(0, '127.0.0.1', resolve) })
  const { port } = z.object({ port: z.number() }).parse(server.address())
  await new Promise<void>((resolve): void => { server.close((): void => resolve()) })

  return port
}

/** `serve` runs its gateway detached, so it outlives `serve`; only its state file in this private home names it. */
function stopDetachedGateway(home: string): void {
  const file = path.join(home, 'gateway_state.json')

  if (!fs.existsSync(file)) { return }

  const { pid } = z.object({ pid: z.number().int().min(2) }).parse(JSON.parse(fs.readFileSync(file, 'utf8')))

  try {
    process.kill(pid, 'SIGKILL')
  } catch (error) {
    if (!(error instanceof Error && 'code' in error && error.code === 'ESRCH')) { throw error }
  }
}

/** The "other computer": the checkout's own agent, sharing no home, state or settings with the app. */
async function startGateway(options: LightSmokeOptions, mockUrl: string): Promise<Gateway> {
  const root = path.join(options.work, 'gateway')
  const home = path.join(root, 'hermes-home')
  const env = { ...smokeEnvironment(process.env, home, path.join(root, 'unused-user-data')) }
  delete (env as Partial<typeof env>).HERMES_DESKTOP_USER_DATA_DIR
  fs.mkdirSync(env.HOME, { recursive: true })
  writeMockProviderConfig(home, mockUrl)
  writeEnvFile(home, 'e2e-mock-key', mockUrl)
  const token = randomBytes(24).toString('base64url')
  const port = await freePort()
  const url = `http://127.0.0.1:${port}`
  const log = fs.openSync(path.join(options.out, 'light-gateway.log'), 'w')

  const child: ChildProcess = spawn(options.python, ['-m', 'hermes_cli.main', 'serve', '--host', '127.0.0.1', '--port', String(port)], {
    cwd: root, stdio: ['ignore', log, log],
    env: { ...env, PYTHONPATH: REPO_ROOT, PYTHONUTF8: '1', HERMES_DASHBOARD_SESSION_TOKEN: token,
      HERMES_GATEWAY_LOCK_DIR: path.join(root, 'gateway-locks'),
      // A fresh home would otherwise download the default plugins behind this smoke's back.
      HERMES_DISABLE_LAZY_INSTALLS: '1' },
  })

  const exited = new Promise<void>((resolve): void => { child.once('exit', (): void => resolve()) })

  const stop = async (): Promise<void> => {
    if (child.exitCode === null && child.signalCode === null) { child.kill('SIGKILL') }
    await exited
    fs.closeSync(log)
    stopDetachedGateway(home)
  }

  // A Windows ARM64 runner compiles the checkout's bytecode on this first start.
  for (const deadline = Date.now() + 240_000; ;) {
    if (child.exitCode !== null) { throw new Error(`hermes serve exited ${child.exitCode} before it was ready; see light-gateway.log`) }

    const ready = await fetch(`${url}/api/status`, { headers: { Authorization: `Bearer ${token}` } }).then((r): boolean => r.ok, (): boolean => false)

    if (ready) { return { url, token, home, stop } }

    if (Date.now() > deadline) {
      await stop()
      throw new Error('hermes serve never answered /api/status; see light-gateway.log')
    }

    await new Promise((resolve): void => { setTimeout(resolve, 500) })
  }
}

/** The steps a person takes to point a fresh Light at an agent they already run. */
async function connectFromWelcome(page: Page, gateway: Gateway): Promise<void> {
  await page.getByRole('button', { name: 'Other ways to use Hermes' }).click({ timeout: 120_000 })
  await page.getByRole('button', { name: 'Connect to a self-hosted agent' }).click()
  await page.getByLabel('Hermes gateway URL', { exact: true }).fill(gateway.url)
  await page.getByLabel('Session token', { exact: true }).fill(gateway.token, { timeout: 60_000 })
  await page.getByRole('button', { name: 'Test connection', exact: true }).click()
  await page.getByRole('button', { name: 'Connect', exact: true }).click({ timeout: 60_000 })
}

/** What only a remote-only app may report: the installed executable, no agent of its own, our gateway. */
async function verifyRemoteOnly(app: ElectronApplication, page: Page, gateway: Gateway): Promise<{ resources: string; baseUrl: string }> {
  // SAFETY: this callback runs in Electron main, whose process includes resourcesPath.
  const resources = await app.evaluate((): string => (process as NodeJS.Process & { resourcesPath: string }).resourcesPath)

  if (fs.existsSync(path.join(resources, 'agent-payload'))) { throw new Error('Hermes Light carries an agent payload') }

  const connection = await page.evaluate(async (): Promise<{ baseUrl: string; mode?: string; remoteOnly?: boolean }> => {
    // SAFETY: the desktop preload owns this bridge.
    const bridge = (window as LightWindow).hermesDesktop

    if (!bridge) { throw new Error('Desktop connection bridge is unavailable') }

    const { baseUrl, mode } = await bridge.getConnection()

    return { baseUrl, mode, remoteOnly: bridge.remoteOnlyBackend }
  })

  if (connection.mode !== 'remote' || connection.remoteOnly !== true || new URL(connection.baseUrl).origin !== gateway.url) {
    throw new Error(`Hermes Light is not on the remote gateway: ${JSON.stringify({ ...connection, baseUrl: new URL(connection.baseUrl).origin })}`)
  }

  return { resources, baseUrl: gateway.url }
}

async function runPhase(options: LightSmokeOptions, phase: LightPhase, gateway: Gateway, mockUrl: string): Promise<void> {
  const home = path.join(options.work, 'home')
  const userData = path.join(options.work, 'user-data')
  const env = smokeEnvironment(process.env, home, userData)
  // Electron resolves these shell folders before app 'ready' and dies when one is missing.
  for (const dir of [userData, env.HOME, env.APPDATA, env.LOCALAPPDATA, env.XDG_CONFIG_HOME, env.XDG_DATA_HOME, env.XDG_CACHE_HOME]) {
    fs.mkdirSync(dir, { recursive: true })
  }
  const lines: string[] = []
  let app: ElectronApplication | undefined
  let page: Page | undefined

  try {
    const launched = await _electron.launch({ executablePath: options.exe, args: isolatedKeychainArgs([]), cwd: env.HOME, env, timeout: 120_000 })
    app = launched
    launched.process().stdout?.on('data', (chunk: Buffer): void => { lines.push(redact(chunk.toString())) })
    launched.process().stderr?.on('data', (chunk: Buffer): void => { lines.push(redact(chunk.toString())) })
    let stage = 'picking the app window'

    const { picked, remote } = await withinDeadline((async () => {
      const picked = await pickAppWindow(launched, (message: string): void => { lines.push(redact(message)) })
      page = picked
      stage = 'preparing the window for input'
      await prepareWindowForInput(launched, picked)

      if (phase === 'installed') {
        stage = 'connecting from the welcome screen'
        await picked.screenshot({ path: path.join(options.out, 'light-welcome.png') }).catch((): void => {})
        await connectFromWelcome(picked, gateway)
      }

      stage = 'waiting for the chat to become ready'
      await waitForChatReady(picked, 180_000, { discoverySplash: 'dismiss' })
      stage = 'checking the connection'

      return { picked, remote: await verifyRemoteOnly(launched, picked, gateway) }
    })(), 480_000, (): string => stage)

    const chat = await runDesktopChatSmoke(picked, {
      mockUrl, phase, outDir: options.out, expectCommit: options['expect-commit'], discoverySplash: 'forbid',
      provenanceCommit: options['expect-commit'],
    })

    await gracefulClose(launched)
    app = undefined
    // Light keeps its own settings here; an agent's state would mean something ran locally.
    const local = ['state.db', 'gateway_state.json', '.env'].filter((name: string): boolean => fs.existsSync(path.join(home, name)))

    if (local.length) { throw new Error(`Hermes Light left agent state on this computer: ${local.join(', ')}`) }

    fs.writeFileSync(path.join(options.out, `desktop-chat-${phase}.json`), `${JSON.stringify({ ...chat, executable: options.exe, remote }, null, 2)}\n`)
  } catch (error) {
    await captureFailureScreens(page, options.out, phase)
    throw error
  } finally {
    fs.writeFileSync(path.join(options.out, `desktop-app-${phase}.log`), lines.join('\n'))

    if (app) {
      const stuck = app
      await gracefulClose(stuck).catch((error: Error): void => { console.error(redact(error.message)); stuck.process().kill('SIGKILL') })
    }
  }
}

export async function runLightSmoke(options: LightSmokeOptions): Promise<void> {
  fs.mkdirSync(options.out, { recursive: true })
  const mock = await startMockServer()

  try {
    const gateway = await startGateway(options, mock.url)

    try {
      await runPhase(options, 'installed', gateway, mock.url)
      await runPhase(options, 'relaunch', gateway, mock.url)
    } finally {
      await gateway.stop()
    }
  } finally {
    await mock.close()
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { values } = parseArgs({ options: {
    exe: { type: 'string' }, python: { type: 'string' }, work: { type: 'string' }, out: { type: 'string' }, 'expect-commit': { type: 'string' },
  } })

  // Playwright leaves sibling watchers' rejections unhandled when the app dies at launch (see desktop-smoke.ts).
  process.on('unhandledRejection', (reason: unknown): void => {
    console.error(`unhandled rejection: ${redact(String(reason))}`)
    process.exitCode = 1
  })

  try {
    await runLightSmoke(optionsSchema.parse(values))
  } catch (error) {
    console.error(redact(String(error)))
    process.exitCode = 1
  }
}
