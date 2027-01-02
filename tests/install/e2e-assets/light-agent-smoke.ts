/**
 * Installed Hermes Light adds the full agent to this computer, as a person does it: the welcome screen downloads
 * it, the app chats with it, still does after a relaunch, and Settings removes it again with the chats kept.
 *
 * `--releases` is a folder served as the release origin. It holds `releases/tag/<tag>/`, with the archive and manifest
 * `scripts/releases/local_agent.py pack` made from full Desktop's payload of the same tag and commit as the app.
 */
import fs from 'node:fs'
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import { createRequire } from 'node:module'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'

import { runDesktopChatSmoke, waitForChatReady } from '../../../tests-js/scripts/desktop-chat-smoke.ts'
import { _electron, type ElectronApplication, type Page, z } from '../../../tests-js/scripts/e2e-driver-deps.ts'
import { writeEnvFile, writeMockProviderConfig } from '../../../tests-js/scripts/mock-provider-config.ts'
import { startMockServer } from '../../../tests-js/scripts/mock-server.ts'

import { captureFailureScreens, gracefulClose, redact } from './desktop-smoke.ts'
import { isolatedKeychainArgs, smokeEnvironment } from './smoke-env.mjs'

const require = createRequire(import.meta.url)
const { pickAppWindow }: { pickAppWindow: (app: ElectronApplication, log: (message: string) => void) => Promise<Page> } = require('./update-ui.cjs')
const { prepareWindowForInput }: { prepareWindowForInput: (app: ElectronApplication, page: Page) => Promise<void> } = require('./window-input.cjs')

const absolutePath = z.string().refine(path.isAbsolute, 'Expected an absolute path')

const optionsSchema = z.object({
  exe: absolutePath, releases: absolutePath, work: absolutePath, out: absolutePath, 'expect-commit': z.string().regex(/^[0-9a-f]{40}$/),
})

type Options = z.infer<typeof optionsSchema>

interface LocalAgentState { status: string; error: string | null; detail?: string }

interface AgentWindow extends Window {
  hermesDesktop?: {
    getConnection: () => Promise<{ baseUrl: string; mode?: string }>
    localAgent?: { act: (action: 'state') => Promise<LocalAgentState> }
  }
}

function serveReleases(root: string): Promise<http.Server> {
  const server = http.createServer((req, res): void => {
    const file = path.join(root, decodeURIComponent(new URL(req.url ?? '/', 'http://x').pathname))

    if (!file.startsWith(path.join(root, 'releases')) || !fs.existsSync(file)) { res.writeHead(404).end(); return }

    const { size } = fs.statSync(file)
    const start = Number(/bytes=(\d+)-/.exec(req.headers.range ?? '')?.[1] ?? 0)
    res.writeHead(start ? 206 : 200, { 'content-length': size - start, ...(start ? { 'content-range': `bytes ${start}-${size - 1}/${size}` } : {}) })
    fs.createReadStream(file, { start }).pipe(res)
  })

  return new Promise((resolve): void => { server.listen(0, '127.0.0.1', (): void => resolve(server)) })
}

const agentState = (page: Page): Promise<LocalAgentState> => page.evaluate(async (): Promise<LocalAgentState> => {
  // SAFETY: the desktop preload owns this bridge.
  const bridge = (window as AgentWindow).hermesDesktop?.localAgent

  if (!bridge) { throw new Error('This Light cannot add an agent') }

  return bridge.act('state')
})

async function waitForState(page: Page, wanted: string, minutes: number): Promise<void> {
  for (const deadline = Date.now() + minutes * 60_000; ;) {
    // The app reloads its page once the agent is gone.
    const state = await agentState(page).catch((error: Error): LocalAgentState => {
      if (!/context was destroyed/i.test(error.message)) { throw error }

      return { status: 'reloading', error: null }
    })

    if (state.status === wanted && !state.error) { return }
    if (state.error || Date.now() > deadline) { throw new Error(`Expected the agent to be ${wanted}: ${JSON.stringify(state)}`) }
    await new Promise((resolve): void => { setTimeout(resolve, 1000) })
  }
}

async function verifyLocal(page: Page): Promise<void> {
  const mode = await page.evaluate(async (): Promise<string | undefined> => (await (window as AgentWindow).hermesDesktop?.getConnection())?.mode)

  if (mode !== 'local') { throw new Error(`The app is not on the agent of this computer but on a ${mode} one`) }
}

async function removeFromSettings(app: ElectronApplication, page: Page, out: string): Promise<void> {
  await page.evaluate((): void => { window.location.hash = '#/settings?tab=gateway' })
  const row = page.getByRole('button', { name: 'Remove', exact: true }).first()
  await row.click({ timeout: 60_000 })
  await page.screenshot({ path: path.join(out, 'light-agent-remove.png') }).catch((): void => {})
  await page.getByRole('button', { name: 'Remove', exact: true }).first().click({ timeout: 60_000 })
  await waitForState(page, 'available', 10)
  await page.getByRole('button', { name: 'Run Hermes on this computer' }).waitFor({ timeout: 60_000 })
  await page.screenshot({ path: path.join(out, 'light-agent-removed.png') }).catch((): void => {})
}

async function launch<T>(options: Options, phase: string, env: NodeJS.ProcessEnv, use: (app: ElectronApplication, page: Page) => Promise<T>): Promise<T> {
  const lines: string[] = []
  const log = (chunk: Buffer | string): void => { lines.push(redact(chunk.toString())) }
  const app = await _electron.launch({ executablePath: options.exe, args: isolatedKeychainArgs([]), cwd: env.HOME, env: env as Record<string, string>, timeout: 120_000 })
  let page: Page | undefined
  let closed = false

  try {
    app.process().stdout?.on('data', log)
    app.process().stderr?.on('data', log)
    page = await pickAppWindow(app, log)
    await prepareWindowForInput(app, page)
    const result = await use(app, page)
    await gracefulClose(app)
    closed = true

    return result
  } catch (error) {
    await captureFailureScreens(page, options.out, phase)
    throw error
  } finally {
    fs.writeFileSync(path.join(options.out, `desktop-app-${phase}.log`), lines.join('\n'))

    if (!closed) { await gracefulClose(app).catch((): void => { app.process().kill('SIGKILL') }) }
  }
}

export async function runLightAgentSmoke(options: Options): Promise<void> {
  fs.mkdirSync(options.out, { recursive: true })
  const home = path.join(options.work, 'home')
  const env = smokeEnvironment(process.env, home, path.join(options.work, 'user-data'))

  for (const dir of [path.join(options.work, 'user-data'), env.HOME, env.APPDATA, env.LOCALAPPDATA, env.XDG_CONFIG_HOME, env.XDG_DATA_HOME, env.XDG_CACHE_HOME]) {
    fs.mkdirSync(dir, { recursive: true })
  }
  const mock = await startMockServer()
  const server = await serveReleases(options.releases)

  try {
    writeMockProviderConfig(home, mock.url)
    writeEnvFile(home, 'e2e-mock-key', mock.url)
    const { port } = server.address() as AddressInfo
    fs.appendFileSync(path.join(home, 'config.yaml'), `\nupdates:\n  desktop_feed_base_url: http://127.0.0.1:${port}\n`)
    const chat = { mockUrl: mock.url, outDir: options.out, expectCommit: options['expect-commit'], discoverySplash: 'dismiss' as const, provenanceCommit: options['expect-commit'] }

    await launch(options, 'installed', env, async (_app, page): Promise<void> => {
      await page.getByRole('button', { name: 'Run Hermes on this computer' }).click({ timeout: 120_000 })
      await page.getByRole('button', { name: 'Install', exact: true }).waitFor({ timeout: 60_000 })
      await page.screenshot({ path: path.join(options.out, 'light-agent-offer.png') }).catch((): void => {})
      await page.getByRole('button', { name: 'Install', exact: true }).click()
      await waitForState(page, 'ready', 20)
      await waitForChatReady(page, 300_000, { discoverySplash: 'dismiss' })
      await verifyLocal(page)
      await runDesktopChatSmoke(page, { ...chat, phase: 'installed' })
    })

    await launch(options, 'relaunch', env, async (app, page): Promise<void> => {
      await waitForChatReady(page, 300_000, { discoverySplash: 'dismiss' })
      await verifyLocal(page)
      await runDesktopChatSmoke(page, { ...chat, phase: 'relaunch' })
      await removeFromSettings(app, page, options.out)
    })

    const kept = ['state.db', 'config.yaml'].filter((name): boolean => fs.existsSync(path.join(home, name)))

    if (kept.length !== 2) { throw new Error(`Removing the agent deleted the user's data; only ${kept.join(', ')} is left`) }

    console.log('light agent: added, chatted, relaunched, chatted, removed; chats kept')
  } finally {
    server.close()
    await mock.close()
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { values } = parseArgs({ options: {
    exe: { type: 'string' }, releases: { type: 'string' }, work: { type: 'string' }, out: { type: 'string' }, 'expect-commit': { type: 'string' },
  } })

  try {
    await runLightAgentSmoke(optionsSchema.parse(values))
  } catch (error) {
    console.error(redact(error instanceof Error ? error.stack ?? error.message : String(error)))
    process.exitCode = 1
  }
}
