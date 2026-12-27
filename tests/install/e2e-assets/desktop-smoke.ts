import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'

import { mountTypeFor } from '../../../apps/desktop/electron/appimage-payload-shared.mjs'
import { resolveDesktopHermesHome } from '../../../apps/desktop/electron/data-paths.mjs'
import { applyBundleEnvironment } from '../../../apps/desktop/scripts/bundle-env.mjs'
import { type ChatIdentity, readChatIdentity, runDesktopChatSmoke, waitForLaunchedChat } from '../../../tests-js/scripts/desktop-chat-smoke.ts'
import { assertBackendOrigin, localBackendProcess, readBundledBundleEnv, readBundledBundleEnvFromStamp, readInstallationCommit, reusedDesktopBuildCommit } from '../../../tests-js/scripts/desktop-smoke-process.ts'
import { _electron, type ElectronApplication, type Page, z } from '../../../tests-js/scripts/e2e-driver-deps.ts'
import { validateMockUrl, writeEnvFile, writeMockProviderConfig } from '../../../tests-js/scripts/mock-provider-config.ts'
import { type MockServer, startMockServer } from '../../../tests-js/scripts/mock-server.ts'

import { isolatedKeychainArgs, type SmokeEnvironment, smokeEnvironment, within } from './smoke-env.mjs'
import { sourceRuntimeSettleCommand } from './source-runtime-settle.mjs'

const require = createRequire(import.meta.url)
const { pickAppWindow }: { pickAppWindow: (app: ElectronApplication, log: (message: string) => void) => Promise<Page> } = require('./update-ui.cjs')
const { prepareWindowForInput }: { prepareWindowForInput: (app: ElectronApplication, page: Page) => Promise<void> } = require('./window-input.cjs')

const absolutePath = z.string().refine(path.isAbsolute, 'Expected an absolute path')
const optionsSchema = z.object({
  exe: absolutePath, root: absolutePath, origin: z.enum(['source', 'bundled']),
  home: absolutePath, 'user-data': absolutePath, out: absolutePath,
  phase: z.enum(['old', 'new', 'installed', 'relaunch']), 'expect-commit': z.string().regex(/^[0-9a-f]{40}$/),
  'launch-spec': absolutePath.optional(), 'mock-url': z.string().optional(),
  appimage: z.boolean().optional(), stamp: absolutePath.optional(),
})
type SmokeOptions = z.infer<typeof optionsSchema>

const launchSpecSchema = z.object({
  argv: z.array(z.string()).min(1), cwd: absolutePath,
  env: z.record(z.string(), z.string()), matchedShape: z.enum(['source', 'packaged']),
})

interface Launch {
  executablePath: string
  args: string[]
  cwd: string
  env: SmokeEnvironment
}

interface RunningDesktop {
  pid: number
  executable: string
  resources: string
  userData: string
  home: string
  appImage?: string | null
  appDir?: string | null
}

interface ElectronProcess extends NodeJS.Process {
  resourcesPath: string
}

export { smokeEnvironment }

/** The bundled app resolves its Hermes home the same way electron/data-paths.ts does:
 * an explicit HERMES_HOME wins, but a bundle-env clear (HERMES_HOME=null) empties it before
 * this runs, and the HERMES_DESKTOP_USER_DATA_DIR branch then resolves <userData>/hermes-home.
 * Seed both so the driver works against baked-clear bundles and plain source launches. */
export function candidateSmokeHermesHomes(home: string, userData: string): string[] {
  const fallback = path.join(userData, 'hermes-home')
  return home === fallback ? [home] : [home, fallback]
}

/** The home the app will resolve for a bundled artifact whose env defaults/clears
 * are known from its stamp. Replays the bundle banner over the launch env, then
 * runs the same resolver the app runs, so the driver can seed the home before
 * boot instead of pinning HERMES_HOME and hoping the artifact honors it. */
export function predictSmokeHermesHome(
  launchEnv: NodeJS.ProcessEnv,
  bundleEnv: Record<string, string | null>,
  platform: NodeJS.Platform = process.platform,
  home: string = platform === 'linux' ? launchEnv.HOME || os.homedir() : os.homedir(),
): string {
  const effective = applyBundleEnvironment(launchEnv, bundleEnv)
  return resolveDesktopHermesHome({ home, env: effective, platform, directoryExists: (): boolean => false, readWindowsHome: (): null => null })
}

/** A predicted home must be empty before the driver seeds it: the smoke tests a
 * fresh install, and a non-empty home means the prediction is wrong or the run
 * is dirty. Never wipe — a wrong prediction should fail loudly, not delete data. */
function requireEmptyHermesHome(home: string): void {
  if (!fs.existsSync(home)) {
    return
  }
  const entries = fs.readdirSync(home)
  if (entries.length > 0) {
    throw new Error(`Predicted Hermes home ${home} is not empty (${entries.length} entries); refusing to seed an existing profile`)
  }
}

/** After an update or relaunch the app reopens the profile the earlier phase left,
 * so the follow-up smoke expects state there. Reseeding it is safe only when the
 * prediction is one of this run's own homes, never a real profile the resolver fell through to. */
export function admitPredictedHermesHome(home: string, phase: SmokeOptions['phase'], runHomes: readonly string[]): void {
  if (phase !== 'new' && phase !== 'relaunch') {
    requireEmptyHermesHome(home)
    return
  }
  if (!runHomes.some((runHome: string): boolean => path.relative(runHome, home) === '')) {
    throw new Error(`Predicted Hermes home ${home} is not one of this run's homes (${runHomes.join(', ')}); refusing to seed it after the update`)
  }
}

export function resolveSmokeLaunch(options: SmokeOptions): Launch {
  const spec = options['launch-spec'] ? launchSpecSchema.parse(JSON.parse(fs.readFileSync(options['launch-spec'], 'utf8').replace(/^\uFEFF/, ''))) : null
  const env = smokeEnvironment({ ...process.env, ...spec?.env }, options.home, options['user-data'])
  let args: string[] = []
  let cwd = env.HOME!
  if (spec) {
    if (options.origin !== 'source') {
      throw new Error('A captured source launch specification cannot select a bundled backend')
    }
    if (!within(options.root, spec.cwd)) {
      throw new Error('Source launch cwd is outside the expected installation')
    }
    cwd = spec.cwd
    if (spec.matchedShape === 'source') {
      const index = spec.argv.indexOf('electron')
      if (index < 0 || !spec.argv.includes('.')) {
        throw new Error('Unsupported captured source launch shape')
      }
      args = [spec.cwd, ...spec.argv.slice(index + 1).filter((arg: string): boolean => arg !== '.')]
    } else {
      if (fs.realpathSync(spec.argv[0]) !== fs.realpathSync(options.exe)) {
        throw new Error('Launch spec executable differs from --exe')
      }
      args = spec.argv.slice(1)
    }
    const editableRoot = spec.env.HERMES_PYTHON_SRC_ROOT
    if (editableRoot) {
      if (!path.isAbsolute(editableRoot) || fs.realpathSync(editableRoot) !== fs.realpathSync(options.root)) {
        throw new Error('Captured HERMES_PYTHON_SRC_ROOT differs from the expected source installation')
      }
      env.HERMES_PYTHON_SRC_ROOT = editableRoot
    }
    // Retain the product-selected source interpreter, not the driver's activated Python.
    for (const key of ['HERMES_DESKTOP_PYTHON', 'HERMES_DESKTOP_HERMES', 'HERMES_DESKTOP_HERMES_ROOT']) {
      const value = spec.env[key]
      if (value) {
        if (!path.isAbsolute(value) || (key !== 'HERMES_DESKTOP_PYTHON' && !within(options.root, value))) {
          throw new Error(`Captured ${key} escapes the expected source installation`)
        }
        fs.accessSync(value)
        env[key] = value
      }
    }
  }
  return { executablePath: options.exe, args: isolatedKeychainArgs(args), cwd, env }
}

/** Select local through the persisted connection contract before any baked remote default can dial. */
function selectLocal(userData: string): void {
  const v1Path = path.join(userData, 'connection.json')
  const document = z.object({}).passthrough()
  const v1 = fs.existsSync(v1Path) ? document.parse(JSON.parse(fs.readFileSync(v1Path, 'utf8'))) : {}
  fs.writeFileSync(v1Path, JSON.stringify({ ...v1, mode: 'local' }), { mode: 0o600 })
  const v2Path = path.join(userData, 'connections.json')
  if (fs.existsSync(v2Path)) {
    const v2 = document.parse(JSON.parse(fs.readFileSync(v2Path, 'utf8')))
    fs.writeFileSync(v2Path, JSON.stringify({ ...v2, primary: 'local', launchMode: 'primary', lastUsed: 'local' }), { mode: 0o600 })
  }
}

interface BackendWindow extends Window {
  hermesDesktop?: {
    getConnection: () => Promise<{ baseUrl: string; mode?: string; logs: string[] }>
  }
}

async function backendConnection(page: Page): Promise<{ baseUrl: string; mode?: string; logs: string[] }> {
  return z.object({ baseUrl: z.string(), mode: z.string().optional(), logs: z.array(z.string()) }).parse(
    await page.evaluate(async (): Promise<{ baseUrl: string; mode?: string; logs: string[] }> => {
      // SAFETY: the desktop preload owns this bridge; its result is validated at the boundary.
      const bridge = (window as BackendWindow).hermesDesktop
      if (!bridge) { throw new Error('Desktop connection bridge is unavailable') }
      const { baseUrl, mode, logs } = await bridge.getConnection()
      return { baseUrl, mode, logs }
    }),
  )
}

export function redact(text: string): string {
  return text.replace(/([?&](?:token|ticket|key)=)[^&\s"']+/gi, '$1[redacted]')
    .replace(/((?:authorization|api[_ -]?key|token|secret|password)\s*[:=]\s*)(?:Bearer\s+)?[^\s,"']+/gi, '$1[redacted]')
}

function captureBackendLogs(homes: readonly string[], outDir: string, phase: string): void {
  for (const home of homes) {
    for (const name of ['desktop.log', 'errors.log', 'agent.log']) {
      const filename = path.join(home, 'logs', name)
      if (fs.existsSync(filename)) {
        const suffix = homes.length > 1 && home !== homes[0] ? `-${path.basename(path.dirname(home))}` : ''
        fs.writeFileSync(path.join(outDir, `desktop-${phase}-${name}${suffix}`), redact(fs.readFileSync(filename, 'utf8')))
      }
    }
  }
}

/**
 * A source update can be current under the CI driver's inherited environment
 * but still owe a dependency/product refresh in the clean app environment.
 * If Electron owns that first clean startup, its backend replaces the running
 * bundle and Electron intentionally relaunches; Playwright then reports the
 * expected renderer teardown as "Target crashed/closed". Settle the source
 * runtime before Electron starts, using the exact environment it will inherit.
 */
export function settleSourceDesktopRuntime(options: SmokeOptions, launch: Launch): void {
  if (options.origin !== 'source' || (options.phase !== 'old' && options.phase !== 'new')) { return }

  const invocation = sourceRuntimeSettleCommand(options.root, launch.env)
  const result = spawnSync(invocation.command, invocation.args, {
    cwd: options.root, env: launch.env, encoding: 'utf8', timeout: 20 * 60_000,
    maxBuffer: 16 * 1024 * 1024, windowsVerbatimArguments: invocation.windowsVerbatimArguments,
  })

  const transcript = [result.stdout, result.stderr].filter(Boolean).join('')
  fs.writeFileSync(path.join(options.out, `desktop-source-settle-${options.phase}.log`), redact(transcript))
  if (result.error) { throw result.error }

  if (result.status !== 0) {
    throw new Error(`Source runtime settle failed: exit=${result.status}, signal=${result.signal}`)
  }
}

export async function gracefulClose(app: ElectronApplication): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    await Promise.race([app.close(), new Promise<never>((_resolve, reject): void => {
      timer = setTimeout((): void => reject(new Error('Desktop did not close gracefully')), 20_000)
    })])
  } finally {
    clearTimeout(timer)
  }
}

function verifyAppImageDesktop(running: RunningDesktop, options: SmokeOptions): void {
  if (!running.appImage || fs.realpathSync(running.appImage) !== fs.realpathSync(options.exe)) {
    throw new Error('Running AppImage differs from --exe')
  }
  if (!running.appDir || !within(running.appDir, running.executable) || !within(running.appDir, running.resources)) {
    throw new Error('Running Electron executable or resources escaped the AppImage mount')
  }
  const mountType = mountTypeFor(fs.realpathSync(running.resources), fs.readFileSync('/proc/self/mountinfo', 'utf8'))
  if (!mountType || !/^fuse(\.|blk$|$)/.test(mountType)) {
    throw new Error(`Expected a FUSE-mounted AppImage, got mount type ${mountType ?? '(none)'}`)
  }
  if (fs.readFileSync(path.join(running.resources, 'install-stamp.json'), 'utf8') !== fs.readFileSync(options.stamp!, 'utf8')) {
    throw new Error('Mounted AppImage install-stamp.json differs from the verified artifact stamp')
  }
  const copyDir = path.dirname(options.root)
  const marker = z.object({ key: z.string() }).parse(JSON.parse(fs.readFileSync(path.join(copyDir, 'complete.json'), 'utf8')))
  if (marker.key !== path.basename(copyDir) || !fs.existsSync(options.root)) {
    throw new Error('Expected a verified stable AppImage payload copy beside complete.json')
  }
}

async function verifyRunningDesktop(app: ElectronApplication, options: SmokeOptions, launch: Launch, predictedHome?: string): Promise<RunningDesktop> {
  const running = await app.evaluate(({ app: electronApp }): RunningDesktop => {
    // SAFETY: this callback runs in Electron main, whose process includes resourcesPath.
    const runtime = process as ElectronProcess
    return {
      pid: runtime.pid, executable: runtime.execPath, resources: runtime.resourcesPath,
      userData: electronApp.getPath('userData'), home: electronApp.getPath('home'),
      appImage: runtime.env.APPIMAGE ?? null, appDir: runtime.env.APPDIR ?? null,
    }
  })
  // Chromium resolves DIR_HOME from the HOME env only on Linux; macOS
  // (NSHomeDirectory) and Windows (CSIDL_PROFILE) ignore it, so the home
  // equality is a contract only there. On those platforms the isolation proof
  // is the userData pin plus the seeded Hermes home the backend booted from.
  // When the artifact bakes its own env (bundleEnv known from the stamp), the
  // driver's --user-data pin is not authoritative: the app may legitimately
  // resolve a different userData, and the home the driver predicted and seeded
  // is verified against the app's own report below instead.
  if (!predictedHome) {
    const homeHonored = process.platform === 'linux'
      ? fs.realpathSync(running.home) === fs.realpathSync(launch.env.HOME!)
      : true
    if (fs.realpathSync(running.userData) !== fs.realpathSync(options['user-data']) || !homeHonored) {
      throw new Error('Desktop did not honor the isolated home and userData directories')
    }
  }
  if (options.appimage) {
    verifyAppImageDesktop(running, options)
    return running
  }
  if (fs.realpathSync(running.executable) !== fs.realpathSync(options.exe)) {
    throw new Error('Running Electron executable differs from --exe')
  }
  if (options.origin === 'bundled' && fs.realpathSync(path.join(running.resources, 'agent-payload')) !== fs.realpathSync(options.root)) {
    throw new Error('Running Electron resources differ from the expected payload root')
  }
  return running
}

function assertResolvedIdentity(identity: ChatIdentity, options: SmokeOptions, predictedHome: string | undefined): void {
  if (options.origin === 'source' && fs.realpathSync(identity.hermesRoot) !== fs.realpathSync(options.root)) {
    throw new Error('Desktop resolved a different source installation')
  }
  // A bundled artifact that bakes its own env resolves its home itself; the
  // app must report the home the driver predicted and seeded, not some other
  // (possibly real, pre-existing) profile.
  if (predictedHome) {
    if (!identity.hermesHome || fs.realpathSync(identity.hermesHome) !== fs.realpathSync(predictedHome)) {
      throw new Error(`Desktop resolved Hermes home ${identity.hermesHome ?? '(unreported)'} instead of the predicted ${predictedHome}`)
    }
  }
}

export type LaunchElectron = (launch: Parameters<typeof _electron.launch>[0]) => Promise<ElectronApplication>

const LAUNCH_KIND: Record<SmokeOptions['phase'], string> = {
  old: 'installed-launch',
  installed: 'installed-launch',
  new: 'post-update-launch',
  relaunch: 'relaunch',
}

function readSmokeBundleEnv(options: SmokeOptions): Record<string, string | null> | undefined {
  fs.accessSync(options.exe, fs.constants.X_OK)
  if (options.appimage) {
    if (process.platform !== 'linux' || options.origin !== 'bundled' || !options.stamp) {
      throw new Error('--appimage requires Linux bundled mode and --stamp')
    }
    fs.accessSync(options.stamp)
    if (options.phase !== 'installed') { fs.accessSync(options.root) }
    return readBundledBundleEnvFromStamp(options.stamp)
  }
  fs.accessSync(options.root)
  return options.origin === 'bundled' ? readBundledBundleEnv(options.root) : undefined
}

function readyTimeoutMs(options: SmokeOptions): number {
  return options.appimage && options.phase === 'installed' ? 240_000 : 120_000
}

/** The most a launch may take while its boot progress keeps rising; one that stops gets readyTimeoutMs from there. */
const ADVANCING_BOOT_MAX_MS = 300_000

/** The whole launch-to-ready budget: the longest chat-ready wait plus a minute for window pick and identity reads. */
export function launchToReadyMs(): number {
  return ADVANCING_BOOT_MAX_MS + 60_000
}

/**
 * Playwright's evaluate/browserWindow calls have no timeout of their own. A
 * native modal on Electron's main thread (macOS "Keychain Not Found") leaves
 * them pending forever, so the leg would sit until the job cap. Race the
 * launch-to-ready phase against one deadline that names where it stuck.
 */
export async function withinDeadline<T>(work: Promise<T>, ms: number, stage: () => string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    return await Promise.race([work, new Promise<never>((_resolve, reject): void => {
      timer = setTimeout((): void => reject(new Error(`Desktop did not reach a ready chat within ${Math.round(ms / 1000)}s of launch `
        + `(stuck at: ${stage()}). A native dialog may be blocking Electron's main process; see the failure screenshots.`)), ms)
    })])
  } finally {
    clearTimeout(timer)
  }
}

/** Failure evidence that cannot hang: the renderer shot is bounded and macOS also captures the native screen, where modals live. */
export async function captureFailureScreens(page: Page | undefined, out: string, phase: string): Promise<void> {
  if (page) { await page.screenshot({ path: path.join(out, `desktop-chat-${phase}-failed.png`), timeout: 10_000 }).catch((): void => {}) }
  if (process.platform === 'darwin') {
    spawnSync('/usr/sbin/screencapture', ['-x', path.join(out, `desktop-screen-${phase}-failed.png`)], { timeout: 15_000 })
  }
}

async function bounded(work: Promise<unknown>, ms: number): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined
  await Promise.race([work, new Promise<void>((resolve): void => { timer = setTimeout(resolve, ms) })]).catch((): void => {})
  clearTimeout(timer)
}

// `launchApp` is a parameter so a test can substitute a failing launcher and
// exercise the seeding that happens before the launch without touching Playwright.
export async function runInstalledDesktopSmoke(
  options: SmokeOptions,
  launchApp: LaunchElectron = (launch) => _electron.launch(launch),
  readyDeadlineMs: number = launchToReadyMs(),
): Promise<void> {
  const out = options.out
  fs.mkdirSync(out, { recursive: true })
  const receiptPath = path.join(out, `desktop-chat-${options.phase}.json`)
  let mock: MockServer | undefined
  let app: ElectronApplication | undefined
  let page: Page | undefined
  let predictedHome: string | undefined
  const consoleLines: string[] = []
  try {
    const bundleEnv = readSmokeBundleEnv(options)
    const launch: Launch = resolveSmokeLaunch(options)
    predictedHome = bundleEnv ? predictSmokeHermesHome(launch.env, bundleEnv) : undefined

    // Check before the driver creates its sandbox folders inside this home.
    if (predictedHome) { admitPredictedHermesHome(predictedHome, options.phase, candidateSmokeHermesHomes(options.home, options['user-data'])) }

    fs.mkdirSync(options.home, { recursive: true })
    fs.mkdirSync(options['user-data'], { recursive: true })
    fs.mkdirSync(launch.env.HOME!, { recursive: true })
    // Electron resolves shell folders before app 'ready': Windows SHGetFolderPath
    // fails (and applyDesktopIdentity crashes the process) when the roaming/local
    // AppData dirs named by the sandboxed USERPROFILE/APPDATA do not exist. The
    // XDG dirs serve the same role for Linux/Chromium.
    for (const dir of [launch.env.APPDATA, launch.env.LOCALAPPDATA, launch.env.XDG_CONFIG_HOME,
      launch.env.XDG_DATA_HOME, launch.env.XDG_CACHE_HOME]) {
      fs.mkdirSync(dir, { recursive: true })
    }
    settleSourceDesktopRuntime(options, launch)
    selectLocal(options['user-data'])
    if (!options['mock-url']) { mock = await startMockServer() }
    const mockUrl = validateMockUrl(options['mock-url'] ?? mock!.url)
    // A bundle-env HERMES_HOME clear (see candidateSmokeHermesHomes) can make the
    // app resolve a different home than --home, so every candidate gets the mock
    // provider config and .env. When the artifact's stamp carries its baked
    // bundle env, predict the home the app will actually resolve and seed that
    // too, refusing to seed a non-empty one.
    for (const home of new Set([...candidateSmokeHermesHomes(options.home, options['user-data']), ...(predictedHome ? [predictedHome] : [])])) {
      writeMockProviderConfig(home, mockUrl)
      writeEnvFile(home, 'e2e-mock-key', mockUrl)
    }
    app = await launchApp({ ...launch, timeout: 120_000 })
    app.process().stdout?.on('data', (chunk: Buffer): void => { consoleLines.push(redact(chunk.toString())) })
    app.process().stderr?.on('data', (chunk: Buffer): void => { consoleLines.push(redact(chunk.toString())) })

    const launched = app
    let stage = 'picking the app window'
    let discoverySplashDismissed: 'first-time' | 'rename' | null = null
    const { picked, running, connection, base, identity } = await withinDeadline((async () => {
      const picked = await pickAppWindow(launched, (message: string): void => { consoleLines.push(redact(message)) })
      page = picked
      picked.on('pageerror', (error: Error): void => { consoleLines.push(redact(error.message)) })
      stage = 'preparing the window for input'
      await prepareWindowForInput(launched, picked)
      stage = 'waiting for the chat to become ready'
      await waitForLaunchedChat(picked, { stallMs: readyTimeoutMs(options), maxMs: ADVANCING_BOOT_MAX_MS }, {
        discoverySplash: options.phase === 'relaunch' ? 'forbid' : 'dismiss',
        onDiscoverySplashDismissed: (kind): void => { discoverySplashDismissed = kind },
      })
      stage = 'reading the running app and its backend connection'
      const running = await verifyRunningDesktop(launched, options, launch, predictedHome)
      const connection = await backendConnection(picked)
      const base = new URL(connection.baseUrl)
      if (connection.mode !== 'local' || !['127.0.0.1', 'localhost', '[::1]'].includes(base.hostname)) {
        throw new Error('Required local backend was replaced by a remote connection')
      }
      stage = 'reading the chat identity'
      return { picked, running, connection, base, identity: await readChatIdentity(picked) }
    })(), readyDeadlineMs, (): string => stage)
    assertResolvedIdentity(identity, options, predictedHome)
    // The ordinary host-attach path may reuse the updater's relaunched app's
    // backend, and `hermes gateway ensure` attaches to (or starts, detached) the
    // canonical gateway. Observe the ledger and gateway_state.json the app's home
    // resolves to (its machine root), not an arbitrary listener, and retain the
    // OS listener + installed-tree proof below.
    fs.writeFileSync(path.join(out, `desktop-backend-${options.phase}.log`), connection.logs.map(redact).join('\n'))
    const backend = localBackendProcess(Number(base.port), running.pid, predictedHome ?? options.home)
    // `identity.hermesRoot` was asserted against options.root above. For a listener that
    // descends from this app process, on a platform that cannot read the backend's own
    // environment, those two facts are the available evidence; a ledger-attached host
    // backend is not tied to the app by ancestry and must prove its tree itself; a canonical
    // gateway whose cwd is unreadable must report the installed commit.
    const provenanceRoot = options.appimage ? path.join(running.resources, 'agent-payload') : options.root
    const provenanceCommit = readInstallationCommit(provenanceRoot, options.origin)
    assertBackendOrigin(backend, options.root, options.origin, { appReportedRoot: identity.hermesRoot, installedCommit: provenanceCommit })
    if (provenanceCommit !== options['expect-commit']) { throw new Error('Installed commit differs from --expect-commit') }
    // Trace only chat actions. Connection probes can return credential-bearing logs.
    await app.context().tracing.start({ screenshots: true, snapshots: false, sources: false })
    const reusedBuildCommit = reusedDesktopBuildCommit(options.root, options.origin, provenanceCommit)
    const chat = await runDesktopChatSmoke(picked, {
      mockUrl, phase: options.phase, outDir: out, expectCommit: options['expect-commit'],
      provenanceCommit, reusedBuildCommit, discoverySplash: 'forbid', discoverySplashDismissed,
    })
    fs.writeFileSync(receiptPath, `${JSON.stringify({ ...chat, status: 'closing' }, null, 2)}\n`)
    const result = { ...chat, origin: options.origin, root: options.root, executable: options.exe, running, predictedHome,
      localModeConfigured: true, backend: { ...backend, command: redact(backend.command) }, launchKind: LAUNCH_KIND[options.phase] }
    await app.context().tracing.stop({ path: path.join(out, `desktop-chat-${options.phase}.zip`) })
    await gracefulClose(app)
    app = undefined
    fs.writeFileSync(receiptPath, `${JSON.stringify(result, null, 2)}\n`)
  } catch (error) {
    await captureFailureScreens(page, out, options.phase)
    if (app) { await bounded(app.context().tracing.stop({ path: path.join(out, `desktop-chat-${options.phase}-failed.zip`) }), 15_000) }
    fs.writeFileSync(receiptPath, `${JSON.stringify({ status: 'failed', phase: options.phase, origin: options.origin, root: options.root,
      executable: options.exe, expectedCommit: options['expect-commit'], error: redact(String(error)) }, null, 2)}\n`)
    throw error
  } finally {
    fs.writeFileSync(path.join(out, `desktop-app-${options.phase}.log`), consoleLines.join('\n'))
    try {
      captureBackendLogs([...new Set([...candidateSmokeHermesHomes(options.home, options['user-data']), ...(predictedHome ? [predictedHome] : [])])], out, options.phase)
    } finally {
      if (app) {
        const stuck = app
        // A main thread blocked by a native modal never answers close; kill it so the driver can exit.
        await gracefulClose(stuck).catch((error: Error): void => { console.error(redact(error.message)); stuck.process().kill('SIGKILL') })
      }
      if (mock) { await mock.close() }
    }
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { values } = parseArgs({ options: {
    exe: { type: 'string' }, root: { type: 'string' }, origin: { type: 'string' }, home: { type: 'string' },
    'user-data': { type: 'string' }, out: { type: 'string' }, phase: { type: 'string' },
    'expect-commit': { type: 'string' }, 'launch-spec': { type: 'string' }, 'mock-url': { type: 'string' },
    appimage: { type: 'boolean', default: false }, stamp: { type: 'string' },
  } })

  // When the app exits before printing its debugger line, Playwright's Electron.launch rejects
  // the awaited watcher and leaves its sibling stderr watchers' rejections unhandled. Without a
  // listener Node dies on those first, so the catch below never writes the failed receipt or the
  // launch call log (the app's exit code and stderr). Still fail the run.
  process.on('unhandledRejection', (reason: unknown): void => {
    console.error(`unhandled rejection: ${redact(String(reason))}`)
    process.exitCode = 1
  })

  try {
    await runInstalledDesktopSmoke(optionsSchema.parse(values))
  } catch (error) {
    console.error(redact(String(error)))
    process.exitCode = 1
  }
}