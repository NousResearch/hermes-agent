/**
 * Probe and install desktop runtime plugins from Git repositories.
 * Pure helpers are exported for unit tests; IPC handlers in main.ts call the
 * async entry points with a resolved git binary.
 */

import { spawn } from 'node:child_process'
import fs from 'node:fs'
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { load as parseYaml } from 'js-yaml'

import {
  COMMIT_SHA,
  downloadArchiveToTemp,
  PluginArchiveError,
  resolvePluginArchiveUrl
} from './desktop-plugin-archive'
import {
  type DesktopHalfMarker,
  desktopHalfSource,
  type InstallOrigin,
  isAdoptableStandalone,
  isLink,
  PACKAGE_MARKER,
  packageVersion,
  publishDesktopTree,
  readMarker,
  rootLayoutFilter,
  withDesktopPluginsRoot,
  writeDesktopHalfMarker,
  writeInstallOrigin
} from './desktop-plugins-root'
import { execGit, hiddenGitSpawnSpec } from './no-console-git'
import { stripLikePython, WIN_RESERVED_RE } from './plugin-files-guards'

const GITHUB_BROWSER_SEGMENTS = new Set(['tree', 'blob', 'commit'])

export interface ResolvedGitUrl {
  gitUrl: string
  subdir: string | null
}

export interface PluginComponentDetection {
  agent: boolean
  desktop: boolean
  agentName: string | null
  desktopName: string | null
  desktopSourceSubdir: string | null
}

export interface PluginProbeResult {
  ok: boolean
  agent: boolean
  desktop: boolean
  agentName?: string | null
  desktopName?: string | null
  warnings: string[]
  insecure: boolean
  /** The commit that was read; an install of this source is held to it. */
  sha?: string
  /** The agent manifest's `capabilities:` ids as written (trimmed, deduplicated, sorted); `[]` when it declares
   *  none. Which of them this host supports is the host's call, not the client's. Absent when no manifest could
   *  be read. */
  declaredCapabilities?: string[]
  /** Local inspection cannot run for this request (for example git is missing); the renderer may ask the gateway. */
  unavailable?: boolean
  error?: string
}

export interface DesktopPluginInstallResult {
  ok: boolean
  pluginName?: string
  path?: string
  error?: string
  /** Refused: the reviewed commit is no longer in the source. The dialog reads the source again. */
  sourceMoved?: boolean
  /** Refused: a plugin of that name is installed. Force replaces it. */
  exists?: boolean
}

/** `checkoutReviewedCommit`'s refusal, told apart by class rather than by its message. */
class ReviewedCommitUnavailable extends Error {}

export function resolvePluginGitUrl(identifier: string): ResolvedGitUrl {
  const trimmed = identifier.trim()

  if (!trimmed) {
    throw new Error('Plugin identifier is required.')
  }

  if (/^(https?:\/\/|git@|ssh:\/\/|file:\/\/)/.test(trimmed)) {
    if (trimmed.startsWith('https://github.com/')) {
      const rest = trimmed.slice('https://github.com/'.length).split(/[?#]/)[0].replace(/\/+$/, '')
      const parts = rest.split('/').filter(Boolean)

      if (parts.length >= 3 && parts[2] && GITHUB_BROWSER_SEGMENTS.has(parts[2])) {
        const repo = parts[1].replace(/\.git$/, '')
        let subdir: string | null = null

        if (parts[2] === 'tree' && parts.length >= 5) {
          subdir = parts.slice(4).join('/').replace(/\/+$/, '') || null
        }

        return { gitUrl: `https://github.com/${parts[0]}/${repo}.git`, subdir }
      }
    }

    if (trimmed.includes('#')) {
      const hashIdx = trimmed.indexOf('#')
      const gitUrl = trimmed.slice(0, hashIdx)
      const subdir = trimmed.slice(hashIdx + 1).replace(/^\/+|\/+$/g, '') || null

      return { gitUrl, subdir }
    }

    const marker = '.git/'

    if (trimmed.includes(marker)) {
      const idx = trimmed.indexOf(marker)
      const gitUrl = trimmed.slice(0, idx + marker.length - 1)
      const subdir = trimmed.slice(idx + marker.length).replace(/^\/+|\/+$/g, '') || null

      return { gitUrl, subdir }
    }

    return { gitUrl: trimmed, subdir: null }
  }

  const parts = trimmed.split('/').filter(Boolean)

  if (parts.length >= 2) {
    const [owner, repo, ...rest] = parts
    const gitUrl = `https://github.com/${owner}/${repo}.git`
    const subdir = rest.join('/').replace(/\/+$/, '') || null

    return { gitUrl, subdir }
  }

  throw new Error("Invalid plugin identifier. Use a Git URL or 'owner/repo' (optionally with a subdirectory).")
}

export function repoNameFromUrl(url: string): string {
  let name = url.replace(/\/+$/, '')

  if (name.endsWith('.git')) {
    name = name.slice(0, -4)
  }

  name = name.split('/').pop() || name

  if (name.includes(':')) {
    name = name.split(':').pop() || name
    name = name.split('/').pop() || name
  }

  return name
}

/** *name* when it can be one folder directly under the desktop-plugins root, else throw. It comes from
 *  the repository (a manifest's `name`, a subdirectory's last segment), so it must never reach a path
 *  unchecked: `..` would make a forced install replace the Hermes home. No separators, no leading dot
 *  (the root's staging folders use it), and none of the names Windows reads as something else (a colon
 *  makes `C:..` drive-relative, a device name opens the device, a trailing dot is dropped). The agent
 *  side's `_checked_name` refuses the same names (#146394). */
export function checkedDesktopFolderName(name: string): string {
  const candidate = stripLikePython(name)

  if (
    !candidate ||
    candidate.startsWith('.') ||
    candidate.endsWith('.') ||
    /[/\\:]/.test(candidate) ||
    [...candidate].some(char => char.charCodeAt(0) < 32) ||
    [...candidate].length > 128 ||
    WIN_RESERVED_RE.test(candidate.split('.', 1)[0].replace(/ +$/, ''))
  ) {
    throw new Error(`'${name}' is not a desktop plugin folder name: it must be a plain folder name, not a path.`)
  }

  return candidate
}

/** Stable on-disk folder for a desktop plugin. Never the clone temp dir or a generic `desktop/` folder. */
export function desktopPluginFolderName(gitUrl: string, subdir: string | null): string {
  if (subdir) {
    const last = subdir
      .split(/[/\\]/)
      .filter(part => part && part !== '.' && part !== 'desktop')
      .pop()

    if (last) {
      return last
    }
  }

  return repoNameFromUrl(gitUrl)
}

export function resolveSubdirWithin(cloneRoot: string, subdir: string): string {
  const root = path.resolve(cloneRoot)
  const candidate = path.resolve(root, subdir)

  if (candidate !== root && !candidate.startsWith(root + path.sep)) {
    throw new Error(`Plugin subdirectory '${subdir}' escapes the repository.`)
  }

  return candidate
}

function pathExistsSync(filePath: string): boolean {
  try {
    fs.accessSync(filePath)

    return true
  } catch {
    return false
  }
}

async function pathIsDirectory(filePath: string): Promise<boolean> {
  try {
    const stat = await fsp.stat(filePath)

    return stat.isDirectory()
  } catch {
    return false
  }
}

async function pathIsFile(filePath: string): Promise<boolean> {
  try {
    const stat = await fsp.stat(filePath)

    return stat.isFile()
  } catch {
    return false
  }
}

/** The desktop entry by the one rule the reconcile applies to an installed package too
 *  (`desktopHalfSource`): a root `plugin.js` wins over `desktop/plugin.js`. */
export function findDesktopEntry(pluginRoot: string): { entryFile: string; sourceSubdir: string } | null {
  const sourceDir = desktopHalfSource(pluginRoot)

  if (!sourceDir) {
    return null
  }

  return { entryFile: path.join(sourceDir, 'plugin.js'), sourceSubdir: path.relative(pluginRoot, sourceDir) || '.' }
}

/** Files beside a `plugin.yaml` that the agent side loads: a `register(ctx)` package, or a dashboard
 *  tab/backend (`dashboard/manifest.json`, often with a `plugin_api.py`) the gateway mounts. */
const AGENT_PAYLOAD_FILES = ['__init__.py', path.join('dashboard', 'manifest.json')]

/** Whether a `plugin.yaml` folder has something for the agent side to load. A manifest alone is not
 *  enough: desktop-only plugins ship one beside `desktop/plugin.js` for metadata. Same rule as the
 *  gateway's `_yaml_ships_agent_payload` (hermes_cli/plugins_cmd_inspect.py); the shared cases live in
 *  tests/fixtures/plugin_component_detection.json. */
async function yamlShipsAgentPayload(pluginRoot: string, yamlPath: string): Promise<boolean> {
  if (AGENT_PAYLOAD_FILES.some(rel => pathExistsSync(path.join(pluginRoot, rel)))) {
    return true
  }

  // The loader's manifest-only language pack: declared locales plus the folder that holds them.
  if (!(await pathIsDirectory(path.join(pluginRoot, 'locales')))) {
    return false
  }

  try {
    const manifest: unknown = parseYaml(await fsp.readFile(yamlPath, 'utf8'))
    const locales = (manifest as { provides_locales?: unknown } | null)?.provides_locales

    // Python truthiness, as the gateway judges it: an empty list or mapping declares nothing.
    return locales !== null && typeof locales === 'object' ? Object.keys(locales).length > 0 : Boolean(locales)
  } catch {
    return false
  }
}

export async function detectPluginComponents(pluginRoot: string): Promise<PluginComponentDetection> {
  const yamlPath = ['plugin.yaml', 'plugin.yml']
    .map(name => path.join(pluginRoot, name))
    .find(candidate => pathExistsSync(candidate))

  const hasYaml = yamlPath !== undefined
  const hasPortable = pathExistsSync(path.join(pluginRoot, 'plugin.json'))
  // `__init__.py` is one agent payload, not a requirement: a manifest-only package with a
  // `dashboard/plugin_api.py` backend must install its agent half, or its desktop half lands alone and
  // every `ctx.rest` call 404s.
  const agent = (hasYaml && (await yamlShipsAgentPayload(pluginRoot, yamlPath))) || hasPortable

  const desktopEntry = findDesktopEntry(pluginRoot)
  const desktop = desktopEntry !== null

  let agentName: string | null = null

  if (agent) {
    agentName = path.basename(pluginRoot)

    if (hasYaml) {
      try {
        const text = await fsp.readFile(yamlPath, 'utf8')
        const match = text.match(/^name:\s*['"]?([^'"\n]+)['"]?\s*$/m)

        if (match?.[1]) {
          agentName = match[1].trim()
        }
      } catch {
        // Fall back to directory name.
      }
    } else if (hasPortable) {
      try {
        const raw = await fsp.readFile(path.join(pluginRoot, 'plugin.json'), 'utf8')
        const parsed = JSON.parse(raw) as { name?: string }

        if (parsed.name) {
          agentName = parsed.name
        }
      } catch {
        // Fall back to directory name.
      }
    }
  }

  const desktopName = desktop
    ? desktopEntry!.sourceSubdir === '.'
      ? path.basename(pluginRoot)
      : path.basename(path.dirname(desktopEntry!.entryFile))
    : null

  return {
    agent,
    desktop,
    agentName,
    desktopName,
    desktopSourceSubdir: desktopEntry?.sourceSubdir ?? null
  }
}

/** The agent manifest's `capabilities:` ids, read the way the gateway's `capability_disclosure` reads them:
 *  from native YAML only (a non-list declares nothing). A portable `plugin.json` declares none, since Agent
 *  Plugins v1 drops unknown top-level fields before the installer, its consent or the runtime sees them.
 *  Undefined when no manifest can be read, which the install dialog treats as "unknown, ask the host". */
export async function declaredManifestCapabilities(pluginRoot: string): Promise<string[] | undefined> {
  const yamlPath = ['plugin.yaml', 'plugin.yml']
    .map(name => path.join(pluginRoot, name))
    .find(candidate => pathExistsSync(candidate))

  if (!yamlPath) {
    return pathExistsSync(path.join(pluginRoot, 'plugin.json')) ? [] : undefined
  }

  try {
    const manifest: unknown = parseYaml(await fsp.readFile(yamlPath, 'utf8'))
    const raw = (manifest as { capabilities?: unknown } | null)?.capabilities

    const ids = Array.isArray(raw)
      ? raw
          .filter((id): id is string => typeof id === 'string')
          .map(id => id.trim())
          .filter(Boolean)
      : []

    return [...new Set(ids)].sort()
  } catch {
    return undefined
  }
}

export function noninteractiveGitEnv(): NodeJS.ProcessEnv {
  return {
    ...process.env,
    GIT_TERMINAL_PROMPT: '0',
    GIT_ASKPASS: 'echo',
    SSH_ASKPASS: 'echo'
  }
}

// Matches the backend's default `plugins.clone_timeout_seconds`.
export const GIT_TIMEOUT_MS = 300_000

function runGit(
  gitBin: string,
  args: string[],
  cwd?: string,
  env: NodeJS.ProcessEnv = noninteractiveGitEnv()
): Promise<{ code: number; stderr: string }> {
  return new Promise((resolve, reject) => {
    const spec = hiddenGitSpawnSpec(gitBin, args, {
      cwd,
      env,
      stdio: ['ignore', 'ignore', 'pipe']
    })

    const child = spawn(spec.command, spec.args, spec.options)

    let stderr = ''

    const timer = setTimeout(() => {
      child.kill('SIGKILL')
      reject(new Error(`Git ${args[0]} timed out after ${GIT_TIMEOUT_MS / 1000} seconds.`))
    }, GIT_TIMEOUT_MS)

    child.stderr?.setEncoding('utf8') // localized git messages are multi-byte; decode across chunks
    child.stderr?.on('data', (chunk: string) => {
      stderr += chunk
    })

    child.on('error', err => {
      clearTimeout(timer)
      reject(err)
    })

    child.on('close', code => {
      clearTimeout(timer)
      resolve({ code: code ?? 1, stderr })
    })
  })
}

export async function runGitOrThrow(
  gitBin: string,
  args: string[],
  cwd?: string,
  env?: NodeJS.ProcessEnv
): Promise<void> {
  const { code, stderr } = await runGit(gitBin, args, cwd, env)

  if (code !== 0) {
    throw new Error(`Git ${args[0]} failed:\n${stderr.trim()}`)
  }
}

/** Sparse-check-out only `subdir` via the classic pattern file, which older Git clients understand. */
export function sparseCheckoutPattern(subdir: string): string {
  return `/${subdir.replace(/^\/+|\/+$/g, '').replace(/([\\*?[])/g, '\\$1')}/\n`
}

// A subdirectory install is a blobless clone with a sparse checkout of that folder: a plugin inside
// a monorepo (Hindsight: 170 MB at depth 1, 2 MB for its plugin folder) otherwise downloads every
// file in the repository and times out on slow connections.
async function cloneToTemp(gitBin: string, gitUrl: string, subdir: string | null): Promise<string> {
  const tmpRoot = await fsp.mkdtemp(path.join(os.tmpdir(), 'hermes-plugin-'))

  try {
    if (!subdir) {
      await runGitOrThrow(gitBin, ['clone', '--depth', '1', gitUrl, tmpRoot])

      return tmpRoot
    }

    await runGitOrThrow(gitBin, ['clone', '--depth', '1', '--filter=blob:none', '--no-checkout', gitUrl, tmpRoot])
    await runGitOrThrow(gitBin, ['config', 'core.sparseCheckout', 'true'], tmpRoot)
    await fsp.mkdir(path.join(tmpRoot, '.git', 'info'), { recursive: true })
    await fsp.writeFile(path.join(tmpRoot, '.git', 'info', 'sparse-checkout'), sparseCheckoutPattern(subdir), 'utf8')
    await runGitOrThrow(gitBin, ['checkout', 'HEAD'], tmpRoot)

    return tmpRoot
  } catch (err) {
    await fsp.rm(tmpRoot, { recursive: true, force: true }).catch(() => undefined)
    throw err
  }
}

async function headSha(gitBin: string, cloneRoot: string, revision = 'HEAD'): Promise<string> {
  const { code, stdout, stderr } = await execGit(gitBin, ['rev-parse', revision], {
    cwd: cloneRoot,
    env: noninteractiveGitEnv(),
    timeoutMs: GIT_TIMEOUT_MS
  })

  if (code !== 0) {
    throw new Error(`Git rev-parse failed:\n${stderr.trim()}`)
  }

  return stdout.trim().toLowerCase()
}

/** Detach the clone at `sha` (a full commit or tag-object SHA) and return the commit checked out (a tag
 *  pin's peeled commit). A shallow default-branch clone lacks it when the pin sits on another branch. */
async function checkoutCommit(gitBin: string, cloneRoot: string, sha: string): Promise<string> {
  if ((await headSha(gitBin, cloneRoot)) !== sha) {
    await runGitOrThrow(gitBin, ['fetch', '--depth', '1', 'origin', sha], cloneRoot)
    await runGitOrThrow(gitBin, ['checkout', '--detach', sha], cloneRoot)
  }

  const head = await headSha(gitBin, cloneRoot)

  if (head !== (await headSha(gitBin, cloneRoot, `${sha}^{commit}`))) {
    throw new Error(`HEAD is not ${sha}.`)
  }

  return head
}

/** Detach the clone at `sha`, the commit the install dialog showed: a branch that moved after review must
 *  not put down a tree nobody inspected. A source that no longer has it is refused. */
/** Returns the commit checked out (a tag pin's peeled commit). */
async function checkoutReviewedCommit(gitBin: string, cloneRoot: string, sha: string): Promise<string> {
  const reviewed = sha.trim().toLowerCase()

  if (!COMMIT_SHA.test(reviewed)) {
    throw new Error('Installing a desktop plugin needs the full commit the install dialog reviewed.')
  }

  try {
    return await checkoutCommit(gitBin, cloneRoot, reviewed)
  } catch (err) {
    throw new ReviewedCommitUnavailable(
      `The commit you reviewed (${reviewed.slice(0, 12)}) could not be checked out; the source may have changed ` +
        `since you reviewed it. Re-open the install dialog to review it again. ${err instanceof Error ? err.message : String(err)}`
    )
  }
}

export async function resolvePluginRoot(cloneRoot: string, subdir: string | null): Promise<string> {
  if (!subdir) {
    return cloneRoot
  }

  const resolved = resolveSubdirWithin(cloneRoot, subdir)

  if (!(await pathIsDirectory(resolved))) {
    throw new Error(`Plugin subdirectory '${subdir}' does not exist in the repository.`)
  }

  return resolved
}

function insecureSchemeWarnings(gitUrl: string): { warnings: string[]; insecure: boolean } {
  if (gitUrl.startsWith('http://') || gitUrl.startsWith('file://')) {
    return {
      warnings: ['This URL uses an insecure or local scheme. Prefer https:// or git@ for production installs.'],
      insecure: true
    }
  }

  return { warnings: [], insecure: false }
}

export interface PluginProbeOptions {
  /** A catalog or user-supplied pin: read the repository there, as the install will check it out. The
   *  default branch may have moved, dropped the plugin folder, or never held the pin at all. */
  ref?: string
}

async function acquireProbeTree(
  gitBin: string | null,
  gitUrl: string,
  subdir: string | null,
  pin: string | undefined
): Promise<{ cloneRoot: string; sha: string }> {
  if (!gitBin) {
    const archiveUrl = pin ? resolvePluginArchiveUrl(gitUrl, pin) : null

    if (!archiveUrl || !pin) {
      throw new PluginArchiveError('unavailable', 'git is not available')
    }

    return { cloneRoot: await downloadArchiveToTemp(archiveUrl, pin, subdir), sha: pin }
  }

  const cloneRoot = await cloneToTemp(gitBin, gitUrl, subdir)

  try {
    if (pin) {
      await checkoutCommit(gitBin, cloneRoot, pin).catch(err => {
        throw new Error(
          `The pinned commit (${pin.slice(0, 12)}) could not be checked out. ${err instanceof Error ? err.message : String(err)}`
        )
      })
    }

    return { cloneRoot, sha: await headSha(gitBin, cloneRoot) }
  } catch (err) {
    await fsp.rm(cloneRoot, { recursive: true, force: true }).catch(() => undefined)
    throw err
  }
}

export async function probePluginRepo(
  gitBin: string | null,
  identifier: string,
  { ref }: PluginProbeOptions = {}
): Promise<PluginProbeResult> {
  try {
    const pin = ref?.trim().toLowerCase()

    if (pin !== undefined && !COMMIT_SHA.test(pin)) {
      throw new Error('A pinned revision must be a full 40-character commit SHA.')
    }

    const { gitUrl, subdir } = resolvePluginGitUrl(identifier)
    const { warnings, insecure } = insecureSchemeWarnings(gitUrl)
    const { cloneRoot, sha } = await acquireProbeTree(gitBin, gitUrl, subdir, pin)

    try {
      const pluginRoot = await resolvePluginRoot(cloneRoot, subdir)
      const detected = await detectPluginComponents(pluginRoot)
      const repoFallback = repoNameFromUrl(gitUrl)

      if (!detected.agent && !detected.desktop) {
        return {
          ok: false,
          agent: false,
          desktop: false,
          warnings,
          insecure,
          error: 'No agent or desktop plugin artifacts found in this repository.'
        }
      }

      const declaredCapabilities = detected.agent ? await declaredManifestCapabilities(pluginRoot) : []

      return {
        ok: true,
        agent: detected.agent,
        desktop: detected.desktop,
        agentName: detected.agentName ?? (detected.agent ? repoFallback : null),
        desktopName: detected.desktop ? desktopPluginFolderName(gitUrl, subdir) : null,
        warnings,
        insecure,
        sha,
        ...(declaredCapabilities ? { declaredCapabilities } : {})
      }
    } finally {
      await fsp.rm(cloneRoot, { recursive: true, force: true }).catch(() => undefined)
    }
  } catch (err) {
    const unavailable = err instanceof PluginArchiveError && (err.kind === 'unavailable' || err.kind === 'not-found')

    return {
      ok: false,
      agent: false,
      desktop: false,
      warnings: [],
      insecure: false,
      ...(unavailable ? { unavailable: true } : {}),
      error: err instanceof Error ? err.message : String(err)
    }
  }
}

/** `head` is the commit `checkoutReviewedCommit` checked out (read here when nothing was pinned). */
async function installOrigin(
  gitBin: string | null,
  cloneRoot: string,
  { catalogName, repo, head, pin }: { catalogName: string; head: null | string; pin?: string; repo: string }
): Promise<InstallOrigin> {
  const sha = head ?? (gitBin ? await headSha(gitBin, cloneRoot) : '')

  if (!sha) {
    throw new Error('git is not available')
  }

  const reviewed = pin?.trim().toLowerCase()

  return { catalogName, repo, sha, ...(reviewed && reviewed !== sha ? { pin: reviewed } : {}) }
}

async function acquireInstallTree(
  gitBin: string | null,
  gitUrl: string,
  subdir: string | null,
  sha: string | undefined
): Promise<{ cloneRoot: string; head: string | null }> {
  if (!gitBin) {
    if (sha === undefined) {
      throw new Error('git is not available')
    }

    const reviewed = sha.trim().toLowerCase()

    if (!COMMIT_SHA.test(reviewed)) {
      throw new Error('Installing a desktop plugin needs the full commit the install dialog reviewed.')
    }

    const archiveUrl = resolvePluginArchiveUrl(gitUrl, reviewed)

    if (!archiveUrl) {
      throw new Error('git is not available')
    }

    try {
      return { cloneRoot: await downloadArchiveToTemp(archiveUrl, reviewed, subdir), head: reviewed }
    } catch (err) {
      if (err instanceof PluginArchiveError && err.kind === 'not-found') {
        throw new ReviewedCommitUnavailable(
          `The commit you reviewed (${reviewed.slice(0, 12)}) could not be downloaded without git; the source may ` +
            'have changed since you reviewed it or require Git to access. Re-open the install dialog to review it again.'
        )
      }

      throw err
    }
  }

  const cloneRoot = await cloneToTemp(gitBin, gitUrl, subdir)

  try {
    return { cloneRoot, head: sha === undefined ? null : await checkoutReviewedCommit(gitBin, cloneRoot, sha) }
  } catch (err) {
    await fsp.rm(cloneRoot, { recursive: true, force: true }).catch(() => undefined)
    throw err
  }
}

export interface DesktopPluginInstallOptions {
  force?: boolean
  /** The commit the install dialog reviewed (`probePluginRepo`'s `sha`): the half is installed from
   *  exactly that tree or refused. */
  sha?: string
  /** The catalog entry the dialog installs (its card): a standalone plugin records it so the card
   *  shows it installed. */
  catalogName?: string
  /** A repair of a named unified package; stale copies may only replace the exact observed local commit. */
  repairPackage?: string
  repairPreviousSha?: string
}

export async function installDesktopPluginFromGit(
  gitBin: string | null,
  identifier: string,
  desktopPluginsRoot: string,
  { force = false, sha, catalogName, repairPackage, repairPreviousSha }: DesktopPluginInstallOptions = {}
): Promise<DesktopPluginInstallResult> {
  try {
    const { gitUrl, subdir } = resolvePluginGitUrl(identifier)
    const { cloneRoot, head } = await acquireInstallTree(gitBin, gitUrl, subdir, sha)

    try {
      const pluginRoot = await resolvePluginRoot(cloneRoot, subdir)
      const detected = await detectPluginComponents(pluginRoot)

      if (!detected.desktop || !detected.desktopSourceSubdir) {
        return { ok: false, error: 'No desktop plugin.js found in this repository.' }
      }

      const sourceDir =
        detected.desktopSourceSubdir === '.' ? pluginRoot : path.join(pluginRoot, detected.desktopSourceSubdir)

      // A repo carrying BOTH halves is one package: land its desktop half under
      // the AGENT package name, so the copy this app makes and the one
      // `reconcileUnifiedDesktopHalves` would make are the same folder (#100412)
      // and the Plugins page pairs them into one row. A desktop-only repo keeps
      // the git-derived folder name and stays a standalone plugin.
      const packageName = detected.agent ? (detected.agentName ?? desktopPluginFolderName(gitUrl, subdir)) : null
      const pluginName = checkedDesktopFolderName(packageName ?? desktopPluginFolderName(gitUrl, subdir))

      // A bulk repair names a specific unified package in the consent sheet. Do not let a
      // different manifest name from the recorded source select another app-wide folder.
      if (
        repairPackage !== undefined &&
        (packageName !== repairPackage ||
          !sha ||
          !COMMIT_SHA.test(sha) ||
          force !== Boolean(repairPreviousSha) ||
          (repairPreviousSha !== undefined && !COMMIT_SHA.test(repairPreviousSha)))
      ) {
        return { ok: false, error: 'The recorded source does not match the reviewed Desktop half.' }
      }

      const targetDir = path.join(desktopPluginsRoot, pluginName)
      const targetPlugin = path.join(targetDir, 'plugin.js')

      // A standalone plugin installed from a catalog entry records that entry, so the card shows it installed:
      // `sha` is the commit checked out, `pin` the tag object a tag pin names (the agent's catalog record keeps
      // both), so a check against the catalog's pin sees it as current.
      const origin: InstallOrigin | null =
        catalogName && !packageName
          ? await installOrigin(gitBin, cloneRoot, { catalogName, repo: gitUrl, head, pin: sha })
          : null

      // Under the root's writer lock: the exists check and the publish must not
      // interleave with a reconcile pass copying the same package folder.
      return await withDesktopPluginsRoot<DesktopPluginInstallResult>(desktopPluginsRoot, async () => {
        let previous: DesktopHalfMarker | null = null

        if (repairPackage !== undefined && repairPreviousSha !== undefined) {
          previous = (await isLink(targetDir)) ? null : await readMarker(targetDir)
          // The copy may have been replaced, relinked, switched to another repo, or removed
          // since consent. The usual Force install must not clobber that different copy.
          const repoKey = (url: string) => {
            const bare = url
              .trim()
              .replace(/\/+$/, '')
              .replace(/\.git$/, '')
            return bare.toLowerCase().startsWith('https://github.com/') ? bare.toLowerCase() : bare
          }

          if (
            !previous?.repo ||
            previous.linked ||
            previous.package !== repairPackage ||
            path.resolve(previous.source) !== path.resolve(targetDir) ||
            repoKey(previous.repo) !== repoKey(gitUrl) ||
            previous.sha?.toLowerCase() !== repairPreviousSha.toLowerCase()
          ) {
            return {
              ok: false,
              error: 'The installed Desktop half changed since it was reviewed. Refresh the list before reinstalling.'
            }
          }
        }

        // A standalone plugin already installed from this very tree (a card that never showed it
        // installed sent the user back to Install) is adopted: its origin is recorded and nothing
        // is replaced. Any other folder is the user's, and still needs Force.
        if (origin && !force && (await isAdoptableStandalone(targetDir, sourceDir))) {
          await writeInstallOrigin(targetDir, origin)

          return { ok: true, pluginName, path: targetDir }
        }

        // Force replaces the folder only once the new tree has passed its checks and been staged
        // (publishDesktopTree): a refused reinstall keeps the working copy.
        if (!force && ((await pathIsDirectory(targetDir)) || (await pathIsFile(targetPlugin)))) {
          return {
            ok: false,
            exists: true,
            error: `Desktop plugin '${pluginName}' already exists. Enable force reinstall to replace it.`
          }
        }

        // Staged copy + rename: a failed copy must not leave an empty `targetDir`
        // that turns every retry into "already exists. Enable force reinstall".
        // The half of a unified package is stamped with the package marker as
        // part of that publication — without it the Plugins page cannot tell this
        // copy belongs to the agent row (it sits on "copying…" forever) and the
        // half loads default-enabled instead of opt-in.
        await publishDesktopTree(
          { dir: sourceDir, plainWithin: cloneRoot },
          targetDir,
          async staged => {
            if (!packageName) {
              // A desktop-only repo is a standalone plugin. A package marker it
              // ships would name another package's agent half as its own (pairing
              // it on the Plugins page and letting it render that package's tool
              // media), so only this installer or the reconcile pass writes one.
              // The same goes for its install origin, which this install writes
              // only for the catalog entry the dialog installed.
              await fsp.rm(path.join(staged, PACKAGE_MARKER), { force: true })
              await writeInstallOrigin(staged, origin)

              return
            }

            await writeDesktopHalfMarker(staged, {
              package: pluginName,
              repo: gitUrl,
              sha: head ?? (gitBin ? await headSha(gitBin, cloneRoot) : undefined),
              ...(catalogName || previous?.catalogName ? { catalogName: catalogName || previous?.catalogName } : {}),
              ...(previous?.follows ? { follows: previous.follows } : {}),
              ...(await packageVersion(pluginRoot)),
              // The published folder, not the temp clone. The clone is deleted
              // below; a source that disappears is ghost-pruned on the next
              // reconcile when no local `plugins/<name>/desktop` exists to
              // re-copy from (remote backend, or Desktop UI only). A later pass
              // that does find the agent package still replaces this copy,
              // because this path is not that package's `desktop/` dir.
              source: targetDir,
              sourceMtimeMs: (await fsp.stat(path.join(staged, 'plugin.js'))).mtimeMs
            })
          },
          detected.desktopSourceSubdir === '.' ? rootLayoutFilter : undefined
        )

        if (!(await pathIsFile(targetPlugin))) {
          return { ok: false, error: `Install completed but ${targetPlugin} is missing.` }
        }

        return { ok: true, pluginName, path: targetDir }
      })
    } finally {
      await fsp.rm(cloneRoot, { recursive: true, force: true }).catch(() => undefined)
    }
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? err.message : String(err),
      ...(err instanceof ReviewedCommitUnavailable ? { sourceMoved: true } : {})
    }
  }
}

/** `resolveGitBinary` answers a bare `git` when it found none, which only fails once something runs
 *  it. Null then, so a plugin takes the path that needs no git. */
export async function installedGit(gitBin: string | null): Promise<string | null> {
  return gitBin !== 'git' || (await runGitVersion(gitBin)) ? gitBin : null
}

/** Resolve git binary via execFile which path on unix; caller passes Windows-resolved path. */
export function runGitVersion(gitBin: string): Promise<boolean> {
  return execGit(gitBin, ['--version'], { timeoutMs: 5_000 }).then(
    result => result.code === 0,
    () => false
  )
}
