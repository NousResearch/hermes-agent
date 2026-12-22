// Programs a repository's own config names by a name it picks itself: clean/smudge/process filter
// drivers (selected through .gitattributes) and git 2.54+ configured hooks (`hook.<name>.*`, run
// whatever core.hooksPath says). A fixed `-c` pin cannot reach them, so each automatic read
// discovers the names for its checkout and pins every one off. Port of
// hermes_cli/_subprocess_compat.py::noninteractive_repo_git_env: bounded and fail-closed — null
// means discovery cannot be trusted and the caller skips the read instead of running it half pinned.

import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'

import { execGit } from './no-console-git'

// The rail runs `status`/`diff` on whatever project is open, unprompted: a repo's own config must not
// make that run its fsmonitor, pager or editor. The program pins of
// hermes_cli/_subprocess_compat.py::_GIT_CONFIG_OVERRIDES; its prompt pins (credential.helper,
// core.askPass, core.sshCommand) stay out because a push here authenticates through the user's helper.
// External diff and textconv programs are refused per diff by NO_DRIVER_DIFF_FLAGS, as `harden_git_argv`
// does there (an empty diff.external alone makes every patch diff fail).
export const REPO_PROGRAM_GIT_CONFIG = [
  'core.fsmonitor=false',
  'core.untrackedCache=false',
  'core.pager=cat',
  'core.editor=true',
  'sequence.editor=true',
  'core.alternateRefsCommand=true'
]

export const NO_DRIVER_DIFF_FLAGS = ['--no-ext-diff', '--no-textconv']

// simple-git refuses `-c` on these keys unless the category is enabled; the values are the pins above.
export const REPO_PROGRAM_GIT_CONFIG_UNSAFE = {
  allowUnsafeEditor: true,
  allowUnsafeFsMonitor: true,
  allowUnsafeHooksPath: true,
  allowUnsafePager: true
}

// Hooks are pinned off for the automatic reads only: a commit or push the user clicks keeps running
// the repository's pre-commit/pre-push hooks (linters, Git LFS uploads) as a terminal git would.
// The reads also carry repoProgramEnv's per-repository filter and configured-hook pins. An inline
// submodule diff (diff.submodule=diff) renders through a child `git diff` that gets neither
// --no-ext-diff nor --no-textconv, so the reads keep the one-line form. The read config is these
// pins followed by the rail's shared ones (git-review-ops.ts READ_GIT_CONFIG).
export const READ_ONLY_GIT_CONFIG = [`core.hooksPath=${os.devNull}`, 'diff.submodule=short']

// repoProgramEnv's pins are GIT_CONFIG_* entries naming filter drivers.
export const READ_GIT_UNSAFE = { allowUnsafeConfigEnvCount: true, allowUnsafeFilter: true }

// Subsection names may be empty (`[filter ""]`, `[hook ""]`): git loads and runs those too.
const FILTER_COMMAND_KEY = /^filter\..*\.(?:clean|smudge|process)$/is
// Any repository key of a hook names it: a local `hook.<name>.command` replaces the program of a
// hook whose event the user's global config declares. The event-level `hook.<event>.enabled`
// switch is void once a repository also sets `hook.<event>.command`, so each name is disabled.
const HOOK_KEY = /^hook\.(.*)\.[^.]*$/is
// A partial clone fetches a missing object through the repository's transport unless
// GIT_NO_LAZY_FETCH is honoured. Read from every scope: a global `remote.<name>.promisor` makes a
// repository's own remote a promisor.
const PARTIAL_CLONE_KEY = /^(?:extensions\.partialclone|remote\..*\.(?:promisor|partialclonefilter))$/is
// `includeIf` is evaluated against the CURRENT checkout (`onbranch:`, `gitdir:`), so the read can
// load an include this discovery's `--includes` skipped: every include target is read directly.
const INCLUDE_IF_KEY = /^includeif\..*\.path$/is
// Any include inside an include target: discovery does not walk it twice.
const INCLUDE_KEY = /^include(?:if\..*)?\.path$/is
const DISCOVERY_KEYS_REGEXP = String.raw`^(filter\..*\.(clean|smudge|process)|hook\..*\..*|extensions\.partialclone|remote\..*\.(promisor|partialclonefilter)|include\.path|includeif\..*\.path)$`
// What a clicked write runs besides filters: for repoWritePrograms. `protocol.allow` and `protocol.ext.allow`
// enable `ext::` URLs, whose text is a command. Git LFS starts its own `lfs.*` programs.
const WRITE_PROGRAM_KEYS = String.raw`filter\..*\.(clean|smudge|process)|hook\..*\.(event|command)|gpg\.(.*\.)?program|gpg\.ssh\.defaultkeycommand|gc\.recentobjectshook|lfs\.extension\..*\.(clean|smudge)|lfs\.customtransfer\..*\.path`
const PUSH_PROGRAM_KEYS = String.raw`remote\..*\.(receivepack|vcs)|core\.(gitproxy|sshcommand|askpass)|credential\.(.*\.)?helper|protocol\.(ext\.)?allow`
// A partial clone fetches a missing object over the same transport, plus the remote's upload-pack command.
const PARTIAL_CLONE_KEYS = String.raw`remote\..*\.uploadpack|extensions\.partialclone|remote\..*\.(promisor|partialclonefilter)`
const WRITE_DISCOVERY_REGEXP = String.raw`^(${WRITE_PROGRAM_KEYS}|${PUSH_PROGRAM_KEYS}|${PARTIAL_CLONE_KEYS}|push\.recursesubmodules|submodule\.recurse|include\.path|includeif\..*\.path)$`
// Makes push and checkout start git in nested repositories, whichever config turns it on.
const RECURSE_KEY = /^(?:push\.recursesubmodules|submodule\.recurse)$/
const RECURSE_OFF = /^(?:|no|off|false|0)$/i
// Only the repository's own config is untrusted; the user's global/system config stays theirs.
const REPOSITORY_SCOPES = new Set(['local', 'worktree'])
const MAX_INCLUDE_TARGETS = 16
// Each pinned key costs two env entries; past this many every spawn would fail with E2BIG.
const MAX_PINNED_KEYS = 256
// Repositories (superproject + nested submodules) walked per read, and gitlinks checked for a
// checkout, both counted as they are found.
const MAX_SUBMODULE_REPOS = 64
const MAX_GITLINKS = 4096
// Whole discovery (every probe and filesystem lookup), the config text it may read, and the index
// listing; output is counted in bytes as it arrives and the command killed past its share.
const DISCOVERY_BUDGET_MS = 10_000
const MAX_CONFIG_OUTPUT = 1024 * 1024
const MAX_INDEX_OUTPUT = 64 * 1024 * 1024
// Git's `--get-regexp` is locale-sensitive: under a UTF-8 locale `.` does not match a byte that is
// not valid UTF-8, so such a name would be silently left out. The C locale matches every byte; a
// name that then does not decode round-trip (U+FFFD) refuses the read.
const BYTE_LOCALE = { LANG: 'C', LC_ALL: 'C' }
const LOSSY = '\uFFFD'
// GIT_CONFIG_COUNT (the pins) is read from 2.31; older git ignores it and would run unpinned.
const MIN_GIT: Version = [2, 31, 0, 1]
// GIT_NO_LAZY_FETCH: 2.45.1, backported to these maintenance lines.
const NO_LAZY_FETCH_BACKPORTS: Record<number, number> = { 39: 4, 40: 2, 41: 1, 42: 2, 43: 4, 44: 1 }

// [major, minor, patch, 1 for a release / 0 for a prerelease]: `2.45.1-rc0` sorts below `2.45.1`,
// so a release candidate never passes the floor it precedes.
type Version = [number, number, number, number]
type Probe = (
  args: string[],
  timeoutMs: number,
  maxBytes: number
) => Promise<{ code: number; stdout: string } | null>

interface Scan {
  probe: Probe
  top: string
  keys: string
  // The write stages everything first, which records repositories that are still untracked.
  untracked?: boolean
  deadline: number
  config: { bytes: number }
  repos: number
  gitlinks: number
  // The git honours GIT_NO_LAZY_FETCH; without it a partial clone refuses the read before any
  // discovery command reads its index or objects.
  lazyFetchOff: boolean
  // HOME in the env discovery and the read hand to git: where git expands a `~/` include.
  home: string | undefined
}

const versions = new Map<string, Promise<Version | null>>()

function atLeast(version: Version, floor: Version): boolean {
  for (let i = 0; i < 4; i++) {
    if (version[i] !== floor[i]) {
      return version[i] > floor[i]
    }
  }

  return true
}

function honoursNoLazyFetch(version: Version): boolean {
  const [major, minor] = version
  const backport = NO_LAZY_FETCH_BACKPORTS[minor]

  return atLeast(version, [2, 45, 1, 1]) || (major === 2 && backport !== undefined && atLeast(version, [2, minor, backport, 1]))
}

const lazyFetchProbes = new Map<string, Promise<boolean>>()

// Whether *gitBin* honours GIT_NO_LAZY_FETCH. An upstream release with the fix is trusted by its
// version; any other git is measured once, because distributions backport the fix without changing
// `git --version` (Ubuntu 24.04's 2.43.0 carries it). Port of
// hermes_cli/_subprocess_compat.py::_lazy_fetch_honoured.
function lazyFetchHonoured(gitBin: string, version: Version, env: NodeJS.ProcessEnv): Promise<boolean> {
  if (honoursNoLazyFetch(version)) {
    return Promise.resolve(true)
  }

  const key = `${gitBin}\0${version.join('.')}`
  let pending = lazyFetchProbes.get(key)

  if (!pending) {
    pending = probeNoLazyFetch(gitBin, env).catch(() => false)
    lazyFetchProbes.set(key, pending)
  }

  return pending
}

// Clone a one-file local repository with --filter=blob:none and read the missing blob with
// GIT_NO_LAZY_FETCH set: a git that honours it fails the read and the blob stays missing. Any other
// outcome (a step failing, the blob fetched) reads as not honoured.
async function probeNoLazyFetch(gitBin: string, base: NodeJS.ProcessEnv): Promise<boolean> {
  const env: NodeJS.ProcessEnv = {
    ...base,
    GIT_NO_LAZY_FETCH: '1',
    GIT_CONFIG_GLOBAL: os.devNull,
    GIT_CONFIG_SYSTEM: os.devNull,
    GIT_CONFIG_NOSYSTEM: '1',
    GIT_TERMINAL_PROMPT: '0'
  }

  for (const name of ['GIT_DIR', 'GIT_WORK_TREE', 'GIT_COMMON_DIR', 'GIT_INDEX_FILE', 'GIT_OBJECT_DIRECTORY']) {
    delete env[name]
  }

  const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'hermes-lazy-fetch-'))
  const src = path.join(tmp, 'src')
  const dst = path.join(tmp, 'dst')
  const git = (args: string[]) => execGit(gitBin, args, { env, timeoutMs: 10_000 })
  const ok = async (args: string[]) => (await git(args)).code === 0

  try {
    if (!(await ok(['init', '-q', src]))) {
      return false
    }

    await fs.writeFile(path.join(src, 'f'), 'probe\n')

    const ident = ['-c', 'user.name=hermes', '-c', 'user.email=hermes@localhost', '-c', 'commit.gpgsign=false']

    if (
      !(await ok(['-C', src, 'add', 'f'])) ||
      !(await ok(['-C', src, ...ident, 'commit', '-q', '-m', 'probe'])) ||
      !(await ok(['-C', src, 'config', 'uploadpack.allowFilter', 'true']))
    ) {
      return false
    }

    const blob = await git(['-C', src, 'rev-parse', 'HEAD:f'])
    const sha = blob.stdout.trim()
    const cloneArgs = ['-c', 'protocol.file.allow=always', 'clone', '-q', '--bare', '--filter=blob:none']

    if (blob.code !== 0 || !sha || !(await ok([...cloneArgs, pathToFileURL(src).href, dst]))) {
      return false
    }

    const read = await git(['-C', dst, 'cat-file', '-p', sha])
    const listed = await git(['-C', dst, 'rev-list', '--objects', '--missing=print', '--all'])

    return read.code !== 0 && listed.code === 0 && listed.stdout.split(/\s+/).includes(`?${sha}`)
  } finally {
    await fs.rm(tmp, { recursive: true, force: true }).catch(() => undefined)
  }
}

// `git --version` of *gitBin*, once per binary. Null when it cannot be read.
function gitVersion(gitBin: string, env: NodeJS.ProcessEnv): Promise<Version | null> {
  let pending = versions.get(gitBin)

  if (!pending) {
    pending = execGit(gitBin, ['--version'], { env, timeoutMs: 5000 }).then(
      ({ code, stdout }) => {
        // Upstream tags prereleases `2.45.0.rc1` / `2.45.0-rc1`; distro suffixes (`-1.fc40`) are releases.
        const match = code === 0 ? /^git version (\d+)\.(\d+)(?:\.(\d+))?([.-]rc)?/i.exec(stdout) : null

        if (!match) {
          versions.delete(gitBin)

          return null
        }

        return [Number(match[1]), Number(match[2]), Number(match[3] ?? 0), match[4] ? 0 : 1] as Version
      },
      () => {
        versions.delete(gitBin)

        return null
      }
    )
    versions.set(gitBin, pending)
  }

  return pending
}

function prober(gitBin: string, env: NodeJS.ProcessEnv, config: string[], deadline: number): Probe {
  const pins = config.flatMap(entry => ['-c', entry])

  return async (args, timeoutMs, maxBytes) => {
    const remaining = Math.min(timeoutMs, deadline - performance.now())

    if (remaining <= 0 || maxBytes <= 0) {
      return null
    }

    try {
      const result = await execGit(gitBin, [...pins, ...args], {
        env: { ...env, ...BYTE_LOCALE },
        timeoutMs: remaining,
        maxOutputBytes: maxBytes
      })

      return result.code === null ? null : { code: result.code, stdout: result.stdout }
    } catch {
      return null
    }
  }
}

// *work* (filesystem discovery) settled within the scan's deadline; rejects once it has passed.
// Deadlines are on the monotonic clock: a wall-clock change neither extends nor cuts a scan.
function beforeDeadline<T>(scan: Scan, work: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined

  const expired = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => reject(new Error('discovery deadline')), Math.max(0, scan.deadline - performance.now()))
  })

  return Promise.race([work, expired]).finally(() => clearTimeout(timer))
}

// A `git config --get-regexp` probe within the scan's remaining byte budget; null refuses the read.
// rc 1 is "no such key": a verdict, not a failure. The scan-wide budget debits stdout only: it
// bounds the config text discovery parses and keeps. stderr is diagnostics that is discarded; each
// probe's execGit cap (stdout + stderr, at most the remaining budget) bounds it per process.
async function configOutput(scan: Scan, args: string[]): Promise<string | null> {
  const listed = await scan.probe(args, 2000, MAX_CONFIG_OUTPUT - scan.config.bytes)

  if (!listed || (listed.code !== 0 && listed.code !== 1) || listed.stdout.includes(LOSSY)) {
    return null
  }

  scan.config.bytes += Buffer.byteLength(listed.stdout)

  return scan.config.bytes > MAX_CONFIG_OUTPUT ? null : listed.stdout
}

// `git` resolves `~/` and a path relative to the including file by joining strings, and the kernel
// then walks every component (a symlink before `..` included): no lexical normalisation here, or
// discovery and git would disagree. `~/` expands from the HOME git itself is given (*home*, the
// child env's), not this process's home directory; without an absolute HOME the read is refused
// (Git for Windows derives one from HOMEDRIVE/HOMEPATH/USERPROFILE, which is not modelled here).
// `~user/` and `%(prefix)/` refuse the read.
function includeTarget(configFile: string, value: string, home: string | undefined): string | null {
  if (!value || value.startsWith('%(') || (value.startsWith('~') && !value.startsWith('~/'))) {
    return null
  }

  if (value.startsWith('~/')) {
    return home && path.isAbsolute(home) ? `${home}${value.slice(1)}` : null
  }

  if (path.isAbsolute(value)) {
    return value
  }

  const slash = Math.max(configFile.lastIndexOf('/'), process.platform === 'win32' ? configFile.lastIndexOf('\\') : -1)

  return `${configFile.slice(0, slash + 1)}${value}`
}

const isMissing = (error: unknown) => ['ENOENT', 'ENOTDIR'].includes((error as NodeJS.ErrnoException)?.code ?? '')

// Absolute path of the config file an entry came from. Git prints repo-local origins relative to
// the directory holding `.git` (which differs from `--show-toplevel` when `core.worktree` is set)
// or relative to the git directory itself when run inside it. Null refuses the read.
async function originFile(
  origin: string,
  gitDir: () => Promise<{ dir: string; inside: boolean } | null>
): Promise<string | null> {
  if (!origin.startsWith('file:')) {
    return null
  }

  const file = origin.slice('file:'.length)

  if (path.isAbsolute(file)) {
    return file
  }

  const resolved = await gitDir()

  if (resolved === null) {
    return null
  }

  if (resolved.inside) {
    return `${resolved.dir}${path.sep}${file}`
  }

  if (file.startsWith('.git/') || (process.platform === 'win32' && file.startsWith('.git\\'))) {
    return `${resolved.dir}${file.slice('.git'.length)}`
  }

  return null
}

// Selects *repo* as git itself does: a nested repository is opened by its `.git`. Looked up like the top one,
// a repository owned by another user (a container's root) would read as having no config.
const inRepo = (repo: string, scan: Scan) => ['-C', repo, ...(repo === scan.top ? [] : ['--git-dir=.git'])]

// Keys of one conditional include target, read directly whatever its condition. [] for a missing
// or already-read target (git skips a missing include file); null refuses the read.
async function includeIfNames(target: string, targets: Set<string>, scan: Scan): Promise<string[] | null> {
  let real: string
  let isFile: boolean

  try {
    real = await beforeDeadline(scan, fs.realpath(target))
    isFile = (await beforeDeadline(scan, fs.stat(real))).isFile()
  } catch (error) {
    return isMissing(error) ? [] : null
  }

  if (targets.has(real)) {
    return []
  }

  // A FIFO/device/directory, or too many targets to read on every refresh.
  if (!isFile || targets.size >= MAX_INCLUDE_TARGETS) {
    return null
  }

  targets.add(real)

  const included = await configOutput(scan, ['config', '--file', real, '--name-only', '-z', '--get-regexp', scan.keys])

  if (included === null) {
    return null
  }

  const found = included.split('\0')

  // An include inside an include target would need the same walk again; refuse instead.
  return found.some(name => INCLUDE_KEY.test(name)) ? null : found
}

// Filter-command, hook, partial-clone and include keys git would load from the repository's own
// config at *repo*.
async function repoProgramNames(repo: string, scan: Scan): Promise<string[] | null> {
  const listed = await configOutput(scan, [
    ...inRepo(repo, scan),
    'config',
    '--includes',
    '--show-scope',
    '--show-origin',
    '-z',
    '--get-regexp',
    scan.keys
  ])

  if (listed === null) {
    return null
  }

  let names: string[] = []
  const targets = new Set<string>()
  let dir: Promise<{ dir: string; inside: boolean } | null> | undefined

  const gitDir = () =>
    (dir ??= scan
      .probe([...inRepo(repo, scan), 'rev-parse', '--absolute-git-dir', '--is-inside-git-dir'], 2000, 64 * 1024)
      .then(result => {
        if (!result || result.code !== 0 || result.stdout.includes(LOSSY)) {
          return null
        }

        const lines = result.stdout.replace(/\r?\n$/, '').split(/\r?\n/)

        return lines.length === 2 && lines[0] && (lines[1] === 'true' || lines[1] === 'false')
          ? { dir: lines[0], inside: lines[1] === 'true' }
          : null
      }))

  // -z --show-scope --show-origin: "<scope>\0<origin>\0<key>\n<value>\0" per entry.
  const fields = listed.split('\0')

  for (let i = 0; i + 3 <= fields.length; i += 3) {
    const [scope, origin, entry] = fields.slice(i, i + 3)
    const newline = entry.indexOf('\n')
    const key = newline < 0 ? entry : entry.slice(0, newline)

    if (!scan.lazyFetchOff && PARTIAL_CLONE_KEY.test(key)) {
      return null
    }

    if (RECURSE_KEY.test(key) ? RECURSE_OFF.test(newline < 0 ? 'true' : entry.slice(newline + 1)) : !REPOSITORY_SCOPES.has(scope)) {
      continue
    }

    if (!INCLUDE_IF_KEY.test(key)) {
      names.push(key)

      continue
    }

    const file = await originFile(origin, gitDir)
    const target = file === null ? null : includeTarget(file, newline < 0 ? '' : entry.slice(newline + 1), scan.home)
    const found = target === null ? null : await includeIfNames(target, targets, scan)

    if (found === null || (!scan.lazyFetchOff && found.some(name => PARTIAL_CLONE_KEY.test(name)))) {
      return null
    }

    names = names.concat(found)
  }

  return names
}

// Checked-out submodule roots (gitlinks with a `.git` entry) of the repository at *repo*. `status`
// and `diff` recurse into each to report it dirty, and that nested git loads the submodule's own
// config; the pins travel in the inherited env, so its names are discovered too.
async function initializedSubmodules(repo: string, scan: Scan): Promise<string[] | null> {
  // `--full-name` with `:/` lists the whole index relative to the worktree top level, so both
  // `core.worktree` and a symlinked subdirectory resolve to the physical paths git walks.
  const list = (...args: string[]) =>
    scan.probe([...inRepo(repo, scan), 'ls-files', '--full-name', ...args, '-z', ':/'], 5000, MAX_INDEX_OUTPUT)

  const listed = await list('--stage')
  const untracked = scan.untracked && repo === scan.top ? await list('--others', '--exclude-standard') : { stdout: '' }

  if (!listed || !untracked) {
    return null
  }

  // Not a repository / unreadable index: the read dies on the same index.
  if (listed.code !== 0) {
    return []
  }

  let top: string | null | undefined
  const roots: string[] = []

  // `--others` ends only a nested repository in a slash.
  const added = untracked.stdout.split('\0').flatMap(entry => (entry.endsWith('/') ? [`160000 \t${entry}`] : []))

  for (const entry of [...listed.stdout.split('\0'), ...added]) {
    const tab = entry.indexOf('\t')

    if (!entry.startsWith('160000 ') || tab < 0) {
      continue
    }

    const relative = entry.slice(tab + 1)

    scan.gitlinks += 1

    if (relative.includes(LOSSY) || scan.gitlinks > MAX_GITLINKS) {
      return null
    }

    if (top === undefined) {
      const resolved = await scan.probe([...inRepo(repo, scan), 'rev-parse', '--show-toplevel'], 2000, 64 * 1024)

      top =
        !resolved || resolved.code !== 0 || resolved.stdout.includes(LOSSY)
          ? null
          : resolved.stdout.replace(/\r?\n$/, '')
    }

    if (!top) {
      return null
    }

    const root = path.join(top, relative)

    try {
      await beforeDeadline(scan, fs.lstat(path.join(root, '.git')))
      scan.repos += 1

      if (scan.repos > MAX_SUBMODULE_REPOS) {
        return null
      }

      roots.push(root)
    } catch (error) {
      // Not checked out: git does not descend into it.
      if (!isMissing(error)) {
        return null
      }
    }
  }

  return roots
}

// Every discovered key of every repository walked from *cwd*; null refuses the read.
async function discoveredNames(cwd: string, scan: Scan): Promise<string[] | null> {
  let names: string[] = []
  const pending = [cwd]

  while (pending.length > 0) {
    const repo = pending.pop() as string
    const found = await repoProgramNames(repo, scan)
    const submodules = found === null ? null : await initializedSubmodules(repo, scan)

    if (found === null || submodules === null) {
      return null
    }

    names = names.concat(found)
    pending.push(...submodules)
  }

  return names
}

// [filter command keys to empty, keys to set false]; null past the pin cap.
function pinsFor(names: string[]): [string[], string[]] | null {
  const filters: string[] = []
  const disabled: string[] = []
  const seen = new Set<string>()

  // Dedup on the exact key git prints: section and variable lowercased, subsection case kept, and
  // `[filter "Evil"]` is a different driver from `[filter "evil"]`.
  for (const key of names) {
    const hook = HOOK_KEY.exec(key)
    const pin = hook ? `hook.${hook[1]}.enabled` : FILTER_COMMAND_KEY.test(key) ? key : null

    if (pin === null || seen.has(pin)) {
      continue
    }

    seen.add(pin)

    if (hook) {
      disabled.push(pin)
    } else {
      filters.push(pin)

      const required = `${key.slice(0, key.lastIndexOf('.'))}.required`

      if (!seen.has(required)) {
        seen.add(required)
        disabled.push(required)
      }
    }

    if (filters.length + disabled.length > MAX_PINNED_KEYS) {
      return null
    }
  }

  return [filters, disabled]
}

/**
 * `env` plus GIT_CONFIG_* pins that switch off every filter driver and configured hook the
 * repository at *cwd* (and its checked-out submodules) names, and no lazy fetch from a promisor
 * remote. Null when discovery cannot be trusted or *gitBin* cannot honour the pins. The discovery
 * probes run with the read's own `-c` pins (*config*): `ls-files` would otherwise start the
 * repository's fsmonitor.
 */
export async function repoProgramEnv(
  cwd: string,
  gitBin: string,
  env: NodeJS.ProcessEnv,
  config: string[]
): Promise<NodeJS.ProcessEnv | null> {
  try {
    const version = await gitVersion(gitBin, env)

    if (!version || !atLeast(version, MIN_GIT)) {
      return null
    }

    // Measured before discovery's clock starts: a backport probe is not discovery time.
    const lazyFetchOff = await lazyFetchHonoured(gitBin, version, env)

    // A partial clone's missing object would otherwise be fetched through the repository's
    // transport; discovery's own commands carry this and the read's `-c` pins too.
    const base: NodeJS.ProcessEnv = { ...env, GIT_NO_LAZY_FETCH: '1' }
    const deadline = performance.now() + DISCOVERY_BUDGET_MS

    const names = await discoveredNames(cwd, {
      probe: prober(gitBin, base, config, deadline),
      top: cwd,
      keys: DISCOVERY_KEYS_REGEXP,
      deadline,
      config: { bytes: 0 },
      repos: 1,
      gitlinks: 0,
      lazyFetchOff,
      home: base.HOME
    })

    const planned = names === null ? null : pinsFor(names)

    // A lookup that settled after the cutoff (before its timer fired) does not admit the scan.
    if (planned === null || performance.now() > deadline) {
      return null
    }

    const [filters, disabled] = planned

    const pins: Array<[string, string]> = [
      ...filters.map((key): [string, string] => [key, '']),
      ...disabled.map((key): [string, string] => [key, 'false'])
    ]

    if (filters.length > 0) {
      // With the filters emptied a stat refresh hashes raw bytes: the read must not write that back
      // to the index, or a file only the clean filter changes would read clean to the user.
      base.GIT_OPTIONAL_LOCKS = '0'
      pins.push(['diff.autoRefreshIndex', 'false'])
    }

    pins.forEach(([key, value], index) => {
      base[`GIT_CONFIG_KEY_${index}`] = key
      base[`GIT_CONFIG_VALUE_${index}`] = value
    })
    base.GIT_CONFIG_COUNT = String(pins.length)

    return base
  } catch {
    return null
  }
}

export type RepoWrite = 'stage' | 'unstage' | 'revert' | 'commit' | 'push'

// Hook scripts each write normally runs, besides post-index-change, which all of them can.
const HOOK_SCRIPTS: Record<RepoWrite, string> = {
  stage: '',
  unstage: '|reference-transaction',
  revert: '|post-checkout',
  commit: '|reference-transaction|pre-commit|prepare-commit-msg|commit-msg|post-commit|pre-auto-gc',
  push: '|reference-transaction|pre-push'
}

/**
 * What a clicked git write (*actions*) at *cwd* would normally run: hook scripts of that repository, and
 * programs its own config (or that of a repository nested in it) names. *recurses*: the write would also
 * start git in nested repositories. Null when that cannot be told. The answer only decides whether the
 * user is asked: the caller switches hooks off whatever is found here.
 */
export async function repoWritePrograms(
  cwd: string,
  gitBin: string,
  env: NodeJS.ProcessEnv,
  config: string[],
  actions: RepoWrite[]
): Promise<{ hooks: string[]; settings: string[]; recurses: boolean } | null> {
  const deadline = performance.now() + DISCOVERY_BUDGET_MS
  const base: NodeJS.ProcessEnv = { ...env, GIT_NO_LAZY_FETCH: '1' }

  try {
    const names = await discoveredNames(cwd, {
      probe: prober(gitBin, base, [...READ_ONLY_GIT_CONFIG, ...config], deadline),
      top: cwd,
      keys: WRITE_DISCOVERY_REGEXP,
      untracked: actions.includes('commit'),
      deadline,
      config: { bytes: 0 },
      repos: 1,
      gitlinks: 0,
      lazyFetchOff: true, // the write itself may fetch, over a transport checked below
      home: env.HOME
    })

    // Without the hooksPath pin, so that git names the directory it would use.
    const dir = await prober(gitBin, base, config, deadline)(['-C', cwd, 'rev-parse', '--git-path', 'hooks'], 2000, 64 * 1024)

    if (!names || !dir || dir.stdout.includes(LOSSY)) {
      return null
    }

    const lazyFetch = names.some(name => PARTIAL_CLONE_KEY.test(name)) // any write may fetch a missing object
    const transport = lazyFetch || actions.includes('push') ? `|${PUSH_PROGRAM_KEYS}` : ''
    const runs = new RegExp(`^(?:${WRITE_PROGRAM_KEYS}${transport}${lazyFetch ? String.raw`|remote\..*\.uploadpack` : ''})$`, 'is')
    const script = new RegExp(`^(?:post-index-change${actions.map(action => HOOK_SCRIPTS[action]).join('')})(?:\\.exe)?$`, 'i')
    const hooksDir = path.resolve(cwd, dir.stdout.replace(process.platform === 'win32' ? /\r?\n$/ : /\n$/, ''))
    const hooks: string[] = []

    // Not a repository: the write fails with git's own message.
    for (const entry of dir.code === 0 ? await fs.readdir(hooksDir).catch(error => (isMissing(error) ? [] : Promise.reject(error))) : []) {
      // Git skips a script that is not executable.
      if (script.test(entry) && (await fs.access(path.join(hooksDir, entry), fs.constants.X_OK).then(() => true, () => false))) {
        hooks.push(entry)
      }
    }

    return {
      hooks: hooks.sort(),
      settings: [...new Set(names.filter(name => runs.test(name)))],
      recurses: names.some(name => RECURSE_KEY.test(name))
    }
  } catch {
    return null
  }
}
