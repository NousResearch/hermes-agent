// Programs a repository's own config names by a name it picks itself: clean/smudge/process filter
// drivers (selected through .gitattributes) and git 2.54+ configured hooks (`hook.<name>.event`,
// run whatever core.hooksPath says). A fixed `-c` pin cannot reach them, so each automatic read
// discovers the names for its checkout and pins every one off. Port of
// hermes_cli/_subprocess_compat.py::noninteractive_repo_git_env: bounded and fail-closed — null
// means discovery cannot be trusted and the caller skips the read instead of running it half pinned.

import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { execGit } from './no-console-git'

const FILTER_COMMAND_KEY = /^filter\..+\.(?:clean|smudge|process)$/is
// The event-level `hook.<event>.enabled` switch is void once a repository also sets
// `hook.<event>.command`, so each discovered name is disabled on its own.
const HOOK_EVENT_KEY = /^hook\.(.+)\.event$/is
// `includeIf` is evaluated against the CURRENT checkout (`onbranch:`, `gitdir:`), so the read can
// load an include this discovery's `--includes` skipped: every include target is read directly.
const INCLUDE_IF_KEY = /^includeif\..*\.path$/is
// Any include inside an include target: discovery does not walk it twice.
const INCLUDE_KEY = /^include(?:if\..*)?\.path$/is
const DISCOVERY_KEYS_REGEXP = String.raw`^(filter\..*\.(clean|smudge|process)|hook\..*\.event|include\.path|includeif\..*\.path)$`
// Only the repository's own config is untrusted; the user's global/system config stays theirs.
const REPOSITORY_SCOPES = new Set(['local', 'worktree'])
const MAX_INCLUDE_TARGETS = 16
// Each pinned key costs two env entries; past this many every spawn would fail with E2BIG.
const MAX_PINNED_KEYS = 256
// Repositories (superproject + nested submodules) walked per read.
const MAX_SUBMODULE_REPOS = 64
// Git's `--get-regexp` is locale-sensitive: under a UTF-8 locale `.` does not match a byte that is
// not valid UTF-8, so such a name would be silently left out. The C locale matches every byte; a
// name that then does not decode round-trip (U+FFFD) refuses the read.
const BYTE_LOCALE = { LANG: 'C', LC_ALL: 'C' }
const LOSSY = '\uFFFD'

type Probe = (args: string[], timeoutMs: number) => Promise<{ code: number; stdout: string } | null>

function prober(gitBin: string, env: NodeJS.ProcessEnv, config: string[]): Probe {
  const pins = config.flatMap(entry => ['-c', entry])

  return async (args, timeoutMs) => {
    try {
      const result = await execGit(gitBin, [...pins, ...args], { env: { ...env, ...BYTE_LOCALE }, timeoutMs })

      return result.code === null ? null : { code: result.code, stdout: result.stdout }
    } catch {
      return null
    }
  }
}

// Git resolves `~/` and a path relative to the including file; `~user/` and `%(prefix)/` are not
// worth reimplementing, so a repository naming one refuses the read.
function includeTarget(configFile: string, value: string): string | null {
  if (value.startsWith('%(') || (value.startsWith('~') && !value.startsWith('~/'))) {
    return null
  }

  const expanded = value.startsWith('~/') ? path.join(os.homedir(), value.slice(2)) : value

  return path.resolve(path.dirname(configFile), expanded)
}

// Absolute path of the config file an entry came from; git prints repo-local origins relative to
// the worktree top level, not to *repo*. Null refuses the read.
async function originFile(origin: string, repo: string, probe: Probe): Promise<string | null> {
  if (!origin.startsWith('file:')) {
    return null
  }

  const file = origin.slice('file:'.length)

  if (path.isAbsolute(file)) {
    return file
  }

  const top = await probe(['-C', repo, 'rev-parse', '--show-toplevel'], 2000)

  if (!top || top.code !== 0 || top.stdout.includes(LOSSY)) {
    return null
  }

  return path.join(top.stdout.replace(/\r?\n$/, ''), file) // a checkout path may end in a space
}

// Keys of one conditional include target, read directly whatever its condition. [] for a missing
// or already-read target (git skips a missing include file); null refuses the read.
async function includeIfNames(target: string, targets: Set<string>, probe: Probe): Promise<string[] | null> {
  let real: string
  let isFile: boolean

  try {
    real = await fs.realpath(target)
    isFile = (await fs.stat(real)).isFile()
  } catch {
    return []
  }

  if (targets.has(real)) {
    return []
  }

  // A FIFO/device/directory, or too many targets to read on every refresh.
  if (!isFile || targets.size >= MAX_INCLUDE_TARGETS) {
    return null
  }

  targets.add(real)

  const included = await probe(['config', '--file', real, '--name-only', '-z', '--get-regexp', DISCOVERY_KEYS_REGEXP], 2000)

  if (!included || (included.code !== 0 && included.code !== 1) || included.stdout.includes(LOSSY)) {
    return null
  }

  const found = included.stdout.split('\0')

  // An include inside an include target would need the same walk again; refuse instead.
  return found.some(name => INCLUDE_KEY.test(name)) ? null : found
}

// Filter-command, hook and include keys git would load from the repository's own config at *repo*.
async function repoProgramNames(repo: string, probe: Probe): Promise<string[] | null> {
  const listed = await probe(
    ['-C', repo, 'config', '--includes', '--show-scope', '--show-origin', '-z', '--get-regexp', DISCOVERY_KEYS_REGEXP],
    2000
  )

  // rc 1 is "no such key": a verdict, not a failure.
  if (!listed || (listed.code !== 0 && listed.code !== 1) || listed.stdout.includes(LOSSY)) {
    return null
  }

  const names: string[] = []
  const targets = new Set<string>()
  // -z --show-scope --show-origin: "<scope>\0<origin>\0<key>\n<value>\0" per entry.
  const fields = listed.stdout.split('\0')

  for (let i = 0; i + 3 <= fields.length; i += 3) {
    const [scope, origin, entry] = fields.slice(i, i + 3)
    const newline = entry.indexOf('\n')
    const key = newline < 0 ? entry : entry.slice(0, newline)

    if (!REPOSITORY_SCOPES.has(scope)) {
      continue
    }

    if (!INCLUDE_IF_KEY.test(key)) {
      names.push(key)

      continue
    }

    const file = await originFile(origin, repo, probe)
    const target = file === null ? null : includeTarget(file, newline < 0 ? '' : entry.slice(newline + 1))
    const found = target === null ? null : await includeIfNames(target, targets, probe)

    if (found === null) {
      return null
    }

    names.push(...found)
  }

  return names
}

// Checked-out submodule roots (gitlinks with a `.git` entry) of the repository at *repo*. `status`
// and `diff` recurse into each to report it dirty, and that nested git loads the submodule's own
// config; the pins travel in the inherited env, so its names are discovered too.
async function initializedSubmodules(repo: string, probe: Probe): Promise<string[] | null> {
  // `:/` lists the whole index from any subdirectory; paths stay relative to *repo*.
  const listed = await probe(['-C', repo, 'ls-files', '--stage', '-z', ':/'], 5000)

  if (!listed) {
    return null
  }

  // Not a repository / unreadable index: the read dies on the same index.
  if (listed.code !== 0) {
    return []
  }

  const roots: string[] = []

  for (const entry of listed.stdout.split('\0')) {
    const tab = entry.indexOf('\t')

    if (!entry.startsWith('160000 ') || tab < 0) {
      continue
    }

    const relative = entry.slice(tab + 1)

    if (relative.includes(LOSSY)) {
      return null
    }

    const root = path.join(repo, relative)

    try {
      await fs.lstat(path.join(root, '.git'))
      roots.push(root)
    } catch {
      // Not checked out: git does not descend into it.
    }
  }

  return roots
}

/**
 * `env` plus GIT_CONFIG_* pins that switch off every filter driver and configured hook the
 * repository at *cwd* (and its checked-out submodules) names, and no lazy fetch from a promisor
 * remote. Null when discovery cannot be trusted. The discovery probes run with the read's own
 * `-c` pins (*config*): `ls-files` would otherwise start the repository's fsmonitor.
 */
export async function repoProgramEnv(
  cwd: string,
  gitBin: string,
  env: NodeJS.ProcessEnv,
  config: string[]
): Promise<NodeJS.ProcessEnv | null> {
  // A partial clone's missing blob would otherwise be fetched through the repository's transport.
  const base: NodeJS.ProcessEnv = { ...env, GIT_NO_LAZY_FETCH: '1' }
  const probe = prober(gitBin, base, config)
  const names: string[] = []
  const pending = [cwd]
  let visited = 0

  while (pending.length > 0) {
    const repo = pending.pop() as string

    visited += 1

    const found = visited <= MAX_SUBMODULE_REPOS ? await repoProgramNames(repo, probe) : null
    const submodules = found === null ? null : await initializedSubmodules(repo, probe)

    if (found === null || submodules === null) {
      return null
    }

    names.push(...found)
    pending.push(...submodules)
  }

  const filters: string[] = []
  const disabled: string[] = []
  const seen = new Set<string>()

  // Dedup on the exact key git prints: section and variable lowercased, subsection case kept, and
  // `[filter "Evil"]` is a different driver from `[filter "evil"]`.
  for (const raw of names) {
    const key = raw.trim()
    const hook = HOOK_EVENT_KEY.exec(key)

    if (!key || seen.has(key) || !(hook || FILTER_COMMAND_KEY.test(key))) {
      continue
    }

    seen.add(key)

    if (hook) {
      disabled.push(`hook.${hook[1]}.enabled`)
    } else {
      filters.push(key)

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
}
