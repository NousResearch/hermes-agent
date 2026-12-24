// Project command presets: the checked-in `.hermes/commands.json` of the git
// worktree a terminal opens in. Main only locates and reads the file (with its
// hash, so the renderer can tell a reviewed copy from a changed one); parsing,
// trust and the menu live in the renderer, and running goes through the
// terminal's own `run` start (terminal-ipc.ts).
import { execFile } from 'node:child_process'
import crypto from 'node:crypto'
import fs from 'node:fs/promises'
import path from 'node:path'

import { MAX_PROJECT_COMMAND_ENV, PROJECT_COMMAND_ENV_NAME } from '../../shared/src/project-command-limits'

import { resolveRequestedPathForIpc } from './hardening'

export const PROJECT_COMMANDS_RELATIVE_PATH = path.join('.hermes', 'commands.json')

// A command list, not a data file: anything larger is refused rather than read.
const MAX_PROJECT_COMMANDS_BYTES = 64 * 1024

export interface ProjectCommandsFile {
  /** The worktree's top level: where commands run and their results are kept. */
  root: string
  /** The repository every worktree of it shares (git common dir): what a review trusts. */
  project: string
  file: string
  platform: NodeJS.Platform
  /** Null when the worktree has no commands file. */
  text: null | string
  sha256: null | string
  error?: 'too-large'
}

/** A one-shot run request from the renderer (`terminal.start({ run })`), or null when malformed.
 *  The environment passes whole or the run is refused: a trimmed copy would run without a
 *  setting the user reviewed (or with the user's own value in its place). */
export function oneShotRun(raw: unknown): null | { command: string; env: Record<string, string> } {
  if (!raw || typeof raw !== 'object') {
    return null
  }

  const { command, env = {} } = raw as { command?: unknown; env?: unknown }

  if (typeof command !== 'string' || !command.trim()) {
    return null
  }

  if (!env || typeof env !== 'object' || Array.isArray(env)) {
    return null
  }

  const entries = Object.entries(env as Record<string, unknown>)

  const whole =
    entries.length <= MAX_PROJECT_COMMAND_ENV &&
    entries.every(([name, value]) => PROJECT_COMMAND_ENV_NAME.test(name) && typeof value === 'string')

  return whole ? { command, env: Object.fromEntries(entries) as Record<string, string> } : null
}

/** Arguments that make the terminal's own shell run `command` once and exit with its status. */
export function oneShotShellArgs(shell: { args: string[]; name: string }, command: string): string[] {
  const name = shell.name.toLowerCase()

  if (name.startsWith('pwsh') || name.startsWith('powershell')) {
    return ['-NoLogo', '-Command', command]
  }

  if (name.startsWith('cmd')) {
    return ['/d', '/s', '/c', command]
  }

  // Same startup files as the interactive tab, so PATH and version managers match.
  return [...shell.args, '-c', command]
}

function gitOutput(gitBin: string, args: string[], cwd: string): Promise<string> {
  return new Promise((resolve, reject) => {
    execFile(gitBin, args, { cwd, encoding: 'utf8', timeout: 10_000, windowsHide: true }, (error, stdout) =>
      error ? reject(error) : resolve(String(stdout))
    )
  })
}

async function realpathOr(target: string): Promise<string> {
  try {
    return await fs.realpath(target)
  } catch {
    return target
  }
}

/** The commands file of the worktree containing `cwd`, or null outside a git worktree. */
export async function readProjectCommandsFile(
  cwd: unknown,
  gitBin: null | string,
  platform: NodeJS.Platform = process.platform
): Promise<null | ProjectCommandsFile> {
  if (!gitBin || typeof cwd !== 'string' || !cwd.trim()) {
    return null
  }

  let resolved: string
  let lines: string[]

  try {
    resolved = resolveRequestedPathForIpc(cwd, { purpose: 'Project commands' })
    lines = (await gitOutput(gitBin, ['rev-parse', '--show-toplevel', '--git-common-dir'], resolved)).split(/\r?\n/)
  } catch {
    return null
  }

  const [top, common] = lines.map(line => line.trim())

  if (!top || !common) {
    return null
  }

  const root = path.resolve(top)
  // `--git-common-dir` may print a path relative to where git ran.
  const project = await realpathOr(path.resolve(resolved, common))
  const file = path.join(root, PROJECT_COMMANDS_RELATIVE_PATH)
  const base = { file, platform, project, root }

  let stat

  try {
    stat = await fs.stat(file)
  } catch {
    return { ...base, sha256: null, text: null }
  }

  if (!stat.isFile()) {
    return { ...base, sha256: null, text: null }
  }

  if (stat.size > MAX_PROJECT_COMMANDS_BYTES) {
    return { ...base, error: 'too-large', sha256: null, text: null }
  }

  const bytes = await fs.readFile(file)

  return { ...base, sha256: crypto.createHash('sha256').update(bytes).digest('hex'), text: bytes.toString('utf8') }
}
