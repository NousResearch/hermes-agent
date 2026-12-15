// `.hermes/commands.json`: a project's checked-in terminal command presets.
//
//   { "commands": [
//       { "id": "test", "label": "Desktop tests", "command": "pnpm test",
//         "cwd": "apps/desktop", "env": { "CI": "1" }, "platforms": ["linux", "darwin"] } ] }
//
// Pure parsing: an entry that breaks a rule is skipped and counted, never
// guessed at, so the review dialog shows exactly what will run.

import { MAX_PROJECT_COMMAND_ENV, PROJECT_COMMAND_ENV_NAME } from '../../../shared/src/project-command-limits'

export interface ProjectCommand {
  id: string
  label: string
  command: string
  /** Folder under the worktree root, `/`-separated; '' is the root itself. */
  cwd: string
  env: Record<string, string>
  /** Node platform names it runs on; empty = every platform. */
  platforms: string[]
}

export interface ParsedProjectCommands {
  /** Commands for this platform, in file order. */
  commands: ProjectCommand[]
  /** Commands declared only for other platforms. */
  otherPlatforms: number
  /** Entries that broke a rule (missing fields, folder outside the worktree, duplicate id). */
  skipped: number
  /** The file itself is unusable. */
  error?: 'invalid'
}

const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/
const MAX_COMMANDS = 50

const text = (value: unknown, max: number): string =>
  typeof value === 'string' && value.trim() && value.length <= max ? value.trim() : ''

/** The folder as a clean relative path, or null when it is absolute or leaves the worktree. */
export function projectCommandFolder(value: unknown): null | string {
  if (value === undefined) {
    return ''
  }

  if (typeof value !== 'string' || /^([A-Za-z]:)?[\\/]/.test(value) || value.startsWith('~')) {
    return null
  }

  const parts = value.split(/[\\/]+/).filter(part => part && part !== '.')

  return parts.includes('..') ? null : parts.join('/')
}

function projectCommandEnv(value: unknown): null | Record<string, string> {
  if (value === undefined) {
    return {}
  }

  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return null
  }

  const entries = Object.entries(value as Record<string, unknown>)

  // Same rules main applies when it runs the command, so a reviewed entry is never cut at launch.
  return entries.length <= MAX_PROJECT_COMMAND_ENV &&
    entries.every(([name, val]) => PROJECT_COMMAND_ENV_NAME.test(name) && typeof val === 'string')
    ? (Object.fromEntries(entries) as Record<string, string>)
    : null
}

function projectCommand(raw: unknown): null | ProjectCommand {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return null
  }

  const entry = raw as Record<string, unknown>
  const id = typeof entry.id === 'string' && ID.test(entry.id) ? entry.id : ''
  const command = text(entry.command, 4000)
  const cwd = projectCommandFolder(entry.cwd)
  const env = projectCommandEnv(entry.env)
  const platforms = entry.platforms === undefined ? [] : entry.platforms

  if (!id || !command || cwd === null || env === null || !Array.isArray(platforms)) {
    return null
  }

  if (!platforms.every(platform => typeof platform === 'string' && platform)) {
    return null
  }

  return { command, cwd, env, id, label: text(entry.label, 80) || id, platforms: platforms as string[] }
}

export function parseProjectCommands(source: string, platform: string): ParsedProjectCommands {
  let parsed: unknown

  try {
    parsed = JSON.parse(source)
  } catch {
    return { commands: [], error: 'invalid', otherPlatforms: 0, skipped: 0 }
  }

  const list = parsed && typeof parsed === 'object' ? (parsed as { commands?: unknown }).commands : undefined

  if (!Array.isArray(list)) {
    return { commands: [], error: 'invalid', otherPlatforms: 0, skipped: 0 }
  }

  const seen = new Set<string>()
  const result: ParsedProjectCommands = { commands: [], otherPlatforms: 0, skipped: 0 }

  for (const raw of list.slice(0, MAX_COMMANDS)) {
    const command = projectCommand(raw)

    if (!command || seen.has(command.id)) {
      result.skipped += 1
      continue
    }

    seen.add(command.id)

    if (command.platforms.length && !command.platforms.includes(platform)) {
      result.otherPlatforms += 1
    } else {
      result.commands.push(command)
    }
  }

  result.skipped += Math.max(0, list.length - MAX_COMMANDS)

  return result
}

/** The worktree's folder name: how menus, tabs and the review name a worktree. */
export const worktreeName = (root: string) => root.split(/[\\/]/).filter(Boolean).pop() || root

/** Where a command runs, as shown to the user: `<worktree>/<folder>`. */
export const projectCommandWhere = (root: string, folder: string) => `${worktreeName(root)}/${folder}`

/** Absolute folder a command runs in, using the root's own separator. */
export function projectCommandCwd(root: string, folder: string): string {
  if (!folder) {
    return root
  }

  const sep = root.includes('\\') && !root.includes('/') ? '\\' : '/'

  return `${root.replace(/[\\/]+$/, '')}${sep}${folder.split('/').join(sep)}`
}
