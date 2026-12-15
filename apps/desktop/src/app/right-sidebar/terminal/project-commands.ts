import { atom } from 'nanostores'

import type { HermesProjectCommandsFile, HermesTerminalExit } from '@/global'
import { runtimeTranslations } from '@/i18n'
import type { ProjectCommandsCopy } from '@/i18n/types_project_commands'
import {
  type ParsedProjectCommands,
  parseProjectCommands,
  type ProjectCommand,
  projectCommandCwd,
  projectCommandWhere,
  worktreeName
} from '@/lib/project-commands'
import { readKey, writeKey } from '@/lib/storage'
import { confirm } from '@/store/confirm'
import { notify } from '@/store/notifications'

import { setTerminalTakeover } from '../store'

import { createRunTerminal } from './terminals'

// A project's `.hermes/commands.json` is code from the repository: nothing in it runs until this
// device has trusted that exact content (sha256) for that repository. Trust is per repository
// (shared by its worktrees); exit statuses are per worktree, so the same preset run in two
// worktrees keeps two results.

const TRUST_KEY = 'hermes.desktop.projectCommands.trusted.v1'
const RESULTS_KEY = 'hermes.desktop.projectCommands.results.v1'
const MAX_TRUSTED_PER_PROJECT = 20
const MAX_RESULTS = 200

export type ProjectCommandsTrust = 'changed' | 'new' | 'trusted'

export interface ProjectCommandsState extends ParsedProjectCommands {
  file: HermesProjectCommandsFile
  trust: ProjectCommandsTrust
}

export interface ProjectCommandResult {
  code: null | number
  signal: null | string
  /** Epoch ms the command ended. */
  at: number
}

function readRecord<T>(key: string): Record<string, T> {
  try {
    const parsed = JSON.parse(readKey(key) || '{}') as unknown

    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, T>) : {}
  } catch {
    return {}
  }
}

export function projectCommandsTrust(project: string, sha256: string): ProjectCommandsTrust {
  const trusted = readRecord<string[]>(TRUST_KEY)[project]

  if (!Array.isArray(trusted) || !trusted.length) {
    return 'new'
  }

  return trusted.includes(sha256) ? 'trusted' : 'changed'
}

export function trustProjectCommands(project: string, sha256: string): void {
  const all = readRecord<string[]>(TRUST_KEY)
  const kept = (Array.isArray(all[project]) ? all[project] : []).filter(sha => sha !== sha256)

  all[project] = [sha256, ...kept].slice(0, MAX_TRUSTED_PER_PROJECT)
  writeKey(TRUST_KEY, JSON.stringify(all))
}

export const projectCommandResultKey = (root: string, id: string) => `${root}\n${id}`

// Every window shares the stored record, so it (not a window's atom) is the source of truth: a
// save merges into what storage holds now, and the atom follows other windows' saves.
export const $projectCommandResults = atom<Record<string, ProjectCommandResult>>(
  readRecord<ProjectCommandResult>(RESULTS_KEY)
)

// Retry only unsaved exits. Replaying the entire atom could resurrect another window's deleted rows.
const pending = new Map<string, ProjectCommandResult>()

function mergedResults() {
  const rows = readRecord<ProjectCommandResult>(RESULTS_KEY)
  for (const [key, result] of pending) {
    if (rows[key]?.at > result.at) {
      pending.delete(key)
    } else {
      rows[key] = result
    }
  }

  const sorted = Object.entries(rows).sort(([, a], [, b]) => b.at - a.at)
  for (const [key] of sorted.slice(MAX_RESULTS)) {
    pending.delete(key)
  }

  return Object.fromEntries(sorted.slice(0, MAX_RESULTS))
}

if (typeof window !== 'undefined') {
  window.addEventListener('storage', event => {
    if (event.key === RESULTS_KEY || event.key === null) {
      $projectCommandResults.set(mergedResults())
    }
  })
}

export function recordProjectCommandResult(key: string, exit: HermesTerminalExit, at = Date.now()): void {
  pending.set(key, { at, code: exit.code, signal: exit.signal })
  const newest = mergedResults()
  if (writeKey(RESULTS_KEY, JSON.stringify(newest))) {
    pending.clear()
  }
  $projectCommandResults.set(newest)
}

/** The worktree's commands for this platform, or null when there is no file (or no local git). */
export async function readProjectCommands(cwd: string): Promise<null | ProjectCommandsState> {
  const read = window.hermesDesktop?.git?.projectCommands

  if (!read || !cwd) {
    return null
  }

  const file = await read(cwd).catch(() => null)

  if (!file || (file.text === null && !file.error)) {
    return null
  }

  const parsed: ParsedProjectCommands =
    file.text === null
      ? { commands: [], error: 'invalid', otherPlatforms: 0, skipped: 0 }
      : parseProjectCommands(file.text, file.platform)

  return { ...parsed, file, trust: file.sha256 ? projectCommandsTrust(file.project, file.sha256) : 'new' }
}

function reviewLine(command: ProjectCommand, root: string, copy: ProjectCommandsCopy): string {
  const env = Object.entries(command.env).map(([name, value]) => `${name}=${value}`)

  return [
    `$ ${command.command}`,
    `${copy.folder}: ${projectCommandWhere(root, command.cwd)}`,
    `${copy.environment}: ${env.join(', ') || copy.none}`,
    `${copy.platforms}: ${command.platforms.join(', ') || copy.allPlatforms}`
  ].join('\n')
}

/** Show every command in this exact file version; trusting records its hash for the repository. */
export async function reviewProjectCommands(state: ProjectCommandsState): Promise<boolean> {
  const { file } = state

  if (!file.sha256 || !state.commands.length) {
    return false
  }

  const copy = runtimeTranslations().rightSidebar.projectCommands
  const intro = state.trust === 'changed' ? copy.reviewChangedIntro : copy.reviewIntro
  // Named by worktree, never by absolute path: the dialog may be on screen or in a screenshot.
  const shown = projectCommandWhere(file.root, '.hermes/commands.json')

  const ok = await confirm({
    confirmLabel: copy.trust,
    description: state.skipped ? `${intro(shown)} ${copy.skipped(state.skipped)}` : intro(shown),
    details: state.commands.map(command => ({ label: command.label, value: reviewLine(command, file.root, copy) })),
    title: copy.reviewTitle
  })

  if (ok) {
    trustProjectCommands(file.project, file.sha256)
  }

  return ok
}

/** Re-read the file, ask for a review when this version is not trusted, then run the command as
 *  it is in the file now (never a stale copy from when the menu opened). */
export async function runProjectCommand(cwd: string, picked: ProjectCommand): Promise<boolean> {
  let state = await readProjectCommands(cwd)
  const command = state?.commands.find(entry => entry.id === picked.id)

  if (!state || !command) {
    notify({ kind: 'warning', message: runtimeTranslations().rightSidebar.projectCommands.missing(picked.label) })

    return false
  }

  if (state.trust !== 'trusted' && !(await reviewProjectCommands(state))) {
    return false
  }

  // The review took time: run only what was reviewed.
  state = await readProjectCommands(cwd)

  if (!state || state.trust !== 'trusted') {
    return false
  }

  const reviewed = state.commands.find(entry => entry.id === picked.id)

  if (!reviewed) {
    return false
  }

  createRunTerminal(projectCommandCwd(state.file.root, reviewed.cwd), {
    command: reviewed.command,
    env: reviewed.env,
    // Two worktrees' runs of one command sit side by side: the tab says which is which.
    label: `${reviewed.label} · ${worktreeName(state.file.root)}`,
    resultKey: projectCommandResultKey(state.file.root, reviewed.id)
  })
  setTerminalTakeover(true)

  return true
}
