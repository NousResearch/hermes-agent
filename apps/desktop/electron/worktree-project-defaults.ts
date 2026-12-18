// Per-project worktree defaults from the profile's config.yaml
// (`worktree_projects`). Each connection reads its own profile, so one machine
// can isolate a project's chats while another profile leaves it alone:
//
//   worktree_projects:
//     - path: ~/src/app          # the project's main checkout
//       isolate: true            # new chats here start in a fresh worktree
//       parent: /mnt/fast/lanes  # where its worktrees go (default <repo>/.worktrees)
//       branch_prefix: feat/     # new branch names (default hermes/)
//
// Mirrors hermes_cli/web_git.py (`_project_default`), which serves the same
// settings for a remote gateway.

import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { readLocalConfigRecord } from './local-skin'

export interface WorktreeProjectDefault {
  branchPrefix: string
  isolate: boolean
  parent: null | string
}

export const DEFAULT_BRANCH_PREFIX = 'hermes/'

function expandHome(value: string): string {
  return value === '~' || value.startsWith('~/') ? path.join(os.homedir(), value.slice(1)) : value
}

function realOrResolved(value: string): string {
  const resolved = path.resolve(expandHome(value))

  try {
    return fs.realpathSync(resolved)
  } catch {
    return resolved
  }
}

/** The entry in `entries` whose `path` names `repoRoot`, or null. */
export function matchWorktreeProjectDefault(entries: unknown, repoRoot: string): null | WorktreeProjectDefault {
  if (!Array.isArray(entries)) {
    return null
  }

  const root = realOrResolved(repoRoot)

  for (const entry of entries) {
    if (!entry || typeof entry !== 'object' || typeof entry.path !== 'string' || !entry.path.trim()) {
      continue
    }

    if (realOrResolved(entry.path.trim()) !== root) {
      continue
    }

    const parent = typeof entry.parent === 'string' && entry.parent.trim() ? expandHome(entry.parent.trim()) : null
    const prefix = typeof entry.branch_prefix === 'string' ? entry.branch_prefix.trim() : ''

    return { branchPrefix: prefix || DEFAULT_BRANCH_PREFIX, isolate: entry.isolate === true, parent }
  }

  return null
}

/** True when the profile opts any project into isolated chats (no git needed to say no). */
export function anyWorktreeProjectIsolates(entries: unknown): boolean {
  return Array.isArray(entries) && entries.some(entry => entry && typeof entry === 'object' && entry.isolate === true)
}

export function readWorktreeProjects(profileHome: null | string): unknown {
  return profileHome ? readLocalConfigRecord(profileHome)?.worktree_projects : undefined
}

/** Refuse a configured parent folder that is not an absolute, existing, writable directory. */
export function assertWorktreeParent(parent: string): void {
  let problem = ''

  if (!path.isAbsolute(parent)) {
    problem = 'it is not an absolute path'
  } else if (!fs.existsSync(parent)) {
    problem = 'it does not exist'
  } else if (!fs.statSync(parent).isDirectory()) {
    problem = 'it is not a folder'
  } else {
    try {
      fs.accessSync(parent, fs.constants.W_OK)
    } catch {
      problem = 'it is not writable'
    }
  }

  if (problem) {
    throw Object.assign(
      new Error(
        `worktree_parent_unavailable: The worktree folder ${parent} set in worktree_projects cannot be used: ${problem}. Nothing was created.`
      ),
      { code: 'worktree_parent_unavailable' }
    )
  }
}
