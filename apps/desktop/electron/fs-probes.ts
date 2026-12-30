// Filesystem probes for Desktop boot, updates and version reporting.

import fs from 'node:fs'
import path from 'node:path'

export function fileExists(filePath: string): boolean {
  try {
    return fs.statSync(filePath).isFile()
  } catch {
    return false
  }
}

/**
 * What a path from a chat or a session names; null when nothing answers. Never ask about such a path
 * synchronously: Windows takes about 21 s to give up on a share that is gone, and every window waits with it.
 */
export async function pathKind(filePath: string): Promise<'directory' | 'file' | null> {
  try {
    const stat = await fs.promises.stat(filePath)

    return stat.isDirectory() ? 'directory' : stat.isFile() ? 'file' : null
  } catch {
    return null
  }
}

/** Where a shell starts: the folder itself, the folder of a file, or `fallback` when nothing answers. */
export async function startFolder(candidate: string, fallback: string): Promise<string> {
  const kind = await pathKind(candidate)

  return kind === 'directory' ? candidate : kind === 'file' ? path.dirname(candidate) : fallback
}

export function isGitCheckout(root: string): boolean {
  return fs.existsSync(path.join(root, '.git'))
}

export function directoryExists(filePath: string): boolean {
  try {
    return fs.statSync(filePath).isDirectory()
  } catch {
    return false
  }
}

// Same priority as resolveUpdateRoot, without blocking About on checkout I/O.
// A .git file (worktree) and a .git directory are both valid.
export async function resolveVersionRoot(
  override: string | undefined,
  source: string | null,
  active: string
): Promise<string> {
  const roots = [override ? path.resolve(override) : null, source, active]
  const candidates = await Promise.all(
    roots.map(async (root, index) => {
      if (!root) {
        return null
      }
      if (index !== 0) {
        try {
          if (!(await fs.promises.stat(path.join(root, 'hermes_cli', 'main.py'))).isFile()) {
            return null
          }
        } catch {
          return null
        }
      }
      try {
        await fs.promises.access(path.join(root, '.git'))
        return { root, git: true }
      } catch {
        return { root, git: false }
      }
    })
  )

  return candidates.find(candidate => candidate?.git)?.root ?? candidates.find(Boolean)?.root ?? active
}
