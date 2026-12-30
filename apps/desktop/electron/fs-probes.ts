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
