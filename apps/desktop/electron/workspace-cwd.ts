import path from 'node:path'

/** True when `dir` lives inside a packaged app bundle / install tree. */
function isPackagedInstallPath(dir, { installRoots, isPackaged }: { installRoots: string[]; isPackaged: boolean }) {
  if (!isPackaged || !dir) {
    return false
  }

  let resolved

  try {
    resolved = path.resolve(String(dir))
  } catch {
    return false
  }

  const roots = new Set((installRoots ?? []).filter(Boolean).map(candidate => path.resolve(String(candidate))))

  for (const root of roots) {
    if (resolved === root) {
      return true
    }

    const rel = path.relative(root, resolved) as any

    if (rel && !rel.startsWith('..') && !path.isAbsolute(rel)) {
      return true
    }
  }

  return false
}

/** The first of `candidates` that may hold a workspace. Asked without blocking: the default project folder
 *  can sit on a drive that is asleep, and every window would wait for it. */
async function firstWorkspaceDir(
  candidates: (null | string | undefined)[],
  usable: (dir: string) => boolean | Promise<boolean>
): Promise<null | string> {
  for (const candidate of candidates) {
    if (!candidate) {
      continue
    }

    const resolved = path.resolve(candidate)

    if (await usable(resolved)) {
      return resolved
    }
  }

  return null
}

export { firstWorkspaceDir, isPackagedInstallPath }
