/** Shared Portal project folder-owner matcher (parity with `tui_gateway/project_tree.py`:
 *  `_comparison_segments`, `_FolderIndex`, and `_project_for_session`). */

export interface FolderMatchProject {
  archived?: boolean
  folders?: string[]
  id: string
  path?: null | string
}

function isWindowsPath(rawTrimmed: string): boolean {
  return /^[A-Za-z]:[/\\]/.test(rawTrimmed) || rawTrimmed.startsWith('\\') || rawTrimmed.startsWith('//')
}

function foldUnicodeCase(segment: string): string {
  // Keep Turkish dotless `\u0131` distinct from ASCII `i` (parity with Python `str.casefold()`),
  // while folding sharp-S (`ß`/`ẞ` -> `ss`), ligatures, Greek sigma, and mixed-case segments.
  return segment
    .normalize('NFC')
    .replace(/[^\u0131]+/g, chunk => chunk.toLowerCase().toUpperCase().toLowerCase())
    .normalize('NFC')
}

/** Path segments suitable for cross-host containment checks (NFC-normalized; Windows drive/UNC
 *  paths detect case-insensitivity before stripping trailing root separators and apply Unicode
 *  case folding, mirroring `tui_gateway/project_tree.py:_comparison_segments`). */
function comparisonSegments(rawPath: null | string | undefined): string[] {
  const trimmed = (rawPath ?? '').trim()

  if (!trimmed) {
    return []
  }

  const windows = isWindowsPath(trimmed)
  const stripped = trimmed.replace(/[/\\]+$/, '')

  if (!stripped) {
    return []
  }

  const segs = stripped
    .split(/[/\\]/)
    .filter(Boolean)
    .map(segment => segment.normalize('NFC'))

  return windows ? segs.map(foldUnicodeCase) : segs
}

function segmentsUnder(folderSegs: readonly string[], targetSegs: readonly string[]): boolean {
  if (!folderSegs.length || targetSegs.length < folderSegs.length) {
    return false
  }

  return folderSegs.every((segment, index) => targetSegs[index] === segment)
}

interface FolderRoot {
  projectId: string
  segs: readonly string[]
}

// Every session is matched against the same project list, and normalizing a folder costs far more
// than comparing it. Project lists are replaced wholesale (never mutated), so the list's reference
// is the cache key: an edited, archived or re-synced project arrives in a new list.
const folderRootsByProjects = new WeakMap<readonly FolderMatchProject[], readonly FolderRoot[]>()

/** Active projects' comparable folder roots, in project then folder order (ties keep the first). */
function folderRoots(projects: readonly FolderMatchProject[]): readonly FolderRoot[] {
  const cached = folderRootsByProjects.get(projects)

  if (cached) {
    return cached
  }

  const roots: FolderRoot[] = []

  for (const project of projects) {
    if (project.archived) {
      continue
    }

    for (const root of project.folders?.length ? project.folders : project.path ? [project.path] : []) {
      const segs = comparisonSegments(root)

      if (segs.length) {
        roots.push({ projectId: project.id, segs })
      }
    }
  }

  folderRootsByProjects.set(projects, roots)

  return roots
}

function bestFolderMatchForTarget(
  roots: readonly FolderRoot[],
  targetSegs: readonly string[]
): { depth: number; projectId: null | string } {
  let projectId: null | string = null
  let depth = -1

  for (const root of roots) {
    if (root.segs.length > depth && segmentsUnder(root.segs, targetSegs)) {
      projectId = root.projectId
      depth = root.segs.length
    }
  }

  return { depth, projectId }
}

/** Resolve the single active project owning any of `targets` (ordered `[cwd, git_repo_root]`)
 *  by deepest matched path segment count, keeping the earlier target (`cwd`) on ties. */
export function matchActiveFolderPortalProject(
  projects: readonly FolderMatchProject[],
  targets: readonly (null | string | undefined)[]
): null | string {
  const roots = folderRoots(projects)
  let bestId: null | string = null
  let bestDepth = -1

  for (const target of targets) {
    const targetSegs = comparisonSegments(target)

    if (!targetSegs.length) {
      continue
    }

    const hit = bestFolderMatchForTarget(roots, targetSegs)

    if (hit.projectId && hit.depth > bestDepth) {
      bestId = hit.projectId
      bestDepth = hit.depth
    }
  }

  return bestId
}
