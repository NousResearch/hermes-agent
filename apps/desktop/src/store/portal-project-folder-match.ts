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

function bestFolderMatchForTarget(
  projects: readonly FolderMatchProject[],
  targetSegs: readonly string[]
): { depth: number; projectId: null | string } {
  let projectId: null | string = null
  let depth = -1

  for (const project of projects) {
    if (project.archived) {
      continue
    }

    const roots = project.folders?.length ? project.folders : project.path ? [project.path] : []

    for (const root of roots) {
      const rootSegs = comparisonSegments(root)

      if (rootSegs.length > depth && segmentsUnder(rootSegs, targetSegs)) {
        projectId = project.id
        depth = rootSegs.length
      }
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
  let bestId: null | string = null
  let bestDepth = -1

  for (const target of targets) {
    const targetSegs = comparisonSegments(target)

    if (!targetSegs.length) {
      continue
    }

    const hit = bestFolderMatchForTarget(projects, targetSegs)

    if (hit.projectId && hit.depth > bestDepth) {
      bestId = hit.projectId
      bestDepth = hit.depth
    }
  }

  return bestId
}
