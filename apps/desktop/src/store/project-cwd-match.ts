import { isPathUnder, pathDepth, type SidebarProjectTree } from '@/app/chat/sidebar/projects/workspace-groups'
import { isSamePath } from '@/lib/path-compare'

// The paths a tree project owns when matching a cwd, each with the depth of the root
// it rests on: its declared folders, the repos inside them, and their worktree lanes
// (a linked worktree lives OUTSIDE the repo root). A lane that is there only because
// a chat filed into the project runs elsewhere owns nothing: filing never moves a
// chat's cwd (#164194). A node without `folders` (auto project, Home, or an older
// backend that doesn't send them) keeps every lane, each its own root.
interface OwnedPath {
  path: string
  rootDepth: number
}

function projectOwnedPaths(project: SidebarProjectTree): OwnedPath[] {
  const { folders } = project
  const own = (path: null | string | undefined): OwnedPath[] =>
    path?.trim() ? [{ path, rootDepth: pathDepth(path) }] : []

  if (!folders) {
    return [
      project.path,
      ...project.repos.flatMap(repo => [repo.path, ...repo.groups.map(group => group.path)]),
      ...((project.inArchivedProject && project.linkedCwds) || [])
    ].flatMap(own)
  }

  const declared = [project.path, ...folders].filter((path): path is string => Boolean(path?.trim()))
  const owned = declared.flatMap(own)

  for (const repo of project.repos) {
    // The deepest declared folder holding the repo: a lane ranks by the folder it
    // belongs to, so a parent project's lane never outranks a nested project's folder.
    const rootDepth = Math.max(-1, ...declared.filter(dir => repo.path && isPathUnder(dir, repo.path)).map(pathDepth))

    if (rootDepth >= 0) {
      for (const path of [repo.path, ...repo.groups.map(group => group.path)]) {
        if (path?.trim()) {
          owned.push({ path, rootDepth })
        }
      }
    }
  }

  return owned
}

// The project owning `cwd` among `projects`: the deepest owning root wins (the
// sidebar's longest declared folder), then the deepest matched path. Path
// comparison is the sidebar's (NFC, Windows-case-aware), so an NFD spelling of
// a declared folder still matches.
export function projectForCwd(projects: SidebarProjectTree[], cwd: string): null | SidebarProjectTree {
  const target = (cwd || '').trim()
  let best: null | SidebarProjectTree = null
  let bestRoot = -1
  let bestDepth = -1

  if (!target) {
    return null
  }

  for (const project of projects) {
    for (const { path, rootDepth } of projectOwnedPaths(project)) {
      if (!isPathUnder(path, target)) {
        continue
      }

      const depth = pathDepth(path)

      if (rootDepth > bestRoot || (rootDepth === bestRoot && depth > bestDepth)) {
        best = project
        bestRoot = rootDepth
        bestDepth = depth
      }
    }
  }

  return best
}

/** `projects` without the folders of archived projects, except the one `cwd` works in. When no project or
 *  chat on its machine (`known`) places `cwd`, it can be a symlink into any of them: then all stay. */
export function withoutArchivedProjects(
  projects: SidebarProjectTree[],
  cwd: string,
  known: SidebarProjectTree[] = projects
): SidebarProjectTree[] {
  const own = projectForCwd(projects, cwd)?.id

  const placed =
    !cwd.trim() ||
    projectForCwd(known, cwd) !== null ||
    known.some(project => project.linkedCwds?.some(path => isSamePath(path, cwd)))

  return projects.filter(project => !project.inArchivedProject || project.id === own || !placed)
}
