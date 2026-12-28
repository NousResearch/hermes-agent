import { desktopDefaultCwd, type DesktopFsSessionScope, selectDesktopPaths } from '@/lib/desktop-fs'

// Pick one project folder via the remote-aware picker: a remote gateway
// browses the backend filesystem (seeded at its default cwd) where sessions
// run; local mode opens the native dialog. Returns the absolute path, or null
// if cancelled.
export type ProjectFolderOwner = { connectionId: null | string; profile: string }

// One folder picker at a time: each pick request takes the next number, and a request whose
// starting folder arrives after a newer request began settles empty instead of opening, so a
// slow machine's late default cwd never takes over (or strands) a newer machine's pick.
let projectFolderPickRequest = 0

async function openProjectFolderPicker(multiple: boolean, scope?: DesktopFsSessionScope): Promise<string[]> {
  const request = ++projectFolderPickRequest
  const defaultPath = (await desktopDefaultCwd(scope))?.cwd

  if (request !== projectFolderPickRequest) {
    return []
  }

  const options = { defaultPath, directories: true, multiple }

  return scope ? selectDesktopPaths(options, scope) : selectDesktopPaths(options)
}

/** `owner` is the machine + agent the folder is for (a sidebar agent's New project or Attach
 *  folder), so the picker lists, starts in and creates folders on that machine (HADESK-814). */
export async function pickProjectFolder(owner?: ProjectFolderOwner): Promise<null | string> {
  const scope: DesktopFsSessionScope | undefined = owner
    ? { owner: { ...(owner.connectionId ? { connectionId: owner.connectionId } : {}), profile: owner.profile } }
    : undefined
  const [dir] = await openProjectFolderPicker(false, scope)

  return dir || null
}

// Multi-select variant for the project dialog: one pick can carry several
// folders (#68741), matching what the native dialog's multiSelections allows.
export async function pickProjectFolders(): Promise<string[]> {
  return openProjectFolderPicker(true)
}
