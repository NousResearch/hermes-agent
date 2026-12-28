import fs from 'node:fs'
import path from 'node:path'

import type { OpenDialogOptions, OpenDialogReturnValue } from 'electron'

type DialogProperty = NonNullable<OpenDialogOptions['properties']>[number]

interface SelectPathsDeps {
  showOpenDialog: (options: OpenDialogOptions) => Promise<OpenDialogReturnValue>
  statePath: string
}

// `hermes:selectPaths` → `dialog.showOpenDialog` properties. Directory pickers
// carry `createDirectory` so macOS shows New Folder: a new project needs a
// folder, and the picker is where the user expects to make one.
export function selectPathsDialogProperties(options: { directories?: boolean; multiple?: boolean } = {}) {
  const properties: DialogProperty[] = options.directories ? ['openDirectory', 'createDirectory'] : ['openFile']

  if (options.multiple !== false) {
    properties.push('multiSelections')
  }

  return properties
}

/** Show an open dialog. A picker named by `rememberAs` opens in the folder it was last picked from (#92925),
 *  or at `defaultPath` until there is one and whenever that folder is gone. */
export async function selectPaths(
  { rememberAs, ...options }: OpenDialogOptions & { rememberAs?: string },
  { showOpenDialog, statePath }: SelectPathsDeps
): Promise<string[]> {
  // {} before the first pick, or when the file is unreadable
  const folders: Record<string, string> = await fs.promises
    .readFile(statePath, 'utf8')
    .then(JSON.parse)
    .catch(() => ({}))

  const last = rememberAs && folders[rememberAs]
  // async, so a folder on an offline network share can't freeze the app
  const lastExists = last && (await fs.promises.stat(last).catch(() => null))
  const { filePaths } = await showOpenDialog(lastExists ? { ...options, defaultPath: last } : options)

  if (rememberAs && filePaths.length) {
    folders[rememberAs] = path.dirname(filePaths[0])
    // the pick stands even if it can't be remembered
    await fs.promises.writeFile(statePath, JSON.stringify(folders)).catch(() => undefined)
  }

  return filePaths
}
