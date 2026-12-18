import path from 'node:path'

import type { BrowserWindow, Dialog, IpcMain, OpenDialogOptions } from 'electron'

type DialogProperty = NonNullable<OpenDialogOptions['properties']>[number]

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

interface SelectPathsIpcDeps {
  /** A cwd the backend reported, in a form this host's native dialog can open (WSL bridge on Windows). */
  bridgeDefaultPath: (defaultPath: string, profile?: string) => string | undefined
  dialog: Pick<Dialog, 'showOpenDialog'>
  ipcMain: Pick<IpcMain, 'handle'>
  window: () => BrowserWindow | null
}

export function registerSelectPathsIpc({ bridgeDefaultPath, dialog, ipcMain, window }: SelectPathsIpcDeps) {
  ipcMain.handle('hermes:selectPaths', async (_event, options: any = {}) => {
    const properties = selectPathsDialogProperties(options || {})

    let resolvedDefaultPath

    if (options?.defaultPath) {
      try {
        // On a Windows host with a WSL backend the cwd may be a POSIX/WSL path;
        // bridge it to a UNC/drive form the native dialog can actually open.
        const bridged = bridgeDefaultPath(String(options.defaultPath), options?.profile)

        resolvedDefaultPath = bridged ? path.resolve(bridged) : undefined
      } catch {
        resolvedDefaultPath = undefined
      }
    }

    const openOpts = {
      title: options?.title || 'Add context',
      defaultPath: resolvedDefaultPath,
      properties: properties as any,
      filters: Array.isArray(options?.filters) ? options.filters : undefined
    }
    const parent = window()
    const result = await (parent ? dialog.showOpenDialog(parent, openOpts) : dialog.showOpenDialog(openOpts))

    if (result.canceled) {
      return []
    }

    return result.filePaths
  })
}
