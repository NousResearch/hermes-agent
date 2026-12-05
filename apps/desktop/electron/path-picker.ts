import { opendir } from 'node:fs/promises'

interface PickerStartPathOptions {
  defaultPath?: unknown
  fallbackToDownloads?: unknown
}

export async function resolvePickerStartPath(
  options: PickerStartPathOptions,
  downloadsPath: () => string
): Promise<string | undefined> {
  if (typeof options.defaultPath === 'string' && options.defaultPath.trim() !== '') {
    return options.defaultPath
  }

  if (options.fallbackToDownloads !== true) {
    return undefined
  }

  try {
    const downloads = downloadsPath()

    if (downloads) {
      const directory = await opendir(downloads)
      await directory.close()

      return downloads
    }
  } catch {
    return undefined
  }

  return undefined
}
