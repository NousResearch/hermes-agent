import fs from 'node:fs/promises'

import { errorCode, errorMessage, isMissingFileError, missingFileResult, resolveReadableFileForIpc } from './hardening'

// Unlike text previews, plugin loads must either get the full file or fail.
const PLUGIN_SOURCE_MAX_BYTES = 16 * 1024 * 1024

export async function readPluginSourceForIpc(filePath: unknown) {
  try {
    const { resolvedPath, stat } = await resolveReadableFileForIpc(filePath, {
      maxBytes: PLUGIN_SOURCE_MAX_BYTES,
      purpose: 'Plugin source'
    })

    return {
      byteSize: stat.size,
      path: resolvedPath,
      text: await fs.readFile(resolvedPath, 'utf8'),
      truncated: false
    }
  } catch (error) {
    if (isMissingFileError(error)) {
      return missingFileResult(filePath, error)
    }

    if (errorCode(error) === 'EFBIG') {
      return { ok: false as const, error: 'EFBIG', message: errorMessage(error), path: String(filePath ?? '') }
    }

    throw error
  }
}
