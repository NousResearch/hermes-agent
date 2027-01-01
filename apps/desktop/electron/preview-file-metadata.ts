import fs from 'node:fs'

import { looksBinary } from './looks-binary'

export const TEXT_PREVIEW_MAX_BYTES = 8 * 1024 * 1024

const SAMPLE_BYTES = 4096

/** Size and text-or-binary of a file about to be previewed, read without blocking the main process.
 *  Best effort: a file that cannot be read reports nothing here, and the read handlers say why later. */
export async function previewFileMetadata(filePath: string, mimeType: string, metadataOnly: boolean) {
  let byteSize = 0
  let binary = false

  try {
    byteSize = (await fs.promises.stat(filePath)).size

    if (!metadataOnly && !mimeType.startsWith('image/')) {
      const handle = await fs.promises.open(filePath, 'r')

      try {
        const sample = Buffer.alloc(Math.min(byteSize, SAMPLE_BYTES))
        const { bytesRead } = await handle.read(sample, 0, sample.length, 0)
        binary = looksBinary(sample.subarray(0, bytesRead))
      } finally {
        await handle.close()
      }
    }
  } catch {
    // Reported as an empty text file.
  }

  return { binary, byteSize, large: byteSize > TEXT_PREVIEW_MAX_BYTES }
}
