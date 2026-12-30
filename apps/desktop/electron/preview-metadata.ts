import fs from 'node:fs'

import { looksBinary } from './looks-binary'

export interface PreviewMetadata {
  binary: boolean
  byteSize: number
  large: boolean
}

/** Best effort: the read handlers surface hard errors later. `sizeOnly` never opens the file. */
export async function previewFileMetadata(
  filePath: string,
  mimeType: string,
  sizeOnly: boolean,
  largeAboveBytes: number
): Promise<PreviewMetadata> {
  let byteSize = 0
  let binary = false

  try {
    byteSize = (await fs.promises.stat(filePath)).size

    if (!sizeOnly && !mimeType.startsWith('image/')) {
      const file = await fs.promises.open(filePath, 'r')

      try {
        const sample = Buffer.alloc(Math.min(byteSize, 4096))
        const { bytesRead } = await file.read(sample, 0, sample.length, 0)
        binary = looksBinary(sample.subarray(0, bytesRead))
      } finally {
        await file.close()
      }
    }
  } catch {
    // The defaults stand.
  }

  return { binary, byteSize, large: byteSize > largeAboveBytes }
}
