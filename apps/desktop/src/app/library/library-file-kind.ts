import { isArtifactFilePath, isMarkdownDocumentPath, mediaKind } from '@/lib/media'
import { fileExtension, LANGUAGE_BY_EXT } from '@/lib/preview-file-target'

import type { ArtifactRecord } from '../artifacts/artifact-utils'

export type FilePreviewKind = 'audio' | 'html' | 'markdown' | 'pdf' | 'table' | 'text' | 'video'

const KIND_BY_EXT: Record<string, FilePreviewKind> = {
  '.cfg': 'text',
  '.csv': 'table',
  '.htm': 'html',
  '.html': 'html',
  '.ini': 'text',
  '.pdf': 'pdf',
  '.tsv': 'table'
}

/** How the Library shows a file itself; null for one it hands to its app (Word, archives, unknown). */
export function filePreviewKind(item: ArtifactRecord): FilePreviewKind | null {
  if (item.kind === 'image') {
    return null
  }

  if (isMarkdownDocumentPath(item.value)) {
    return 'markdown'
  }

  if (!isArtifactFilePath(item.value)) {
    return null
  }

  const media = mediaKind(item.value)

  if (media === 'audio' || media === 'video') {
    return media
  }

  const ext = fileExtension(item.value)

  return KIND_BY_EXT[ext] ?? (Object.hasOwn(LANGUAGE_BY_EXT, ext) ? 'text' : null)
}

/** The kinds that read as a document and as the text it is made of. */
export const hasSourceView = (kind: FilePreviewKind | null) =>
  kind === 'markdown' || kind === 'html' || kind === 'table'
