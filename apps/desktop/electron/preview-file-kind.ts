/**
 * Which pane renderer a local file opens in, decided in the main process from
 * its extension, MIME type and a byte sniff.
 *
 * Office/ODF documents are ZIP containers: the byte sniffer sees binary, but
 * the renderer unpacks and renders them read-only. Their extension decides the
 * kind, and the binary/large walls (which exist for unreadable bytes) do not
 * apply. Legacy OLE files (.doc/.xls/.ppt) are listed too: they get a readable
 * "open it in its editor" card instead of the binary wall.
 */

const PREVIEW_HTML_EXTENSIONS = new Set(['.html', '.htm'])
const PREVIEW_PDF_EXTENSIONS = new Set(['.pdf'])
const PREVIEW_DOCUMENT_EXTENSIONS = new Set([
  '.doc',
  '.docm',
  '.docx',
  '.dot',
  '.dotm',
  '.dotx',
  '.odp',
  '.ods',
  '.odt',
  '.otp',
  '.ots',
  '.ott',
  '.pps',
  '.ppsm',
  '.ppsx',
  '.ppt',
  '.pptm',
  '.pptx',
  '.potm',
  '.potx',
  '.xls',
  '.xlsm',
  '.xlsx',
  '.xlt',
  '.xltm',
  '.xltx'
])

export type PreviewFileKind = 'binary' | 'document' | 'html' | 'image' | 'pdf' | 'text'

export function classifyPreviewFile(
  ext: string,
  mimeType: string,
  metadata: { binary: boolean; large: boolean }
): { binary: boolean; large: boolean; previewKind: PreviewFileKind } {
  if (PREVIEW_DOCUMENT_EXTENSIONS.has(ext)) {
    return { binary: false, large: false, previewKind: 'document' }
  }

  const previewKind: PreviewFileKind = PREVIEW_HTML_EXTENSIONS.has(ext)
    ? 'html'
    : mimeType.startsWith('image/')
      ? 'image'
      : PREVIEW_PDF_EXTENSIONS.has(ext) || mimeType === 'application/pdf'
        ? 'pdf'
        : metadata.binary
          ? 'binary'
          : 'text'

  return { binary: metadata.binary, large: metadata.large, previewKind }
}
