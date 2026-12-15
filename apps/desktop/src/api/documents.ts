import { capabilityScoped, type ProfileScope } from './client'

/**
 * Text rendered out of a binary document (Office / OpenDocument / EPUB / RTF).
 *
 * The preview rail cannot show these bytes directly — `previewKind` types them
 * `document` precisely because the body is a zip/OPC package. The backend
 * already owns a document-to-text extractor (`tools/read_extract.py`, shared
 * with `read_file`), so the rail asks for that rendering instead of pulling a
 * rendering library into the desktop bundle.
 */
export interface DocumentExtractResult {
  name: string
  path: string
  size: number
  mime_type: string
  /** Lowercased extension without the dot, e.g. `docx`. */
  format: string
  /** Extracted body as markdown: heading levels and tables survive. */
  markdown: string
  /** Length of the full extraction, before any truncation. */
  chars: number
  /** True when the backend capped the body at `maxChars`. */
  truncated: boolean
}

/**
 * Render a document to markdown for the preview rail.
 *
 * Throws on 415 (a format this build cannot extract — `anydoc` missing) and on
 * 422 (a corrupt/unreadable package), so the caller can fall back to the
 * download card instead of showing an empty pane.
 */
export function extractDocument(
  filePath: string,
  options: { maxChars?: number; profile?: ProfileScope } = {}
): Promise<DocumentExtractResult> {
  const query = new URLSearchParams({ path: filePath })

  if (options.maxChars !== undefined) {
    query.set('max_chars', String(options.maxChars))
  }

  return window.hermesDesktop.api<DocumentExtractResult>({
    ...capabilityScoped(options.profile),
    body: {},
    method: 'POST',
    path: `/api/files/extract?${query.toString()}`
  })
}
