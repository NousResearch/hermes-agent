import { comparisonPath, isWindowsAbsolutePath } from '@/lib/path-compare'
import { classifyLocalPreviewFile } from '@/lib/preview-file-target'
import { toolResultRecord, type ToolResultSource } from '@/lib/tool-result-metadata'

interface DocumentToolPart extends ToolResultSource {
  args?: { mode?: unknown; patch?: unknown; path?: unknown }
  isError?: boolean
  toolName?: string
  type?: string
}

export function documentPathKey(path: string): string {
  return isWindowsAbsolutePath(path) ? comparisonPath(path.replaceAll('\\', '/')) : path
}

function documentPath(value: unknown): value is string {
  if (typeof value !== 'string' || (!value.startsWith('/') && !isWindowsAbsolutePath(value))) {
    return false
  }

  const file = classifyLocalPreviewFile(value)
  return file.language === 'markdown' || file.previewKind === 'html'
}

function isFindAndReplace(args: DocumentToolPart['args']): boolean {
  // A V4A result's files_modified can include paths that were only checked
  // before applying the patch. Use args only to identify the single-file tool
  // shape, and always take the destination from the actual result.
  const hasPatchBody = typeof args?.patch === 'string' && Boolean(args.patch.trim())
  return Boolean(args?.path && (!hasPatchBody || args.mode === 'replace'))
}

function writtenDocument(raw: unknown): string | undefined {
  const part = raw as DocumentToolPart
  if (part?.type !== 'tool-call' || part.isError) {
    return
  }

  const result = toolResultRecord({ result: part.result })
  if (result.error || result.no_change === true || !documentPath(result.resolved_path)) {
    return
  }
  if (part.toolName === 'write_file' && typeof result.bytes_written === 'number') {
    return result.resolved_path
  }
  if (part.toolName === 'patch' && result.success === true && isFindAndReplace(part.args)) {
    return result.resolved_path
  }
}

const pathsByParts = new WeakMap<readonly unknown[], string[]>()

/** Tool results already belong to their transcript rows in both live and restored chats. */
export function writtenDocumentPaths(parts: readonly unknown[]): readonly string[] {
  const cached = pathsByParts.get(parts)
  if (cached) {
    return cached
  }

  const paths = parts.map(writtenDocument).filter(path => path !== undefined)
  pathsByParts.set(parts, paths)
  return paths
}
