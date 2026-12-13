import { isWindowsAbsolutePath } from '@/lib/path-compare'

const HTML_EXTENSIONS = new Set(['.htm', '.html'])
const IMAGE_EXTENSIONS = new Set(['.bmp', '.gif', '.jpeg', '.jpg', '.png', '.svg', '.webp'])
const PDF_EXTENSIONS = new Set(['.pdf'])

// Same set as PREVIEW_DOCUMENT_EXTENSIONS in electron/main.ts. Kept here so the
// renderer's own fallback classification (main process bridge absent, or a
// remote backend whose paths live elsewhere) types these as `document` too.
const DOCUMENT_EXTENSIONS = new Set([
  '.ipynb', '.docx', '.docm', '.xlsx', '.xlsm', '.xlsb', '.pptx', '.pptm', '.ppsx', '.ppsm',
  '.doc', '.ppt', '.pps', '.pot', '.xls', '.odt', '.ods', '.odp', '.rtf', '.epub'
])

const LANGUAGE_BY_EXT: Record<string, string> = {
  '.c': 'c',
  '.conf': 'ini',
  '.cpp': 'cpp',
  '.css': 'css',
  '.csv': 'csv',
  '.go': 'go',
  '.graphql': 'graphql',
  '.h': 'c',
  '.hpp': 'cpp',
  '.html': 'html',
  '.java': 'java',
  '.js': 'javascript',
  '.json': 'json',
  '.jsx': 'jsx',
  '.log': 'text',
  '.lua': 'lua',
  '.md': 'markdown',
  '.mjs': 'javascript',
  '.py': 'python',
  '.rb': 'ruby',
  '.rs': 'rust',
  '.sh': 'shell',
  '.sql': 'sql',
  '.svg': 'xml',
  '.toml': 'toml',
  '.ts': 'typescript',
  '.tsx': 'tsx',
  '.txt': 'text',
  '.xml': 'xml',
  '.yaml': 'yaml',
  '.yml': 'yaml',
  '.zsh': 'shell'
}

export function fileBasename(value: string): string {
  if (isWindowsAbsolutePath(value)) {
    return value.split(/[\\/]/).filter(Boolean).pop() || value
  }

  return value.split('/').filter(Boolean).pop() || value
}

export function fileExtension(value: string): string {
  // Only strip URL query/fragment delimiters on actual URLs; native filenames may contain `#` or `?`.
  const clean = /^(?:https?|file):/i.test(value) ? value.split(/[?#]/, 1)[0] || value : value
  const base = fileBasename(clean)
  const idx = base.lastIndexOf('.')

  return idx > 0 ? base.slice(idx).toLowerCase() : ''
}

/** True for the Office/OpenDocument/EPUB bodies the backend can extract to
 *  markdown. Extension-only on purpose: the rail must treat them as documents
 *  even when the file came from a remote backend that typed it `binary`. */
export function isDocumentFile(path: string): boolean {
  return DOCUMENT_EXTENSIONS.has(fileExtension(path))
}

export function classifyLocalPreviewFile(path: string): {
  label: string
  language: string
  previewKind: 'document' | 'html' | 'image' | 'pdf' | 'text'
} {
  const ext = fileExtension(path)
  const previewKind = HTML_EXTENSIONS.has(ext)
    ? 'html'
    : IMAGE_EXTENSIONS.has(ext)
      ? 'image'
      : PDF_EXTENSIONS.has(ext)
        ? 'pdf'
        : DOCUMENT_EXTENSIONS.has(ext)
          ? 'document'
          : 'text'

  return {
    label: fileBasename(path),
    language: LANGUAGE_BY_EXT[ext] || 'text',
    previewKind
  }
}

/** True when `candidatePath` is a descendant of `renamedDirPath` using the path
 *  syntax of `renamedDirPath` (so POSIX `/work/docs` never matches the sibling
 *  file `/work/docs\notes.txt`). */
export function isRenamedDescendantPath(candidatePath: string, renamedDirPath: string): boolean {
  if (isWindowsAbsolutePath(renamedDirPath)) {
    return candidatePath.startsWith(`${renamedDirPath}\\`) || candidatePath.startsWith(`${renamedDirPath}/`)
  }

  return candidatePath.startsWith(`${renamedDirPath}/`)
}
