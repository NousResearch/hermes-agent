import { isWindowsAbsolutePath } from '@/lib/path-compare'

const HTML_EXTENSIONS = new Set(['.htm', '.html'])
const IMAGE_EXTENSIONS = new Set(['.bmp', '.gif', '.jpeg', '.jpg', '.png', '.svg', '.webp'])
const PDF_EXTENSIONS = new Set(['.pdf'])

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
  const clean = value.split(/[?#]/, 1)[0] || value
  const base = fileBasename(clean)
  const idx = base.lastIndexOf('.')

  return idx > 0 ? base.slice(idx).toLowerCase() : ''
}

export function pathToFileUrl(path: string): string {
  if (/^(?:blob:|data:|https?:)/i.test(path)) {
    return path
  }

  const isWindowsUnc = path.startsWith('\\\\')
  const normalized = isWindowsUnc || /^[a-z]:[\\/]/i.test(path) ? path.replace(/\\/g, '/') : path

  const encoded = normalized
    .split('/')
    .map(part => encodeURIComponent(part))
    .join('/')

  if (isWindowsUnc) {
    return `file://${encoded.slice(2)}`
  }

  return `file://${encoded.startsWith('/') ? encoded : `/${encoded}`}`
}

export function classifyLocalPreviewFile(path: string): {
  label: string
  language: string
  previewKind: 'html' | 'image' | 'pdf' | 'text'
} {
  const ext = fileExtension(path)
  const previewKind = HTML_EXTENSIONS.has(ext)
    ? 'html'
    : IMAGE_EXTENSIONS.has(ext)
      ? 'image'
      : PDF_EXTENSIONS.has(ext)
        ? 'pdf'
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
