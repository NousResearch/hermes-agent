import path from 'node:path'

const MEDIA_MIME_TYPES: Record<string, string> = {
  '.avi': 'video/x-msvideo',
  '.bmp': 'image/bmp',
  '.flac': 'audio/flac',
  '.gif': 'image/gif',
  '.jpeg': 'image/jpeg',
  '.jpg': 'image/jpeg',
  '.m4a': 'audio/mp4',
  '.mid': 'audio/midi',
  '.midi': 'audio/midi',
  '.mkv': 'video/x-matroska',
  '.mov': 'video/quicktime',
  '.mp3': 'audio/mpeg',
  '.mp4': 'video/mp4',
  '.ogg': 'audio/ogg',
  '.opus': 'audio/ogg; codecs=opus',
  '.pdf': 'application/pdf',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.wav': 'audio/wav',
  '.webm': 'video/webm',
  '.webp': 'image/webp'
}

const PREVIEW_HTML_EXTENSIONS = new Set(['.html', '.htm'])
const PREVIEW_MIDI_EXTENSIONS = new Set(['.mid', '.midi'])
const PREVIEW_PDF_EXTENSIONS = new Set(['.pdf'])

export function mimeTypeForPath(filePath: string) {
  const ext = path.extname(filePath || '').toLowerCase()

  return MEDIA_MIME_TYPES[ext] || 'application/octet-stream'
}

export function previewFileKind(ext: string, mimeType: string, binary: boolean) {
  if (PREVIEW_HTML_EXTENSIONS.has(ext)) {
    return 'html'
  }

  if (mimeType.startsWith('image/')) {
    return 'image'
  }

  if (PREVIEW_PDF_EXTENSIONS.has(ext) || mimeType === 'application/pdf') {
    return 'pdf'
  }

  if (PREVIEW_MIDI_EXTENSIONS.has(ext) || mimeType === 'audio/midi' || mimeType === 'audio/x-midi') {
    return 'midi'
  }

  return binary ? 'binary' : 'text'
}
