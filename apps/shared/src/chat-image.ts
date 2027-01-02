// The image upload handler also accepts HEIC, HEIF and AVIF for conversion to PNG.
export const CHAT_IMAGE_MIME_BY_EXTENSION: Readonly<Record<string, string>> = {
  '.avif': 'image/avif',
  '.bmp': 'image/bmp',
  '.gif': 'image/gif',
  '.heic': 'image/heic',
  '.heif': 'image/heif',
  '.jpeg': 'image/jpeg',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp'
}

export const CHAT_IMAGE_EXTENSION_BY_MIME: Readonly<Record<string, string>> = Object.fromEntries(
  Object.entries(CHAT_IMAGE_MIME_BY_EXTENSION).map(([extension, mime]) => [mime, extension])
)
