/** Image formats the browser composer can attach as an image chip. Shared by the composer's
 *  chip decision and the browser staging bridge so the two never drift. */

// Formats accepted by POST /api/chat/image-upload (_CHAT_IMAGE_ALLOWED_EXTENSIONS in
// hermes_cli/web_routers/chat_image_decode.py). Promoting SVG/ICO/TIFF from a mixed file picker would
// fail on Send instead of attaching them as @file: references.
export const SENDABLE_IMAGE_EXTENSION_PATTERN = /\.(png|jpe?g|gif|webp|bmp)$/i

export function isSendableImagePath(filePath: string): boolean {
  return SENDABLE_IMAGE_EXTENSION_PATTERN.test(filePath)
}