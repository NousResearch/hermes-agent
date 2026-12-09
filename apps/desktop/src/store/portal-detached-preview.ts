/**
 * Whether previews (documents, URLs, artifacts) open in their own resizable pane
 * beside the chat in the Portal redesign instead of docking inside the shared
 * right side panel alongside Overview and Files.
 */

import { persistentAtom } from '@/lib/persisted'

export const $portalDetachedPreview = persistentAtom<boolean>('hermes.desktop.portalDetachedPreview.v1', false, {
  decode: raw => raw === 'true',
  encode: value => (value ? 'true' : null)
})

export function setPortalDetachedPreview(enabled: boolean): void {
  $portalDetachedPreview.set(enabled)
}
