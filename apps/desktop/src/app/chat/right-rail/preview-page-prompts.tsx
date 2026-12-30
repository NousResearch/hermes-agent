import type { RefObject } from 'react'

import type { OffscreenGuest } from './preview-guest-offscreen'
import { PreviewPermission, usePreviewPermission } from './preview-permission'
import { PreviewSignIn, usePreviewSignIn } from './preview-sign-in'

/** Everything the page in `webviewRef` can ask the user for. */
export function usePreviewPagePrompts(webviewRef: RefObject<null | OffscreenGuest>, tabId?: string) {
  return { permission: usePreviewPermission(webviewRef, tabId), signIn: usePreviewSignIn(webviewRef) }
}

/** The sign-in prompt lies on top: it may cover a page that is on its way out. */
export function PreviewPagePrompts({ permission, signIn }: ReturnType<typeof usePreviewPagePrompts>) {
  return (
    <>
      <PreviewPermission {...permission} />
      <PreviewSignIn {...signIn} />
    </>
  )
}
