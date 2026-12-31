import type { RefObject } from 'react'

import type { OffscreenGuest } from './preview-guest-offscreen'
import { PreviewLeave, type PreviewLeaveQuestion } from './preview-leave'
import { PreviewPermission, usePreviewPermission } from './preview-permission'
import { PreviewSignIn, usePreviewSignIn } from './preview-sign-in'

/** Everything the page in `webviewRef` can ask the user for, one question at a time. The others wait. */
export function usePreviewPagePrompts(
  webviewRef: RefObject<null | OffscreenGuest>,
  tabId: string | undefined,
  leave: PreviewLeaveQuestion
) {
  const permission = usePreviewPermission(webviewRef, tabId)
  const signIn = usePreviewSignIn(webviewRef)
  const signInAsks = Boolean(signIn.open && !signIn.open.answered)

  // The user just did something and waits for it to happen. One the agent caused must not come up under a
  // password being typed.
  const leaveFirst = Boolean(leave.asked && !(leave.asked.byAgent && signInAsks))

  return {
    // What the browser bar shows of them. A Leave question is about the page really there.
    bar: { capture: permission, signInUrl: leaveFirst ? undefined : signIn.open?.request.address },
    leave,
    leaveFirst,
    permission,
    signIn,
    signInAsks
  }
}

/** The sign-in prompt lies on top: it may cover a page that is on its way out. */
export function PreviewPagePrompts({
  leave,
  leaveFirst,
  permission,
  signIn,
  signInAsks
}: ReturnType<typeof usePreviewPagePrompts>) {
  return (
    <>
      {!leaveFirst && !signInAsks && <PreviewPermission {...permission} />}
      {leaveFirst && <PreviewLeave {...leave} key={leave.asked?.question} />}
      <PreviewSignIn {...signIn} waits={leaveFirst} />
    </>
  )
}
