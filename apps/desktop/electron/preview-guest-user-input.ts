// Tells the host that the page got real input (a click or a key), so the
// Browser can keep the user's own navigations apart from the agent's. Carries
// no detail: neither the key nor the target leaves the page.
//
// Mirrored by `USER_INPUT_CHANNEL` in src/app/chat/right-rail/preview-visits.ts:
// the renderer tsconfig cannot import from electron/.
export const GUEST_USER_INPUT_CHANNEL = 'preview-user-input'

export interface GuestUserInputHost {
  addEventListener(
    type: 'click' | 'keydown',
    listener: (event: { isTrusted?: boolean }) => void,
    capture?: boolean
  ): void
  sendToHost(channel: string): void
}

export function installGuestUserInput(host: GuestUserInputHost): void {
  const report = (event: { isTrusted?: boolean }) => {
    if (event.isTrusted === true) {
      host.sendToHost(GUEST_USER_INPUT_CHANNEL)
    }
  }

  host.addEventListener('click', report, true)
  host.addEventListener('keydown', report, true)
}
