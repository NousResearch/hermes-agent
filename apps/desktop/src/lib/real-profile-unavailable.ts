import type { StatusResponse } from '@/types/hermes'

/** The reason shown with a disabled real-profile switch: a default browser that was never launched
 *  only needs opening once; anything else (no supported default Chromium) cannot be fixed from here. */
export function realProfileUnavailableText(
  copy: { unavailable: string; unavailableNoProfile: string },
  blocker: StatusResponse['real_browser_profile_blocker']
): string {
  return blocker === 'no_profile' ? copy.unavailableNoProfile : copy.unavailable
}
