// Where a real alert would land, explained after a test notification. Desktop is what this
// window can prove (the OS took the test, and whether real alerts are on); the phone is never
// proven here: a phone notification plugin decides, and Hermes holds no pairing or delivery
// record. So the phone side only ever says what this computer reports, or that it is unknown.

import { PRESENCE_ACTIVE_SECONDS } from '@/store/presence'

export type PresenceSnapshot =
  | { kind: 'disconnected' }
  | { kind: 'unsupported' }
  | { idleSeconds: null | number; kind: 'watching' }

export interface AlertRouteInputs {
  /** The master "Desktop alerts" switch. */
  alertsOn: boolean
  /** The OS accepted the test notification. */
  shown: boolean
  presence: PresenceSnapshot
}

/** `shown`: the test appeared and real alerts are on. `shownButOff`: the test appeared, but
 *  real alerts are switched off so none will. `notShown`: this system refused the test. */
export type DesktopRoute = 'notShown' | 'shown' | 'shownButOff'

/** `held`: you are active here, so a plugin that follows activity holds its phone alert.
 *  `mayAlert`: you look away from this computer. `notReported`: this window tells Hermes
 *  nothing now. Every case is unconfirmed: none says the phone received or showed anything. */
export type PhoneRoute = 'held' | 'mayAlert' | 'notReported'

export interface AlertRoute {
  desktop: DesktopRoute
  phone: PhoneRoute
}

export function alertRoute({ alertsOn, presence, shown }: AlertRouteInputs): AlertRoute {
  const desktop: DesktopRoute = !shown ? 'notShown' : alertsOn ? 'shown' : 'shownButOff'

  if (presence.kind !== 'watching' || presence.idleSeconds === null) {
    return { desktop, phone: 'notReported' }
  }

  const active = presence.idleSeconds < PRESENCE_ACTIVE_SECONDS

  return { desktop, phone: active ? 'held' : 'mayAlert' }
}
