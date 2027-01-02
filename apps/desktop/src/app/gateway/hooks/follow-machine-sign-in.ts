import { redialSignedIn } from '@/store/gateway'
import { machineLoginUse } from '@/store/gateway-live-secondaries'
import { machineSignedIn } from '@/store/machine-sign-in'

/** This window's own socket. */
interface PrimarySocket {
  /** The saved machine it serves. */
  connectionId: null | string | undefined
  isOpen: () => boolean
  redial: () => void
}

/**
 * A person's sign-in to a saved machine was confirmed, in this window or another: every chat this
 * window parked for the old one works again. A window whose login still works keeps that login, as
 * the new one may be another account.
 */
export async function followMachineSignIn(connectionId: string, primary: PrimarySocket): Promise<void> {
  const ownsMachine = primary.connectionId === connectionId
  const primaryDown = () => ownsMachine && !primary.isOpen()
  const use = machineLoginUse(connectionId)

  if (use === 'refused' || primaryDown() || (use === 'idle' && !ownsMachine)) {
    await window.hermesDesktop?.connections?.adoptSignIn?.(connectionId).catch(() => undefined)

    if (primaryDown()) {
      primary.redial()
    }

    redialSignedIn(connectionId)
  }

  machineSignedIn(connectionId)
}
