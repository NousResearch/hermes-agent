import { hostHas } from '@/lib/host-capabilities'

/**
 * Whether This device would need the installer, resolved without starting it.
 * A missing bridge fails closed: neither a click nor the gateway keeper may
 * reach runBootstrap unseen. A browser tab's `local` is the gateway serving
 * it, which is running by definition, never an install on this computer.
 */
export async function localBootstrapNeeded(): Promise<boolean> {
  if (hostHas('servingOriginConnection')) {
    return false
  }

  const probe = window.hermesDesktop?.probeLocalBackend

  if (!probe) {
    return true
  }

  return (await probe()).bootstrapNeeded === true
}
