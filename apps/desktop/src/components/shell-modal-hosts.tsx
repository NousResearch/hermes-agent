import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'

import { ConfirmHost } from '@/components/confirm-host'
import { FirstRunRemoteSetup } from '@/components/remote-setup/first-run'

/**
 * The install gate's "Connect to existing" step. Shell-level state (like
 * confirm()'s question) because the sidebar's connection/profile pickers
 * unmount at the narrow breakpoint — a screen owned by the picker would vanish
 * mid-resize, right after the user chose it.
 */
export const $firstRunRemoteSetupOpen = atom(false)

export function FirstRunRemoteSetupHost() {
  const open = useStore($firstRunRemoteSetupOpen)

  if (!open) {
    return null
  }

  return <FirstRunRemoteSetup allowPortal onBack={() => $firstRunRemoteSetupOpen.set(false)} />
}

/** One mount point for the shell's modal hosts: confirm()'s question and the
 *  install gate's connect-to-existing step. Both must outlive the sidebar that
 *  raised them. */
export function ShellModalHosts() {
  return (
    <>
      <ConfirmHost />
      <FirstRunRemoteSetupHost />
    </>
  )
}
