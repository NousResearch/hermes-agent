import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { lazy, Suspense } from 'react'

import { ContextInspectHost } from '@/app/shell/context-inspect-dialog'
import { AppQuestionHost } from '@/components/app-question-host'
import { ConfirmHost } from '@/components/confirm-host'
import { FirstRunRemoteSetup } from '@/components/remote-setup/first-run'
import { $fileHistoryTarget } from '@/store/file-history'

// The file viewers behind it load on first use.
const FileHistoryDialog = lazy(() => import('@/components/file-history-dialog'))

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

function FileHistoryHost() {
  return useStore($fileHistoryTarget) ? (
    <Suspense>
      <FileHistoryDialog />
    </Suspense>
  ) : null
}

/** One mount point for the shell's modal hosts: confirm()'s question, the
 *  install gate's connect-to-existing step, a file's version history and the context
 *  popover's inspector. Each must outlive the surface that raised it. */
export function ShellModalHosts() {
  return (
    <>
      <ConfirmHost />
      <AppQuestionHost />
      <ContextInspectHost />
      <FirstRunRemoteSetupHost />
      <FileHistoryHost />
    </>
  )
}
