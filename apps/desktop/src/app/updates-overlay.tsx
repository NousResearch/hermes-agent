import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  preventCloseButtonAutoFocus
} from '@/components/ui/dialog'
import { ErrorState } from '@/components/ui/error-state'
import { Loader } from '@/components/ui/loader'
import { Progress } from '@/components/ui/progress'
import type {
  DesktopUpdateStage,
  DesktopUpdateStatus,
  DesktopVersionInfo,
  UpdaterMechanismClient
} from '@/global'
import { useI18n } from '@/i18n'
import { writeClipboardText } from '@/lib/clipboard'
import { AlertCircle, Check, Copy, Terminal } from '@/lib/icons'
import type { UpdateTarget } from '@/lib/update-copy'
import { cn } from '@/lib/utils'
import { $backendUpdateWait, refreshBackendUpdatePreflight } from '@/store/backend-update-wait'
import { usePortalShell } from '@/store/shell-variant'
import {
  $backendUpdateApply,
  $backendUpdateChecking,
  $backendUpdateStatus,
  $desktopVersion,
  $updateApply,
  $updateChecking,
  $updateOverlayOpen,
  $updateOverlayTarget,
  $updateRunningWork,
  $updateStatus,
  applyBackendUpdate,
  applyUpdates,
  cancelBackendUpdate,
  checkBackendUpdates,
  checkUpdates,
  dismissDiscontinuedNotice,
  forceBackendUpdate,
  resetUpdateApplyState,
  setUpdateOverlayOpen,
  type UpdateApplyState
} from '@/store/updates'
import type { UpdateActiveWorkUnit } from '@/types/hermes'

import { BackendUpdateWaitingView } from './backend-update-wait-panel'
import { DiscontinuedNotice } from './retirement-view'
import { UpdateErrorReport } from './update-error-report'
import { UpdatesOverlayIdleView } from './updates-overlay-idle'
import { PortalUpdateApplying, updatesDialogClass } from './updates-portal-views'

function overlayPhase(apply: UpdateApplyState): 'idle' | 'applying' | 'manual' | 'guiSkew' | 'error' {
  if (apply.stage === 'manual' || apply.stage === 'guiSkew') {
    return apply.stage
  }

  if (apply.applying || apply.stage === 'restart') {
    return 'applying'
  }

  return apply.stage === 'error' ? 'error' : 'idle'
}

function canResetApplyOnClose(next: boolean, phase: string, stage: DesktopUpdateStage): boolean {
  if (next || phase === 'applying') {
    return false
  }

  return stage === 'error' || stage === 'restart' || stage === 'manual' || stage === 'guiSkew'
}

function OverlayApplyingPhase({
  apply,
  backendWait,
  isBackend,
  onCancelWait,
  onClose,
  onForceInstall,
  statusMechanism
}: {
  apply: UpdateApplyState
  backendWait: ReturnType<typeof $backendUpdateWait.get>
  isBackend: boolean
  onCancelWait: () => void
  onClose: () => void
  onForceInstall: () => void
  statusMechanism?: UpdaterMechanismClient
}) {
  if (isBackend && backendWait.waitingForIdle) {
    return (
      <BackendUpdateWaitingView
        onCancel={onCancelWait}
        onContinueInBackground={onClose}
        onForce={onForceInstall}
        wait={backendWait}
      />
    )
  }

  return <ApplyingView apply={apply} isBackend={isBackend} statusMechanism={statusMechanism} />
}

interface OverlayBodyProps {
  apply: UpdateApplyState
  backendWait: ReturnType<typeof $backendUpdateWait.get>
  behind: number
  checking: boolean
  desktopVersion: DesktopVersionInfo | null
  isBackend: boolean
  onCancelWait: () => void
  onCheck: () => void
  onClose: () => void
  onForceInstall: () => void
  onInstall: () => void
  phase: ReturnType<typeof overlayPhase>
  status: DesktopUpdateStatus | null
  target: UpdateTarget
  updateAvailable: boolean
}

function OverlayBody({
  apply,
  backendWait,
  behind,
  checking,
  desktopVersion,
  isBackend,
  onCancelWait,
  onCheck,
  onClose,
  onForceInstall,
  onInstall,
  phase,
  status,
  target,
  updateAvailable
}: OverlayBodyProps) {
  if (phase === 'applying') {
    return (
      <OverlayApplyingPhase
        apply={apply}
        backendWait={backendWait}
        isBackend={isBackend}
        onCancelWait={onCancelWait}
        onClose={onClose}
        onForceInstall={onForceInstall}
        statusMechanism={status?.mechanism}
      />
    )
  }

  if (phase === 'manual') {
    // A packaged app updates through Windows, so a manual stage there is a refusal, not a terminal step.
    const refused = isBackend || (!apply.command && status?.mechanism === 'app-installer')

    return <ManualView command={apply.command ?? null} isBackend={refused} message={apply.message} onDone={onClose} />
  }

  if (phase === 'guiSkew') {
    return <GuiSkewView message={apply.message} onDone={onClose} />
  }

  if (phase === 'error') {
    return (
      <ErrorView
        // One report per failure: switching target remounts the box.
        key={target}
        log={apply.log.map(entry => entry.message)}
        message={apply.message}
        onDismiss={onClose}
        onRetry={onInstall}
      />
    )
  }

  if (!isBackend && status?.retirement?.state === 'discontinued') {
    return (
      <DiscontinuedNotice
        onDismiss={() => {
          dismissDiscontinuedNotice(status.retirement!)
          onClose()
        }}
        retirement={status.retirement}
      />
    )
  }

  if (!isBackend && status?.retirement) {
    return null
  }

  return (
    <UpdatesOverlayIdleView
      backendWait={backendWait}
      behind={behind}
      checking={checking}
      commits={status?.commits ?? []}
      onForceInstall={onForceInstall}
      onInstall={onInstall}
      onLater={onClose}
      onRetryCheck={onCheck}
      status={status}
      target={target}
      updateAvailable={updateAvailable}
      version={desktopVersion}
    />
  )
}

/** An install that stopped for running work has an update to offer, whatever a later check answered. */
function withRunningWork(
  status: DesktopUpdateStatus | null,
  runningWork: readonly UpdateActiveWorkUnit[]
): DesktopUpdateStatus | null {
  return runningWork.length > 0
    ? { ...status, error: undefined, supported: true, updateAvailable: true }
    : status
}

export function UpdatesOverlay() {
  const open = useStore($updateOverlayOpen)
  const target = useStore($updateOverlayTarget)

  const clientStatus = useStore($updateStatus)
  const clientChecking = useStore($updateChecking)
  const clientApply = useStore($updateApply)
  const backendStatus = useStore($backendUpdateStatus)
  const backendChecking = useStore($backendUpdateChecking)
  const backendApply = useStore($backendUpdateApply)
  const backendWait = useStore($backendUpdateWait)
  const desktopVersion = useStore($desktopVersion)

  const isBackend = target === 'backend'
  const runningWork = useStore($updateRunningWork)
  const clientOffer = useMemo(() => withRunningWork(clientStatus, runningWork), [clientStatus, runningWork])
  const status = isBackend ? backendStatus : clientOffer
  const checking = isBackend ? backendChecking : clientChecking
  const apply = isBackend ? backendApply : clientApply
  const check = isBackend ? checkBackendUpdates : checkUpdates

  useEffect(() => {
    if (open && !status && !checking) {
      void check()
    }
  }, [check, checking, open, status])

  const behind = status?.behind ?? 0
  const updateAvailable = status?.updateAvailable || behind > 0

  const phase = overlayPhase(apply)
  const portal = usePortalShell()

  useEffect(() => {
    if (open && isBackend && phase === 'idle' && !$backendUpdateWait.get().preflightLoading) {
      void refreshBackendUpdatePreflight()
    }
  }, [isBackend, open, phase])

  useEffect(() => (open ? () => $updateRunningWork.set([]) : undefined), [open])

  const canCloseApplying = isBackend
  const dialogClassName = updatesDialogClass(portal, phase, status, updateAvailable, isBackend)

  const handleClose = (next: boolean) => {
    if (phase === 'applying' && !canCloseApplying) {
      return
    }

    setUpdateOverlayOpen(next)

    if (canResetApplyOnClose(next, phase, apply.stage)) {
      resetUpdateApplyState(target)
    }
  }

  const handleInstall = (event?: { detail?: number }) => {
    // The pinned button stays under the pointer when the running work appears, so the second click
    // of a double-click would confirm work nobody has read about yet.
    if (!isBackend && runningWork.length > 0 && (event?.detail ?? 0) > 1) {
      return
    }

    if (isBackend) {
      void applyBackendUpdate({
        owner: backendWait.preflightOwner ?? undefined,
        ownerMode: backendWait.preflightOwnerMode
      })

      return
    }

    void applyUpdates(runningWork.length > 0 ? { confirmActiveWork: true } : {})
  }

  const handleForceInstall = () => {
    if (!isBackend) {
      void applyUpdates({ confirmActiveWork: true, stopActiveWork: true })

      return
    }

    void forceBackendUpdate()
  }

  const handleCancelWait = () => {
    void cancelBackendUpdate()
  }

  return (
    <Dialog onOpenChange={handleClose} open={open}>
      {/* This dialog has no inputs, so Radix's default autofocus would land on
          the close button and trigger its tooltip immediately on open. */}
      <DialogContent
        // Never `overflow-hidden`: every view can outgrow a short or zoomed window, and the
        // body's own scroll is then the only way to its end. The scroll padding is the height of
        // the pitch's pinned actions, so what focus or a script scrolls to stops above them.
        bodyClassName="gap-0 p-0 scroll-pb-28"
        className={dialogClassName}
        onOpenAutoFocus={preventCloseButtonAutoFocus}
        showCloseButton={phase !== 'applying' || canCloseApplying}
      >
        <OverlayBody
          apply={apply}
          backendWait={backendWait}
          behind={behind}
          checking={checking}
          desktopVersion={desktopVersion}
          isBackend={isBackend}
          onCancelWait={handleCancelWait}
          onCheck={() => void check()}
          onClose={() => handleClose(false)}
          onForceInstall={handleForceInstall}
          onInstall={handleInstall}
          phase={phase}
          status={status}
          target={target}
          updateAvailable={updateAvailable}
        />
      </DialogContent>
    </Dialog>
  )
}

function ManualView({
  command,
  isBackend,
  message,
  onDone
}: {
  command: string | null
  isBackend: boolean
  message?: string
  onDone: () => void
}) {
  const { t } = useI18n()
  const u = t.updates
  const [copied, setCopied] = useState(false)
  const guidance: string | undefined = message && message !== command ? message : undefined

  const handleCopy = () => {
    if (!command) {
      return
    }

    void writeClipboardText(command).then(() => {
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1800)
    })
  }

  // No command (e.g. the Linux sandbox-blocked relaunch): render the explanatory
  // message + a Done button, not a copy-a-command box.
  if (!command) {
    return (
      <div className="grid gap-5 px-6 pb-6 pt-7 pr-8">
        <div className="flex flex-col items-center gap-3 text-center">
          <Terminal className="size-8 text-primary" />

          <DialogTitle className="text-center text-xl">
            {isBackend ? u.manualUnavailableTitle : u.manualTitle}
          </DialogTitle>
          <DialogDescription className="text-center text-sm">{message || u.manualPickedUp}</DialogDescription>
        </div>

        <Button className="font-semibold" onClick={onDone} size="lg" variant="secondary">
          {u.done}
        </Button>
      </div>
    )
  }

  return (
    <div className="grid gap-5 px-6 pb-6 pt-7 pr-8">
      <div className="flex flex-col items-center gap-3 text-center">
        <Terminal className="size-8 text-primary" />

        <DialogTitle className="text-center text-xl">{u.manualTitle}</DialogTitle>
        <DialogDescription className="text-center text-sm">
          {guidance ?? (isBackend ? u.manualBodyBackend : u.manualBody)}
        </DialogDescription>
      </div>

      <button
        className={cn(
          'group flex w-full items-center justify-between gap-3 rounded-md border px-4 py-3 text-left transition-colors',
          copied ? 'border-primary/50' : 'border-(--stroke-nous) hover:border-(--ui-stroke-secondary)'
        )}
        onClick={handleCopy}
        type="button"
      >
        <code className="min-w-0 flex-1 truncate select-all font-mono text-sm text-foreground">
          <span className="select-none text-muted-foreground">$ </span>
          {command}
        </code>
        <span
          className={cn(
            'flex shrink-0 items-center gap-1 text-xs font-medium transition-colors',
            copied ? 'text-primary' : 'text-muted-foreground group-hover:text-foreground'
          )}
        >
          {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
          {copied ? u.copied : u.copy}
        </span>
      </button>

      {!guidance && (
        <p className="text-center text-xs text-muted-foreground">
          {isBackend ? u.manualPickedUpBackend : u.manualPickedUp}
        </p>
      )}

      <Button className="font-semibold" onClick={onDone} size="lg" variant="secondary">
        {u.done}
      </Button>
    </div>
  )
}

// Linux GUI/backend skew (#45205): backend updated, but the running desktop app
// package (AppImage/.deb/.rpm) was NOT changed. Closeable terminal state that
// tells the user to update/reinstall the desktop app — never claims the GUI was
// updated.
function GuiSkewView({ message, onDone }: { message?: string; onDone: () => void }) {
  const { t } = useI18n()
  const u = t.updates

  return (
    <div className="grid gap-5 px-6 pb-6 pt-7 pr-8">
      <div className="flex flex-col items-center gap-3 text-center">
        <AlertCircle className="size-8 text-ds-warning" />

        <DialogTitle className="text-center text-xl">{u.guiSkewTitle}</DialogTitle>
        <DialogDescription className="max-w-prose text-center text-sm leading-5 text-muted-foreground">
          {message || u.guiSkewBody}
        </DialogDescription>
      </div>

      <Button className="font-semibold" onClick={onDone} size="lg" variant="secondary">
        {u.done}
      </Button>
    </div>
  )
}

function ApplyingView({
  apply,
  isBackend,
  statusMechanism
}: {
  apply: UpdateApplyState
  isBackend: boolean
  statusMechanism?: UpdaterMechanismClient
}) {
  const { t } = useI18n()
  const u = t.updates
  const portal = usePortalShell()
  const label = u.stages[apply.stage as DesktopUpdateStage] ?? u.stages.idle
  const isWindowsPackage = statusMechanism === 'app-installer' || statusMechanism === 'microsoft-store'

  const body = isWindowsPackage ? u.applyingBodyAppInstaller : isBackend ? u.applyingBodyBackend : u.applyingBody

  const currentMessage = apply.message.trim()
  const recentLog = apply.log.slice(-4)

  const percent =
    typeof apply.percent === 'number' && Number.isFinite(apply.percent)
      ? Math.max(2, Math.min(100, Math.round(apply.percent)))
      : null

  if (portal) {
    return <PortalUpdateApplying apply={apply} body={body} closeNote={u.applyingClose} label={u.stages.update} />
  }

  return (
    <div className="grid gap-5 px-6 pb-6 pt-7">
      <div className="flex flex-col items-center gap-3 text-center">
        <Loader className="size-16" label={label} type="lemniscate-bloom" />

        <DialogTitle className="text-center text-xl">{label}</DialogTitle>
        <DialogDescription className="text-center text-sm">{body}</DialogDescription>

        {currentMessage ? (
          <p className="max-w-lg break-words text-center text-xs leading-5 text-muted-foreground">{currentMessage}</p>
        ) : null}
      </div>

      <Progress
        aria-label={label}
        indeterminate={percent === null}
        size="lg"
        value={percent === null ? 0 : percent / 100}
      />

      {recentLog.length > 1 ? (
        <div className="max-h-24 overflow-hidden rounded-md border border-border/70 bg-muted/35 px-3 py-2 text-left font-mono text-[11px] leading-4 text-muted-foreground">
          {recentLog.map((entry, index) => (
            <div className="truncate" key={`${entry.at}-${index}`}>
              {entry.message}
            </div>
          ))}
        </div>
      ) : null}

      <p className="text-center text-xs text-muted-foreground">{u.applyingClose}</p>
    </div>
  )
}

function ErrorView({
  log,
  message,
  onDismiss,
  onRetry
}: {
  log: readonly string[]
  message: string
  onDismiss: () => void
  onRetry: () => void
}) {
  const { t } = useI18n()
  const u = t.updates

  return (
    <ErrorState
      className="px-6 pb-6 pt-7 pr-8"
      description={
        <DialogDescription className="max-w-prose text-center text-sm leading-5 text-muted-foreground">
          {message || u.errorBody}
        </DialogDescription>
      }
      title={<DialogTitle className="text-center text-xl font-semibold tracking-tight">{u.errorTitle}</DialogTitle>}
    >
      <div className="flex flex-wrap items-center justify-end gap-2">
        <Button onClick={onDismiss} variant="text">
          {u.notNow}
        </Button>
        <Button className="font-semibold" onClick={onRetry} size="lg">
          {u.tryAgain}
        </Button>
      </div>
      <UpdateErrorReport log={log} message={message || u.errorBody} />
    </ErrorState>
  )
}
