import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { SETTINGS_ROUTE } from '@/app/routes'
import { SETTING_IDS } from '@/app/settings/settings-manifest'
import { settingsSearchTargetQuery } from '@/app/settings/settings-search'
import { BrandMark } from '@/components/brand-mark'
import { SyncStatusCard } from '@/components/sync-status-card'
import { Button } from '@/components/ui/button'
import { CopyButton } from '@/components/ui/copy-button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  preventCloseButtonAutoFocus
} from '@/components/ui/dialog'
import { ErrorIcon, ErrorState } from '@/components/ui/error-state'
import { Loader } from '@/components/ui/loader'
import { Progress } from '@/components/ui/progress'
import { UpdateStatusCard, VersionHero } from '@/components/update-status'
import { VersionDetails } from '@/components/version-details'
import type {
  DesktopUpdateCommit,
  DesktopUpdateStage,
  DesktopUpdateStatus,
  DesktopVersionInfo,
  UpdaterMechanismClient
} from '@/global'
import { useI18n } from '@/i18n'
import { writeClipboardText } from '@/lib/clipboard'
import { buildCommitChangelog, type CommitGroup, formatFullChangelogText } from '@/lib/commit-changelog'
import { AlertCircle, Check, Copy, ExternalLink, Terminal } from '@/lib/icons'
import { resolveUpdateCopy, rollbackRelease, type UpdateTarget } from '@/lib/update-copy'
import { fetchUpdateNoteItems, updateNotesSource, updateNotesUrl, updateReleaseTag } from '@/lib/update-notes'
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
  $updateStatus,
  applyBackendUpdate,
  applyUpdates,
  cancelBackendUpdate,
  checkBackendUpdates,
  checkUpdates,
  dismissDiscontinuedNotice,
  forceBackendUpdate,
  resetUpdateApplyState,
  retryBackendUpdatePreflight,
  setUpdateOverlayOpen,
  sourceUpdateChannel,
  type UpdateApplyState
} from '@/store/updates'

import { BackendUpdatePreflightNotice, BackendUpdateWaitingView } from './backend-update-wait-panel'
import { DiscontinuedNotice } from './retirement-view'
import { UpdateErrorReport } from './update-error-report'
import { PortalUpdateApplying, PortalUpdatePitch, updatesDialogClass } from './updates-portal-views'

function totalItems(groups: readonly CommitGroup[]) {
  return groups.reduce((sum, g) => sum + g.items.length, 0)
}

/** Release notes (stable) or the latest merged PRs (main); undefined while loading. */
function useUpdateNotes(status: DesktopUpdateStatus | null, updateAvailable: boolean) {
  const enabled = Boolean(status?.supported && !status.error && updateAvailable)
  const source = status && enabled ? updateNotesSource(status) : null
  const [items, setItems] = useState<{ for: DesktopUpdateStatus; items: string[] } | null>(null)

  useEffect(() => {
    const notesSource = status && enabled ? updateNotesSource(status) : null

    if (!status || !notesSource) {
      return
    }

    let live = true

    void fetchUpdateNoteItems(notesSource, status).then(next => live && setItems({ for: status, items: next }))

    return () => {
      live = false
    }
  }, [enabled, status])

  return {
    items: items?.for === status ? items.items : undefined,
    kind: source?.kind,
    url: source && status ? updateNotesUrl(source, status) : null
  }
}

type UpdateNotesView = ReturnType<typeof useUpdateNotes>

/** The dialog's change list: fetched notes when they exist, else the commit changelog; plus the onward link. */
function UpdateChangeList({
  commitGroups,
  copyText,
  notes: fetched,
  rollback
}: {
  commitGroups: readonly CommitGroup[]
  copyText?: () => string
  notes: UpdateNotesView
  rollback: boolean
}) {
  const { t } = useI18n()
  const u = t.updates
  // A rollback brings no new changes; the "improvements" fallback would claim some.
  const notes = rollback ? null : fetched
  const pending = Boolean(notes?.url) && notes?.items === undefined

  const shown: readonly CommitGroup[] =
    rollback || pending
      ? []
      : notes?.items?.length
        ? [{ id: 'new', items: notes.items, label: u.changeLogNew }]
        : commitGroups

  return (
    <div className="grid gap-3">
      {pending && <Loader className="mx-auto size-5" label={u.checking} type="lemniscate-bloom" />}
      {shown.map((group, index) => (
        <div key={group.id}>
          <div className="flex items-center justify-between gap-2">
            <p className="text-[0.625rem] font-semibold text-muted-foreground">{group.label}</p>
            {index === 0 && copyText && (
              <CopyButton
                appearance="icon"
                buttonSize="icon-xs"
                className="-my-1 size-5 shrink-0 text-muted-foreground/70 hover:text-foreground"
                iconClassName="size-3"
                label={u.copyFullLog}
                side="left"
                text={copyText}
              />
            )}
          </div>
          <ul className="mt-1.5 grid gap-1.5 text-xs text-foreground">
            {group.items.map(item => (
              <li className="flex items-start gap-2" key={item}>
                <span aria-hidden className="mt-1.5 inline-block size-1 shrink-0 rounded-full bg-primary" />
                <span className="line-clamp-2 leading-snug" title={item}>
                  {item}
                </span>
              </li>
            ))}
          </ul>
        </div>
      ))}
      {notes?.url && (
        <a
          className="inline-flex items-center gap-1 text-xs text-primary underline-offset-2 hover:underline"
          href={notes.url}
          onClick={event => {
            event.preventDefault()
            void window.hermesDesktop?.openExternal?.(event.currentTarget.href)
          }}
          rel="noreferrer"
          target="_blank"
        >
          <ExternalLink className="size-3" />
          {notes.kind === 'release' ? u.releaseNotes : t.settings.about.channel.allChanges}
        </a>
      )}
    </div>
  )
}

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

function buildPreflightPitch(
  target: UpdateTarget,
  backendWait: ReturnType<typeof $backendUpdateWait.get>,
  onForceInstall: (() => void) | undefined,
  updateWhenIdleLabel: string
): { installDisabled: boolean; installLabelOverride?: string; notice: React.ReactNode } {
  const hasError = Boolean(backendWait.preflightError)
  const installDisabled = target === 'backend' && (backendWait.preflightLoading || hasError)

  if (target !== 'backend' || (!hasError && backendWait.preflightWork.length === 0) || !onForceInstall) {
    return { installDisabled, notice: null }
  }

  return {
    installDisabled,
    installLabelOverride: hasError ? undefined : updateWhenIdleLabel,
    notice: (
      <BackendUpdatePreflightNotice
        error={backendWait.preflightError}
        forcing={backendWait.forcing}
        items={backendWait.preflightWork}
        onForceUpdate={onForceInstall}
        onRetry={retryBackendUpdatePreflight}
        owner={backendWait.preflightOwner}
        ownerMode={backendWait.preflightOwnerMode}
      />
    )
  }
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
    return <ManualView command={apply.command ?? null} isBackend={isBackend} message={apply.message} onDone={onClose} />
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
    <IdleView
      backendWait={backendWait}
      behind={behind}
      checking={checking}
      commits={status?.commits ?? []}
      onForceInstall={isBackend ? onForceInstall : undefined}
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
  const status = isBackend ? backendStatus : clientStatus
  const checking = isBackend ? backendChecking : clientChecking
  const apply = isBackend ? backendApply : clientApply
  const check = isBackend ? checkBackendUpdates : checkUpdates
  const install = isBackend ? applyBackendUpdate : applyUpdates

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

  const canCloseApplying = isBackend
  const dialogClassName = updatesDialogClass(portal, phase, status, updateAvailable, isBackend)

  const handleClose = (next: boolean) => {
    if (phase === 'applying' && !canCloseApplying) {
      return
    }

    setUpdateOverlayOpen(next)

    if (canResetApplyOnClose(next, phase, apply.stage)) {
      resetUpdateApplyState()
    }
  }

  const handleInstall = () => {
    if (isBackend) {
      void applyBackendUpdate({
        owner: backendWait.preflightOwner ?? undefined,
        ownerMode: backendWait.preflightOwnerMode
      })

      return
    }

    void install()
  }

  const handleForceInstall = () => {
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
        // The error box grows (output, inline report notice): let the body
        // scroll there so short windows still reach Upload.
        bodyClassName={cn('p-0 gap-0', phase !== 'error' && !isBackend && 'overflow-hidden')}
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

function idleInstallLabel(
  rollbackTag: null | string,
  readyToRestart: boolean,
  rollbackAction: (tag: string) => string,
  restartToUpdate: string,
  updateNow: string
): string {
  if (rollbackTag) {
    return rollbackAction(rollbackTag)
  }

  return readyToRestart ? restartToUpdate : updateNow
}

function BackendPreflightStatusFallback({
  backendWait,
  onForceInstall,
  onInstall,
  onLater,
  target
}: {
  backendWait: ReturnType<typeof $backendUpdateWait.get>
  onForceInstall?: () => void
  onInstall: () => void
  onLater: () => void
  target: UpdateTarget
}) {
  const { t } = useI18n()

  const hasError = Boolean(backendWait.preflightError)

  if (
    target !== 'backend' ||
    !backendWait.preflightInstallPending ||
    (!hasError && backendWait.preflightWork.length === 0) ||
    !onForceInstall
  ) {
    return null
  }

  return (
    <div className="grid gap-3">
      <BackendUpdatePreflightNotice
        error={backendWait.preflightError}
        forcing={backendWait.forcing}
        items={backendWait.preflightWork}
        onForceUpdate={onForceInstall}
        onRetry={retryBackendUpdatePreflight}
        owner={backendWait.preflightOwner}
        ownerMode={backendWait.preflightOwnerMode}
      />
      <div className="grid gap-2">
        {!hasError && (
          <Button className="font-semibold" disabled={backendWait.preflightLoading} onClick={onInstall} size="lg">
            {t.updates.wait.updateWhenIdle}
          </Button>
        )}
        <Button className="font-medium" onClick={onLater} type="button" variant="text">
          {t.updates.maybeLater}
        </Button>
      </div>
    </div>
  )
}

function IdleView({
  backendWait,
  behind,
  checking,
  commits,
  onForceInstall,
  onInstall,
  onLater,
  onRetryCheck,
  status,
  target,
  updateAvailable,
  version
}: {
  backendWait: ReturnType<typeof $backendUpdateWait.get>
  behind: number
  checking: boolean
  commits: readonly DesktopUpdateCommit[]
  onForceInstall?: () => void
  onInstall: () => void
  onLater: () => void
  onRetryCheck: () => void
  status: DesktopUpdateStatus | null
  target: UpdateTarget
  updateAvailable: boolean
  version: DesktopVersionInfo | null
}) {
  const { t } = useI18n()
  const u = t.updates
  const notes = useUpdateNotes(status, updateAvailable)
  const portal = usePortalShell()

  if (!status && checking) {
    return (
      <CenteredStatus
        icon={<Loader className="size-12" label={u.checking} type="lemniscate-bloom" />}
        title={u.checking}
      />
    )
  }

  if (!status) {
    return (
      <CenteredStatus
        action={
          <Button onClick={onRetryCheck} size="sm">
            {u.tryAgain}
          </Button>
        }
        icon={<ErrorIcon />}
        title={u.checkFailedTitle}
      />
    )
  }

  // The channel is chosen in Settings (with its confirm step); here it is named, with a way there.
  const changeChannel = (
    <button
      className="text-primary underline-offset-2 hover:underline"
      onClick={() => {
        setUpdateOverlayOpen(false)
        window.location.hash = `#${SETTINGS_ROUTE}?${settingsSearchTargetQuery({ view: 'about', setting: SETTING_IDS.about.updates })}`
      }}
      type="button"
    >
      {t.settings.about.channel.change}
    </button>
  )

  // Only where Settings shows a selector: a custom branch or an older runtime gets the label alone.
  const details = version ? (
    <VersionDetails channelAction={sourceUpdateChannel(status) ? changeChannel : undefined} version={version} />
  ) : null

  // App-installer check-unknown (OS checker unavailable): NOT "no updates"
  // and NOT a generic error — the OS also installs updates automatically on
  // restart (it re-reads the .appinstaller feed on every launch), so the
  // honest view names that path. Only this mechanism gets it.
  if (status.mechanism === 'app-installer' && status.error && !status.updateAvailable) {
    return (
      <div className="grid gap-4 px-6 pb-6 pt-1 pr-8">
        <VersionHero
          renderHeading={heading => (
            <DialogTitle className="text-lg font-semibold tracking-tight">{heading}</DialogTitle>
          )}
          version={version}
        />
        <div className="flex flex-col items-center gap-2 text-center">
          <AlertCircle className="size-6 text-muted-foreground" />
          <p className="text-sm font-medium">{u.checkUnknownTitleAppInstaller}</p>
          <p className="max-w-prose text-sm leading-5 text-muted-foreground">{u.checkUnknownBodyAppInstaller}</p>
        </div>
        <Button onClick={onRetryCheck} size="sm">
          {u.tryAgain}
        </Button>
        {details}
      </div>
    )
  }

  // Everything that is NOT the install pitch — unsupported, check error, and
  // already-latest — is exactly the About page's state: render the shared
  // hero + status card so the two surfaces cannot drift. The card owns the
  // check/retry actions (its "Check now" covers the old Try-again button).
  if (!status.supported || status.error || !updateAvailable) {
    return (
      <div className="grid gap-4 px-6 pb-6 pt-1 pr-8">
        <VersionHero
          renderHeading={heading => (
            <DialogTitle className="text-lg font-semibold tracking-tight">{heading}</DialogTitle>
          )}
          version={version}
        />
        <UpdateStatusCard target={target} version={version} />
        <BackendPreflightStatusFallback
          backendWait={backendWait}
          onForceInstall={onForceInstall}
          onInstall={onInstall}
          onLater={onLater}
          target={target}
        />
        <SyncStatusCard />
        {details}
      </div>
    )
  }

  const groups = buildCommitChangelog(commits, {
    labels: {
      new: u.changeLogNew,
      fixed: u.changeLogFixed,
      faster: u.changeLogFaster,
      improved: u.changeLogImproved,
      other: u.changeLogOther
    },
    fallback: { label: u.changeLogFallbackLabel, item: u.changeLogFallbackItem }
  })

  // Notes are their own summary and link onward, so the commit count tail would mismatch them.
  const shownItems = totalItems(groups)
  const remaining = notes.items?.length ? 0 : Math.max(0, behind - shownItems)

  // Name what's being updated. In remote mode the overlay acts on the connected
  // backend, not the local client — say so. When there are no commit rows to
  // show (e.g. pip/non-git backend), degrade to honest "no release notes" copy
  // instead of generic filler. On a release-feed channel (stable), name the
  // release tag instead of commit vocabulary.
  // A stable release this checkout already contains is a move back, never "a new update".
  const rollbackTag = rollbackRelease(status)
  const channelCopy = t.settings.about.channel

  const { title, body } = rollbackTag
    ? { title: channelCopy.rollbackTitle(rollbackTag), body: channelCopy.rollbackBody(rollbackTag) }
    : resolveUpdateCopy({
        target,
        shownItems,
        channel: status?.channel === 'stable' ? 'stable' : 'main',
        latestTag: updateReleaseTag(status),
        mechanism: status?.mechanism,
        copy: u
      })

  const handleCopyFullLog = () => formatFullChangelogText(commits, behind, status.branch)
  const readyToRestart = target === 'client' && Boolean(status.preparedVersion)

  const preflight = buildPreflightPitch(target, backendWait, onForceInstall, u.wait.updateWhenIdle)

  if (portal) {
    return (
      <PortalUpdatePitch
        body={body}
        changelog={groups.flatMap(group => group.items)}
        installDisabled={preflight.installDisabled}
        installLabelOverride={preflight.installLabelOverride}
        notes={notes}
        onInstall={onInstall}
        onLater={onLater}
        preflight={preflight.notice}
        readyToRestart={readyToRestart}
        rollbackTag={rollbackTag}
        title={title}
      />
    )
  }

  return (
    <div className="grid gap-5 px-6 pb-6 pt-7 pr-8">
      <div className="flex flex-col items-center gap-3 text-center">
        <BrandMark className="size-16" />

        <DialogTitle className="text-center text-xl">{title}</DialogTitle>
        <DialogDescription className="text-center text-sm">{body}</DialogDescription>
      </div>

      <UpdateChangeList
        commitGroups={groups}
        copyText={commits.length > 0 ? handleCopyFullLog : undefined}
        notes={notes}
        rollback={Boolean(rollbackTag)}
      />

      {preflight.notice}

      <div className="grid gap-2">
        <Button className="font-semibold" disabled={preflight.installDisabled} onClick={onInstall} size="lg">
          {idleInstallLabel(
            rollbackTag,
            readyToRestart,
            channelCopy.rollbackAction,
            u.restartToUpdate,
            preflight.installLabelOverride ?? u.updateNow
          )}
        </Button>
        <Button className="font-medium" onClick={onLater} type="button" variant="text">
          {u.maybeLater}
        </Button>
      </div>

      {remaining > 0 && <p className="text-center text-xs text-muted-foreground">{u.moreChanges(remaining)}</p>}

      <SyncStatusCard />
    </div>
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
        <AlertCircle className="size-8 text-amber-500" />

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
      <Button className="font-semibold" onClick={onRetry} size="lg">
        {u.tryAgain}
      </Button>
      <Button onClick={onDismiss} variant="text">
        {u.notNow}
      </Button>
      <UpdateErrorReport log={log} message={message || u.errorBody} />
    </ErrorState>
  )
}

function CenteredStatus({
  action,
  body,
  icon,
  title
}: {
  action?: React.ReactNode
  body?: string
  icon: React.ReactNode
  title: string
}) {
  return (
    <div className="grid gap-4 px-6 pb-6 pt-8 pr-8">
      <div className="flex flex-col items-center gap-3 text-center">
        {icon}

        <DialogTitle className="text-center text-lg">{title}</DialogTitle>
        {body && <DialogDescription className="text-center text-sm">{body}</DialogDescription>}
      </div>

      {action && <div className="flex justify-center">{action}</div>}
    </div>
  )
}
