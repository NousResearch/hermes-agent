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
import { usePortalShell } from '@/store/shell-variant'
import {
  $backendUpdateApply,
  $backendUpdateChecking,
  $backendUpdateStatus,
  $desktopVersion,
  $updateApply,
  $updateChecking,
  $updateEverything,
  $updateOverlayOpen,
  $updateOverlayTarget,
  $updateStatus,
  applyBackendUpdate,
  applyUpdates,
  checkBackendUpdates,
  checkUpdates,
  dismissDiscontinuedNotice,
  endClientView,
  resetUpdateApplyState,
  setUpdateOverlayOpen,
  sourceUpdateChannel,
  type UpdateApplyState
} from '@/store/updates'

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

// A client apply restarts this app, so its progress stays up. A backend apply restarts the backend,
// not this window: hiding the progress keeps the chats underneath reachable (the
// update's drain waits on their approvals and questions), and a failure shows it again.
function overlayDismissible(phase: ReturnType<typeof overlayPhase>, isBackend: boolean): boolean {
  return phase !== 'applying' || isBackend
}

// Closing a finished view clears its state. A live backend apply (its restart stage included) is
// only hidden: runBackendUpdate's poll still owns that state and reports the outcome.
function dismissResetsApply(apply: UpdateApplyState): boolean {
  return (
    !apply.applying &&
    (apply.stage === 'error' || apply.stage === 'restart' || apply.stage === 'manual' || apply.stage === 'guiSkew')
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

export function UpdatesOverlay() {
  const open = useStore($updateOverlayOpen)
  const target = useStore($updateOverlayTarget)

  const clientStatus = useStore($updateStatus)
  const clientChecking = useStore($updateChecking)
  const clientApply = useStore($updateApply)
  const backendStatus = useStore($backendUpdateStatus)
  const backendChecking = useStore($backendUpdateChecking)
  const backendApply = useStore($backendUpdateApply)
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

  const dialogClassName = updatesDialogClass(portal, phase, status, updateAvailable, isBackend)

  const dismissible = overlayDismissible(phase, isBackend)

  const handleClose = (next: boolean) => {
    if (!dismissible) {
      return
    }

    if (next || !dismissResetsApply(apply)) {
      setUpdateOverlayOpen(next)

      return
    }

    // Closing a finished view clears its state; closing a client's hands the overlay to a backend
    // outcome that waited behind it.
    if (isBackend) {
      setUpdateOverlayOpen(false)
      resetUpdateApplyState('backend')
    } else {
      endClientView()
    }
  }

  const handleInstall = () => {
    void install()
  }

  return (
    <Dialog onOpenChange={handleClose} open={open}>
      {/* This dialog has no inputs, so Radix's default autofocus would land on
          the close button and trigger its tooltip immediately on open. */}
      <DialogContent
        // The error box grows (output, inline report notice): let the body
        // scroll there so short windows still reach Upload.
        bodyClassName={cn('p-0 gap-0', phase !== 'error' && 'overflow-hidden')}
        className={dialogClassName}
        onOpenAutoFocus={preventCloseButtonAutoFocus}
        showCloseButton={dismissible}
      >
        {phase === 'applying' && (
          <ApplyingView apply={apply} isBackend={isBackend} statusMechanism={status?.mechanism} />
        )}

        {phase === 'manual' && (
          <ManualView
            command={apply.command ?? null}
            isBackend={isBackend}
            message={apply.message}
            onDone={() => handleClose(false)}
          />
        )}

        {phase === 'guiSkew' && <GuiSkewView message={apply.message} onDone={() => handleClose(false)} />}

        {phase === 'error' ? (
          <ErrorView
            // One report per failure: switching target remounts the box.
            key={target}
            log={apply.log.map(entry => entry.message)}
            message={apply.message}
            onDismiss={() => handleClose(false)}
            onRetry={handleInstall}
          />
        ) : null}

        {phase === 'idle' && !isBackend && status?.retirement?.state === 'discontinued' && (
          <DiscontinuedNotice
            onDismiss={() => {
              dismissDiscontinuedNotice(status.retirement!)
              handleClose(false)
            }}
            retirement={status.retirement}
          />
        )}
        {phase === 'idle' && (isBackend || !status?.retirement) && (
          <IdleView
            behind={behind}
            checking={checking}
            commits={status?.commits ?? []}
            onInstall={handleInstall}
            onLater={() => handleClose(false)}
            onRetryCheck={() => void check()}
            status={status}
            target={target}
            updateAvailable={updateAvailable}
            version={desktopVersion}
          />
        )}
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

function IdleView({
  behind,
  checking,
  commits,
  onInstall,
  onLater,
  onRetryCheck,
  status,
  target,
  updateAvailable,
  version
}: {
  behind: number
  checking: boolean
  commits: readonly DesktopUpdateCommit[]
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

  if (portal) {
    return (
      <PortalUpdatePitch
        body={body}
        changelog={groups.flatMap(group => group.items)}
        notes={notes}
        onInstall={onInstall}
        onLater={onLater}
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

      <div className="grid gap-2">
        <Button className="font-semibold" onClick={onInstall} size="lg">
          {idleInstallLabel(rollbackTag, readyToRestart, channelCopy.rollbackAction, u.restartToUpdate, u.updateNow)}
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
  const everything = useStore($updateEverything)
  const clientStatus = useStore($updateStatus)
  const clientBehind = Boolean(
    clientStatus && !clientStatus.error && (clientStatus.updateAvailable || (clientStatus.behind ?? 0) > 0)
  )
  // Backend updates keep this window open unless Update-everything is about to relaunch a behind client next.
  const closeNote = isBackend && !(everything.running && clientBehind) ? u.applyingStayBackend : u.applyingClose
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
    return <PortalUpdateApplying apply={apply} body={body} closeNote={closeNote} label={u.stages.update} />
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

      <p className="text-center text-xs text-muted-foreground">{closeNote}</p>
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
