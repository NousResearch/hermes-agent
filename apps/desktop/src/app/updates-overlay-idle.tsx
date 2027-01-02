import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { SETTINGS_ROUTE } from '@/app/routes'
import { useWindowMachineLabel } from '@/app/settings/machine-version'
import { type MachineVersionCopy, useMachineVersionCopy } from '@/app/settings/machine-version-copy'
import { SETTING_IDS } from '@/app/settings/settings-manifest'
import { settingsSearchTargetQuery } from '@/app/settings/settings-search'
import { BrandMark } from '@/components/brand-mark'
import { SyncStatusCard } from '@/components/sync-status-card'
import { Button } from '@/components/ui/button'
import { CopyButton } from '@/components/ui/copy-button'
import { DialogDescription, DialogTitle } from '@/components/ui/dialog'
import { ErrorIcon } from '@/components/ui/error-state'
import { Loader } from '@/components/ui/loader'
import { UpdateSourceLine, UpdateStatusCard, VersionHero } from '@/components/update-status'
import { VersionDetails } from '@/components/version-details'
import type { DesktopUpdateCommit, DesktopUpdateStatus, DesktopVersionInfo } from '@/global'
import { useI18n } from '@/i18n'
import { buildCommitChangelog, type CommitGroup, formatFullChangelogText } from '@/lib/commit-changelog'
import { AlertCircle, ExternalLink } from '@/lib/icons'
import { resolveUpdateCopy, rollbackRelease, type UpdateTarget } from '@/lib/update-copy'
import {
  fetchUpdateNotes,
  type UpdateNotes,
  updateNotesSource,
  updateNotesUrl,
  updateReleaseTag
} from '@/lib/update-notes'
import { shortVersion } from '@/lib/version-label'
import type { BackendUpdateWaitState } from '@/store/backend-update-wait'
import { usePortalShell } from '@/store/shell-variant'
import { $updateCanStopWork, $updateRunningWork, retryBackendUpdatePreflight, setUpdateOverlayOpen } from '@/store/updates'
import { sourceUpdateChannel } from '@/store/updates-channel'

import { ActiveWorkNotice, BackendUpdatePreflightNotice } from './backend-update-wait-panel'
import { PortalUpdatePitch } from './updates-portal-views'

function totalItems(groups: readonly CommitGroup[]) {
  return groups.reduce((sum, g) => sum + g.items.length, 0)
}

/** Release notes, or merged PRs where those describe the update; items are undefined while loading. */
function useUpdateNotes(status: DesktopUpdateStatus | null, updateAvailable: boolean) {
  const enabled = Boolean(status?.supported && !status.error && updateAvailable)
  const source = status && enabled ? updateNotesSource(status) : null
  const [fetched, setFetched] = useState<{ for: DesktopUpdateStatus; notes: UpdateNotes } | null>(null)

  useEffect(() => {
    const notesSource = status && enabled ? updateNotesSource(status) : null

    if (!status || !notesSource) {
      return
    }

    let live = true

    void fetchUpdateNotes(notesSource, status).then(notes => live && setFetched({ for: status, notes }))

    return () => {
      live = false
    }
  }, [enabled, status])

  const notes = fetched?.for === status ? fetched.notes : undefined

  return {
    items: notes?.items,
    kind: source?.kind,
    url: source && status && !notes?.missing ? updateNotesUrl(source, status) : null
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

/** What a source update can do about the running work that stopped this install; null when none did. */
function useSourceWork(): 'stop' | 'wait' | null {
  const items = useStore($updateRunningWork)
  const canStop = useStore($updateCanStopWork)

  if (items.length === 0 || canStop === undefined) {
    return null
  }

  return canStop ? 'stop' : 'wait'
}

const THIS_MACHINE = { connectionId: 'local', profile: null }

/** Work on this machine that keeps Hermes closed until it ends, or until the user stops it where the update can. */
function RunningWorkNotice({ onStop, rows }: { onStop?: () => void; rows?: readonly string[] }) {
  const { t } = useI18n()
  const w = t.updates.wait
  const items = useStore($updateRunningWork)
  const isSourceUpdate = useStore($updateCanStopWork) !== undefined
  const notice = useRef<HTMLDivElement>(null)
  const shown = items.length > 0

  // The next press confirms, and the pinned buttons are in view with or without this notice. The
  // release notes above it can load after it does and push it down again.
  useEffect(() => {
    if (shown) {
      notice.current?.scrollIntoView({ block: 'nearest' })
    }
  }, [rows, shown])

  return shown ? (
    <div ref={notice}>
      {onStop ? (
        <BackendUpdatePreflightNotice
          body={`${w.sourceAppBody} ${w.sourceStopNote}`}
          confirmBody={w.sourceConfirmBody}
          forcing={false}
          items={items}
          onForceUpdate={onStop}
          owner={THIS_MACHINE}
          ownerMode="local"
        />
      ) : (
        <ActiveWorkNotice
          body={isSourceUpdate ? w.sourceAppBody : w.windowsAppBody}
          items={items}
          owner={THIS_MACHINE}
          ownerMode="local"
        />
      )}
    </div>
  ) : null
}

function buildPreflightPitch(
  target: UpdateTarget,
  backendWait: BackendUpdateWaitState,
  onForceInstall: (() => void) | undefined,
  updateWhenIdleLabel: string,
  rows: readonly string[] | undefined,
  sourceWork: 'stop' | 'wait' | null
): { installDisabled: boolean; installLabelOverride?: string; notice: React.ReactNode } {
  const hasError = Boolean(backendWait.preflightError)
  const installDisabled = target === 'backend' && (backendWait.preflightLoading || hasError)

  if (target !== 'backend') {
    return {
      installDisabled,
      installLabelOverride: sourceWork ? updateWhenIdleLabel : undefined,
      notice: <RunningWorkNotice onStop={sourceWork === 'stop' ? onForceInstall : undefined} rows={rows} />
    }
  }

  if ((!hasError && backendWait.preflightWork.length === 0) || !onForceInstall) {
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
        loading={backendWait.preflightLoading}
        onForceUpdate={onForceInstall}
        onRetry={retryBackendUpdatePreflight}
        owner={backendWait.preflightOwner}
        ownerMode={backendWait.preflightOwnerMode}
      />
    )
  }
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
  backendWait: BackendUpdateWaitState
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
    <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-3">
      <BackendUpdatePreflightNotice
        error={backendWait.preflightError}
        forcing={backendWait.forcing}
        items={backendWait.preflightWork}
        loading={backendWait.preflightLoading}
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

/** "Cloud box: update available" and "It runs v1.0.2. Updating installs v1.0.3.", when the window's
 *  machine has a name; the body keeps the generic copy unless the backend names both versions. */
export function namedMachineUpdate(
  machine: null | string,
  status: DesktopUpdateStatus,
  copy: MachineVersionCopy
): null | { body?: string; title: string } {
  if (!machine) {
    return null
  }

  const from = status.currentVersion && status.currentVersion !== 'unknown' ? shortVersion(status.currentVersion) : null
  const to = updateReleaseTag(status)

  return {
    title: copy.machineAvailable(machine),
    ...(from && to ? { body: copy.machineAvailableBody(from, shortVersion(to)) } : {})
  }
}

interface PitchNaming {
  copy: MachineVersionCopy
  machine: null | string
  rollback: boolean
  status: DesktopUpdateStatus
  target: UpdateTarget
}

/** The redesign pitch's title and body: a backend update (never a move back) names its machine. */
function portalPitchCopy(
  generic: { body: string; title: string },
  { copy, machine, rollback, status, target }: PitchNaming
): { body: string; title: string } {
  const named = target === 'backend' && !rollback ? namedMachineUpdate(machine, status, copy) : null

  return { body: named?.body ?? generic.body, title: named?.title ?? generic.title }
}

interface UpdatesOverlayIdleViewProps {
  backendWait: BackendUpdateWaitState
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
}

export function UpdatesOverlayIdleView({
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
}: UpdatesOverlayIdleViewProps) {
  const { t } = useI18n()
  const u = t.updates
  const notes = useUpdateNotes(status, updateAvailable)
  const portal = usePortalShell()
  const machine = useWindowMachineLabel()
  const machineCopy = useMachineVersionCopy()
  const sourceWork = useSourceWork()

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
    <VersionDetails
      channelAction={sourceUpdateChannel(status, target) ? changeChannel : undefined}
      target={target}
      version={version}
    />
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
          target={target}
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
      <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-4 px-6 pb-6 pt-1 pr-8">
        <VersionHero
          renderHeading={heading => (
            <DialogTitle className="text-lg font-semibold tracking-tight">{heading}</DialogTitle>
          )}
          target={target}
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
  // The redesign names the machine a backend update is for, and both ends of the move.
  const pitch = portalPitchCopy(
    { body, title },
    { copy: machineCopy, machine, rollback: Boolean(rollbackTag), status, target }
  )
  const readyToRestart = target === 'client' && Boolean(status.preparedVersion)

  const preflight = buildPreflightPitch(target, backendWait, onForceInstall, u.wait.updateWhenIdle, notes.items, sourceWork)

  if (portal) {
    return (
      <PortalUpdatePitch
        body={pitch.body}
        changelog={groups.flatMap(group => group.items)}
        installDisabled={preflight.installDisabled}
        installLabelOverride={preflight.installLabelOverride}
        notes={notes}
        onInstall={onInstall}
        onLater={onLater}
        preflight={preflight.notice}
        readyToRestart={readyToRestart}
        rollbackTag={rollbackTag}
        source={status.source}
        title={pitch.title}
      />
    )
  }

  return (
    <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-5 px-6 pb-6 pt-7 pr-8">
      <div className="flex flex-col items-center gap-3 text-center">
        <BrandMark className="size-16" />

        <DialogTitle className="text-center text-xl">{title}</DialogTitle>
        <DialogDescription className="text-center text-sm">{body}</DialogDescription>
        <UpdateSourceLine source={status.source} />
      </div>

      <UpdateChangeList
        commitGroups={groups}
        copyText={commits.length > 0 ? handleCopyFullLog : undefined}
        notes={notes}
        rollback={Boolean(rollbackTag)}
      />

      {preflight.notice}

      <div className="sticky bottom-0 z-1 -my-3 grid gap-2 bg-(--ui-chat-bubble-background) py-3">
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
