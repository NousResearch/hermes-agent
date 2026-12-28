import { useStore } from '@nanostores/react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { type ReactElement, type ReactNode, useEffect, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { formatElapsed, useElapsedSeconds } from '@/components/chat/activity-timer'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { SegmentedControl } from '@/components/ui/segmented-control'
import {
  getWebAccessStatus,
  restartWebAccess,
  startWebAccess,
  stopWebAccess,
  type WebAccessChange,
  type WebAccessMode,
  type WebAccessStartProgress,
  type WebAccessStatus
} from '@/hermes'
import { useViewedInterval } from '@/hooks/use-viewed-interval'
import { useI18n } from '@/i18n'
import type { WebAccessTranslations } from '@/i18n/types_gateway_host'
import { ExternalLink } from '@/lib/external-link'
import { hostHas } from '@/lib/host-capabilities'
import { AlertTriangle, Globe, Loader2, Network } from '@/lib/icons'
import { notify, notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'

import { CONTROL_TEXT } from './constants'
import { ListRow, Pill, SectionHeading, SettingsContent, SettingsSection, SettingsSkeleton } from './primitives'
import { SettingsCard, SettingsGroup, SettingsOverview, SettingsPageDescription } from './settings-card'

const RESTART_POLL_MS = 1500
const RESTART_TIMEOUT_MS = 90_000
// `hermes config set webapp.*` and a gateway restarted elsewhere change the status behind the pane's
// back: re-read it when the window regains focus or comes back into view, and on a slow poll while
// it is visible (react-query pauses the interval in the background).
const STATUS_POLL_MS = 10_000
// While a Start builds and registers, the status names its step: read it often enough to follow.
const START_PROGRESS_POLL_MS = 1000
// Hermes has one owner: why a sign-in that admits several accounts warrants a warning, and what to do instead.
const ONE_OWNER_DOCS_URL =
  'https://hermes-agent.nousresearch.com/docs/user-guide/features/web-dashboard#one-owner-per-hermes'

/**
 * The config says what the gateway serves from its next start; the gateway says what it serves now.
 * `pendingOn`/`pendingOff`: they disagree until the gateway restarts (a refused restart, or one in flight).
 */
type Phase = 'off' | 'pendingOff' | 'pendingOn' | 'serving' | 'unavailable'

type Busy = 'restart' | 'start' | 'stop' | null

/** The change this pane runs: which, when it began (ms), and whether it now waits for the
 *  restarted gateway. */
interface Running {
  kind: NonNullable<Busy>
  restarting: boolean
  since: number
}

/** What a Start in flight is doing: the backend's step, `preparing` until it names one (or on a
 *  backend too old to), `restarting` once the pane waits for the restarted gateway. */
type StartStage = WebAccessStartProgress['step']

/** The gateway serves the configured web app: it applied this config, not an earlier one's port. */
function servesConfig(status: WebAccessStatus): boolean {
  const { state, url } = status.gateway

  if (!status.enabled || state !== 'serving' || url === null) {
    return false
  }

  try {
    return new URL(url).port === String(status.port)
  } catch {
    // An address the pane cannot read is not one it can confirm.
    return false
  }
}

function phaseOf(status: WebAccessStatus): Phase {
  if (!status.enabled) {
    return status.gateway.state === 'serving' ? 'pendingOff' : 'off'
  }

  if (servesConfig(status)) {
    return 'serving'
  }

  return status.gateway.state === 'unavailable' ? 'unavailable' : 'pendingOn'
}

/** The gateway applied the saved config: it serves the web app the config turns on (or says why it
 *  can't), or serves none when the config turns it off. */
function appliesConfig(status: WebAccessStatus): boolean {
  const phase = phaseOf(status)

  return phase !== 'pendingOn' && phase !== 'pendingOff'
}

/** The restart the pane waits on exited without replacing the gateway; `reason` is its last line. */
class RestartFailed extends Error {
  constructor(readonly reason: string) {
    super(reason)
  }
}

/** Poll until the restarted gateway applies the saved config. Start, Stop and Restart all wait here:
 *  until the old gateway exits it still answers with what it served before. A restart (`restartPid`)
 *  that exits first leaves the old gateway serving, so the wait ends there with its reason. */
async function waitForRestart(restartPid?: number): Promise<WebAccessStatus> {
  for (const deadline = Date.now() + RESTART_TIMEOUT_MS; Date.now() < deadline;) {
    await new Promise(resolve => setTimeout(resolve, RESTART_POLL_MS))
    // The backend answering this may be the gateway being restarted.
    const status = await getWebAccessStatus().catch(() => null)

    // Before the config check: a Stop of a web app the gateway could not serve reads as applied
    // while the restart the user asked for failed.
    if (restartPid !== undefined && status?.restart_failure?.pid === restartPid) {
      throw new RestartFailed(status.restart_failure.reason)
    }

    if (status && appliesConfig(status)) {
      return status
    }
  }

  throw new Error('timeout')
}

/** Web access serves THIS machine: the native app on its local connection only. */
export function useWebAccessAvailable(): boolean {
  const connection = useStore($connection)

  return hostHas('webAccessHost') && connection?.mode !== 'remote'
}

export function WebAccessSettings(): ReactElement | null {
  const { t } = useI18n()
  const w = t.settings.gateway.webAccess
  const key = ['web-access', JSON.stringify(useStore($apiRequestScope))]
  // A `?tab=web-access` link can reach this pane where the nav hides it: there it neither asks the
  // backend nor shows anything.
  const available = useWebAccessAvailable()

  const {
    data: status,
    dataUpdatedAt,
    error,
    refetch
  } = useQuery({
    enabled: available,
    queryFn: getWebAccessStatus,
    queryKey: key,
    refetchInterval: STATUS_POLL_MS,
    refetchOnWindowFocus: true,
    retry: false,
    // Reopening the pane reads at once instead of showing the shared client's cached answer.
    staleTime: 0
  })

  // react-query's own focus refetch follows `visibilitychange` only, which a native window losing
  // focus to the terminal (where the config was edited) never fires.
  useEffect(() => {
    if (!available) {
      return
    }

    const onFocus = () => void refetch()
    window.addEventListener('focus', onFocus)

    return () => window.removeEventListener('focus', onFocus)
  }, [available, refetch])

  if (!available) {
    return null
  }

  if (!status) {
    return error ? <SettingsContent>{w.failed}</SettingsContent> : <SettingsSkeleton sections={[{ rows: 2 }]} />
  }

  return <WebAccessForm queryKey={key} readAt={dataUpdatedAt} status={status} w={w} />
}

/** `readAt`: when the backend last answered `status` (ms). */
type FormProps = { queryKey: readonly unknown[]; readAt: number; status: WebAccessStatus; w: WebAccessTranslations }

/** Where a start would serve the web app, as the saved config says: LAN unless it names a public URL. */
function draftModeOf(status: WebAccessStatus): WebAccessMode {
  return status.mode === 'public' ? 'public' : 'lan'
}

/** The address the pane shows for the configured web app. */
function addressOf(status: WebAccessStatus, lanUrl: null | string): string {
  if (status.mode === 'public') {
    return status.public_url
  }

  if (status.mode === 'local') {
    return status.gateway.url ?? `http://127.0.0.1:${status.port}`
  }

  return lanUrl ?? ''
}

/** Until web access starts, the address is the one being chosen: an own URL not typed yet has none,
 *  not the LAN address. A web app on this computer only has no choice to show. */
function chosenAddress(status: WebAccessStatus, lanUrl: null | string, mode: WebAccessMode, publicUrl: string): string {
  if (status.mode === 'local') {
    return addressOf(status, lanUrl)
  }

  return mode === 'public' ? publicUrl.trim() : (lanUrl ?? '')
}

/** A restart that exited says why; otherwise the wait timed out. */
function restartError(err: unknown, change: WebAccessChange, w: WebAccessTranslations): Error {
  if (err instanceof RestartFailed) {
    return new Error(w.restartFailedBecause(err.reason))
  }

  return new Error(change.enabled ? w.startTimedOut : w.stopTimedOut)
}

/** A change saved but not applied yet is not a failure: the pane shows it waiting for the restart,
 *  and the notice says why, without the CLI's refusal text. */
function notifyRestartHeld(result: WebAccessChange, w: WebAccessTranslations): void {
  notify({ kind: 'warning', message: result.restart_busy ? w.restartBusy : w.restartFailed, title: w.restartNeeded })
}

/** Whether `ms` have passed since `since` (epoch ms); re-renders once when they do. */
function usePassed(since: number, ms: number): boolean {
  const [passedSince, setPassedSince] = useState<null | number>(null)

  useEffect(() => {
    const timer = setTimeout(() => setPassedSince(since), since + ms - Date.now())

    return () => clearTimeout(timer)
  }, [since, ms])

  return passedSince === since
}

/** The Start in flight: this pane's, or one the backend reports and this pane did not send
 *  (another window's, or this pane's from before it was reopened), which holds the controls as this
 *  pane's own would. Until the request returns the status names its step, so the hook re-reads it;
 *  the restart wait polls on its own, and a backend older than that report sends no `start_progress`.
 *  A report the backend has not repeated for as long as a restart wait (its reads fail: it is the
 *  gateway being restarted, and no replacement answers) no longer holds the controls. */
function useStartInFlight(
  status: WebAccessStatus,
  running: null | Running,
  queryKey: readonly unknown[],
  readAt: number
) {
  const queryClient = useQueryClient()
  const reported = usePassed(readAt, RESTART_TIMEOUT_MS) ? null : (status.start_progress ?? null)
  const busy: Busy = running?.kind ?? (reported ? 'start' : null)
  const stage: null | StartStage = busy === 'start' ? startStage(running, reported) : null
  const elapsed = useElapsedSeconds(stage !== null, undefined, running?.since ?? startedAtMs(reported))
  const follow = stage !== null && !running?.restarting && status.start_progress !== undefined

  useViewedInterval(
    () => void queryClient.refetchQueries({ queryKey }, { cancelRefetch: false }),
    START_PROGRESS_POLL_MS,
    follow
  )

  return { busy, elapsed, stage }
}

function WebAccessForm({ queryKey, readAt, status, w }: FormProps): ReactElement {
  const queryClient = useQueryClient()
  const [running, setRunning] = useState<null | Running>(null)
  const { busy, elapsed, stage } = useStartInFlight(status, running, queryKey, readAt)
  const [mode, setMode] = useState<WebAccessMode>(draftModeOf(status))
  const [publicUrl, setPublicUrl] = useState(status.public_url)
  // The choice follows the saved config when it changes underneath the pane (a CLI edit picked up
  // by a refetch); an unsaved choice survives refetches that leave the config as it was.
  const saved = `${status.mode}\n${status.public_url}`
  const [seenSaved, setSeenSaved] = useState(saved)

  if (seenSaved !== saved) {
    setSeenSaved(saved)
    setMode(draftModeOf(status))
    setPublicUrl(status.public_url)
  }

  const phase = phaseOf(status)
  const lanUrl = status.lan_address ? `http://${status.lan_address}:${status.port}` : null
  const url = phase === 'off' ? chosenAddress(status, lanUrl, mode, publicUrl) : addressOf(status, lanUrl)
  const ready = status.nous_signed_in && (mode === 'lan' ? Boolean(lanUrl) : publicUrl.trim().startsWith('https://'))

  const apply = (next: WebAccessStatus): void => {
    queryClient.setQueryData(queryKey, next)
  }

  // Saved either way; a refused restart (a chat is running) applies when the gateway next restarts.
  const run = async (kind: NonNullable<Busy>, change: () => Promise<WebAccessChange>) => {
    setRunning({ kind, restarting: false, since: Date.now() })

    try {
      const result = await change()
      apply(result)

      if (!result.restart_started) {
        notifyRestartHeld(result, w)

        return
      }

      setRunning(current => current && { ...current, restarting: true })
      apply(await waitForRestart(result.restart_pid).catch(err => Promise.reject(restartError(err, result, w))))
    } catch (err) {
      notifyError(err, w.failed)
    } finally {
      setRunning(null)
      void queryClient.invalidateQueries({ queryKey })
    }
  }

  const start = () => void run('start', () => startWebAccess(mode, mode === 'public' ? publicUrl.trim() : undefined))
  const stop = () => void run('stop', stopWebAccess)
  // A saved change the gateway has not applied yet: restart it, and nothing else.
  const restart = () => void run('restart', restartWebAccess)

  const statusPill = <Pill tone={phase === 'serving' ? 'success' : 'muted'}>{pillLabel(phase, busy, w)}</Pill>

  const rows = (
    <>
      {/* A web app served on this computer only has no network address to choose until it stops. */}
      {status.mode !== 'local' && (
        <WhereRow
          lanUrl={lanUrl}
          locked={phase !== 'off' || busy !== null}
          mode={mode}
          onMode={setMode}
          onPublicUrl={setPublicUrl}
          port={status.port}
          publicUrl={publicUrl}
          w={w}
        />
      )}
      <ListRow
        action={
          <Button
            disabled={busy !== null || (phase === 'off' && !ready)}
            onClick={phase === 'off' ? start : phase.startsWith('pending') ? restart : stop}
            size="sm"
            variant={phase === 'off' ? 'default' : 'outline'}
          >
            {busy && <Loader2 className="animate-spin" />}
            {phase === 'off' ? w.start : phase.startsWith('pending') ? w.restartGateway : w.stop}
          </Button>
        }
        description={stage ? <StartProgress elapsed={elapsed} stage={stage} w={w} /> : describe(phase, status, w)}
        title={
          phase === 'serving' ? (
            <ExternalLink href={url} native showExternalIcon>
              {url}
            </ExternalLink>
          ) : (
            url || w.title
          )
        }
      />
      <LanMovedNotice status={status} w={w} />
      <MultiAccountNotice status={status} w={w} />
    </>
  )

  return (
    <SettingsContent>
      <WebAccessSectionFrame intro={w.intro} statusPill={statusPill} title={w.title}>
        {rows}
      </WebAccessSectionFrame>
    </SettingsContent>
  )
}

function WebAccessSectionFrame({
  children,
  intro,
  statusPill,
  title
}: {
  children: ReactNode
  intro: string
  statusPill: ReactNode
  title: string
}) {
  const redesign = usePortalShell()

  if (redesign) {
    return (
      <>
        <SettingsPageDescription>{intro}</SettingsPageDescription>
        <SettingsOverview>
          <SettingsGroup meta={statusPill} title={title}>
            <SettingsCard>{children}</SettingsCard>
          </SettingsGroup>
        </SettingsOverview>
      </>
    )
  }

  return (
    <>
      <SectionHeading icon={Network} page title={title} />
      <p className="mb-4 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">{intro}</p>
      <SettingsSection aside={statusPill} icon={Globe} title={title}>
        {children}
      </SettingsSection>
    </>
  )
}

type NoticeProps = { status: WebAccessStatus; w: WebAccessTranslations }

/** The router gave this computer another address since sign-in was registered: a phone that opens the
 *  new one is refused by the account page, which cannot say why. Start registers the new address. */
function LanMovedNotice({ status, w }: NoticeProps): ReactElement | null {
  if (!status.lost_lan_origin) {
    return null
  }

  return (
    <ListRow
      description={w.lanMoved(status.lost_lan_origin)}
      title={
        <Pill tone="warn">
          <AlertTriangle />
          {w.lanMovedTitle}
        </Pill>
      }
    />
  )
}

/** The served sign-in can let in more than one account, and every one of them acts as the owner. It
 *  follows what the gateway serves now, so a saved Stop a running chat held off keeps the warning. */
function MultiAccountNotice({ status, w }: NoticeProps): ReactElement | null {
  const providers = status.gateway.multi_account_sign_in ?? []

  if (status.gateway.state !== 'serving' || providers.length === 0) {
    return null
  }

  return (
    <ListRow
      description={
        <>
          {w.multiAccount(providers.join(', '))}{' '}
          <ExternalLink href={ONE_OWNER_DOCS_URL} showExternalIcon>
            {w.multiAccountDocs}
          </ExternalLink>
        </>
      }
      title={
        <Pill tone="warn">
          <AlertTriangle />
          {w.multiAccountDocs}
        </Pill>
      }
    />
  )
}

function startStage(running: null | Running, reported: null | WebAccessStartProgress): StartStage {
  return running?.restarting ? 'restarting' : (reported?.step ?? 'preparing')
}

function startedAtMs(reported: null | WebAccessStartProgress): number | undefined {
  return reported ? reported.started_at * 1000 : undefined
}

type StartProgressProps = { elapsed: number; stage: StartStage; w: WebAccessTranslations }

/** Building the bundle can take minutes: the step says what Start is doing, the clock that it is
 *  still doing it. Only the step is announced, not every second. */
function StartProgress({ elapsed, stage, w }: StartProgressProps): ReactElement {
  return (
    <>
      <span aria-live="polite">{w.startStages[stage]}</span>
      <span className="block tabular-nums">{w.startElapsed(formatElapsed(elapsed))}</span>
    </>
  )
}

type WhereProps = {
  lanUrl: null | string
  locked: boolean
  mode: WebAccessMode
  onMode: (mode: WebAccessMode) => void
  onPublicUrl: (url: string) => void
  port: number
  publicUrl: string
  w: WebAccessTranslations
}

function WhereRow({ lanUrl, locked, mode, onMode, onPublicUrl, port, publicUrl, w }: WhereProps): ReactElement {
  return (
    <ListRow
      action={
        <SegmentedControl
          disabled={locked}
          onChange={onMode}
          options={[
            { id: 'lan', label: w.modeLan },
            { id: 'public', label: w.modePublic }
          ]}
          value={mode}
        />
      }
      below={
        mode === 'public' && (
          <Input
            className={`${CONTROL_TEXT} mt-3 max-w-sm`}
            disabled={locked}
            onChange={event => onPublicUrl(event.target.value)}
            placeholder="https://hermes.example.com"
            value={publicUrl}
          />
        )
      }
      description={
        mode === 'lan' ? (
          lanUrl ? (
            <>
              {w.modeLanDetail(lanUrl)}
              {/* Plain HTTP: anyone on the network can read the traffic, sign-in included. */}
              <span className="block">{w.lanUnencrypted}</span>
            </>
          ) : (
            w.noLan
          )
        ) : (
          w.modePublicDetail(port)
        )
      }
      title={mode === 'lan' ? w.modeLan : w.modePublic}
    />
  )
}

function pillLabel(phase: Phase, busy: Busy, w: WebAccessTranslations): string {
  const labels: Record<Phase, string> = {
    off: w.stopped,
    pendingOff: w.restartNeeded,
    pendingOn: w.restartNeeded,
    serving: w.running,
    unavailable: w.unavailable
  }

  if (busy === 'start' || (busy === 'restart' && phase === 'pendingOn')) {
    return w.starting
  }

  return busy === 'stop' || (busy === 'restart' && phase === 'pendingOff') ? w.stopping : labels[phase]
}

function describe(phase: Phase, status: WebAccessStatus, w: WebAccessTranslations): string {
  const descriptions: Record<Phase, string> = {
    off: status.nous_signed_in ? w.notRunningDetail : w.needsNous,
    pendingOff: w.pendingOff,
    pendingOn: w.pendingOn,
    serving: status.mode === 'public' ? w.runningPublic : status.mode === 'local' ? w.runningLocal : w.runningLan,
    unavailable: w.unavailableDetail(status.gateway.reason ?? '')
  }

  return descriptions[phase]
}
