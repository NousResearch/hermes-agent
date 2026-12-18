import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { PROFILES_ROUTE } from '@/app/routes'
import { Button } from '@/components/ui/button'
import type { DesktopCloudAgent, DesktopCloudOrg } from '@/global'
import { useI18n } from '@/i18n'
import type { BackupTransferTranslations } from '@/i18n/types_backup_transfer'
import { type TransferEndpoint, transferErrorMessage, TransferTargetChanged } from '@/lib/agent-transfer'
import type { AgentsResult } from '@/lib/agent-transfer-profiles'
import { runCloudNousSignIn } from '@/lib/cloud-signin'
import { openExternalLink } from '@/lib/external-link'
import {
  backup,
  cloudLogin,
  cloudStatus,
  discoverCloudAgents,
  PORTAL_AGENTS_URL,
  transferAvailable
} from '@/lib/hermes-cloud-agents'
import { hostHas } from '@/lib/host-capabilities'
import { Archive, CloudUpload } from '@/lib/icons'
import {
  $agentTransfers,
  $busyTransferTargets,
  checkRestore,
  dismissTransfer,
  pauseRestore,
  requiresConfirmation,
  retryTransfer,
  startTransfer,
  transferKey,
  transferOwner,
  type TransferStatus,
  undoAgentTransfer
} from '@/store/agent-transfer'
import { $activeConnectionId } from '@/store/connections'
import { notifyError } from '@/store/notifications'
import { $desktopOnboarding } from '@/store/onboarding'
import { ensureGatewayAgent } from '@/store/profile'
import { $settingsScopeProfile } from '@/store/settings-scope'
import { usePortalShell } from '@/store/shell-variant'

import { useHostSupport } from '../hooks/use-host-support'

import { useAgentPick } from './backup-agent-pick'
import { installLogin } from './backup-install-login'
import { CLOUD_AGENT_PARAM } from './backup-palette'
import { AgentList, AgentsPanel, OrgPicker, Outcome, PitchCard, ProgressSteps } from './backup-transfer-views'
import { cloudMachinesBridge } from './cloud-machines-state'
import { ListRow, SettingsContent, SettingsSection } from './primitives'
import { SettingsCard, SettingsGroup, SettingsOverview, SettingsPageDescription } from './settings-card'
import { WebappOauthPasteField } from './webapp-oauth-paste-field'

type Copy = BackupTransferTranslations

const PROVIDER_ACCOUNTS_ROUTE = '/settings?tab=providers'

type Selection =
  | { kind: 'signin' }
  | { kind: 'consent' }
  | { kind: 'agents'; org?: string; resume?: boolean }
  | { kind: 'confirm'; agent: DesktopCloudAgent }
  | { kind: 'undone'; agent: DesktopCloudAgent }
  | { kind: 'error'; message: string; retry: () => void }

type Phase = Selection | (TransferStatus & { agent: DesktopCloudAgent })

/** Why a card's action is off on this machine, under the card's own help line. */
function UnavailableNote({ copy }: { copy: Copy }) {
  return <p className="mt-2 text-xs text-muted-foreground">{copy.unavailableHere}</p>
}

/** `hermes backup` of the whole Hermes home, saved to a file the user picks. Off, with the reason,
 *  where the backend has no config.yaml to copy (`unavailable`). */
function BackupCard({
  copy,
  owner,
  pending,
  unavailable
}: {
  copy: Copy
  owner: TransferEndpoint
  pending: boolean
  unavailable: boolean
}) {
  const [busy, setBusy] = useState(false)
  const [lastLine, setLastLine] = useState('')
  const [result, setResult] = useState<{ archive: string; saved: boolean } | null>(null)

  const run = async () => {
    setBusy(true)
    setResult(null)

    try {
      setResult(await backup(owner, setLastLine))
    } catch (error) {
      notifyError(error, copy.backupFailed)
    } finally {
      setBusy(false)
      setLastLine('')
    }
  }

  const redesign = usePortalShell()

  const action = (
    <Button disabled={busy || pending || unavailable} onClick={() => void run()} variant="secondary">
      {busy ? copy.backupRunning : copy.backup}
    </Button>
  )

  const statusNotes = (
    <>
      {unavailable && <UnavailableNote copy={copy} />}
      {busy && lastLine && <p className="mt-2 truncate font-mono text-xs text-muted-foreground">{lastLine}</p>}
      {result && (
        <p className="mt-2 text-xs text-muted-foreground">
          {result.saved ? copy.backupSaved : copy.backupKept(result.archive)}
        </p>
      )}
    </>
  )

  if (redesign) {
    return (
      <SettingsCard>
        <ListRow
          action={action}
          below={unavailable || (busy && lastLine) || result ? statusNotes : undefined}
          description={copy.backupHelp}
          title={copy.backupTitle}
        />
      </SettingsCard>
    )
  }

  return (
    <SettingsSection icon={Archive} title={copy.backupTitle}>
      <div className="flex items-start gap-3">
        <p className="min-w-0 flex-1 text-xs text-muted-foreground">{copy.backupHelp}</p>
        {action}
      </div>
      {statusNotes}
    </SettingsSection>
  )
}

interface DiscoveryToken {
  view: 'list' | 'confirm' | 'resumed'
  org?: string
  pending: boolean
}

/** Nous sign-in and agent discovery, with the team picker a multi-team account needs. */
function useCloudAgents(
  selection: Selection | null,
  onSignedOut: () => void,
  /** A listing failed: show *message*; Retry lists *org*'s machines again (from the list view, so a
   *  listing that then succeeds leaves the error behind). */
  onError: (message: string, org?: string) => void,
  onConsent: () => void
) {
  const [agents, setAgents] = useState<DesktopCloudAgent[] | null>(null)
  const [org, setOrg] = useState<string | undefined>()
  const [orgs, setOrgs] = useState<DesktopCloudOrg[] | null>(null)

  // While confirming, a refresh may update the list underneath the panel, but never
  // replace the panel. Keep its token until a usable list arrives so Cancel can retry.
  const generation = useRef<DiscoveryToken | null>(null)
  /** True once the install's own login settled this discovery (listed, or asked for consent); a
   *  listing that failed is its message, for an error with Retry (never an empty account). */
  const viaInstallLogin = useCallback(
    async (token: DiscoveryToken): Promise<boolean | string> => {
      const install = await installLogin(cloudMachinesBridge())
      if (token !== generation.current || install.kind === 'none') {
        return token !== generation.current
      }
      if (install.kind === 'consent') {
        if (token.view === 'list') {
          onConsent()
        }
        return true
      }
      if (install.kind === 'error') {
        return install.message
      }
      generation.current = null
      setOrgs(null)
      setAgents(install.agents)
      setOrg(undefined)
      return true
    },
    [onConsent]
  )
  const discover = useCallback(
    async (orgId?: string) => {
      const token: DiscoveryToken = { org: orgId, pending: true, view: 'list' }
      generation.current = token
      try {
        // This Hermes's own Nous Portal login (Settings ▸ Providers) lists the machines and mints
        // each one's pass itself: no second sign-in. Without it, the desktop's own sign-in below.
        const install = orgId ? false : await viaInstallLogin(token)
        if (typeof install === 'string') {
          // A listing that failed is not an empty account: say so, and Retry lists again.
          if (token.view === 'list') {
            onError(install, orgId)
          }
          return
        }
        if (install) {
          return
        }
        const status = await cloudStatus()
        if (token !== generation.current) {
          return
        }
        if (!status.signedIn) {
          if (token.view === 'list') {
            onSignedOut()
          }
          return
        }

        const result = await discoverCloudAgents(orgId)
        if (token !== generation.current) {
          return
        }

        if (result.needsOrgSelection) {
          if (token.view === 'list') {
            setOrgs(result.orgs)
          }
          return
        }
        const nextOrg = result.org?.slug ?? result.org?.id ?? orgId
        if (token.view !== 'list' && nextOrg !== orgId) {
          return
        }
        generation.current = null
        setOrgs(null)
        setAgents(result.agents)
        setOrg(nextOrg)
      } catch (error) {
        if (token === generation.current && token.view === 'list') {
          onError(transferErrorMessage(error), orgId)
        }
      } finally {
        token.pending = false
        // Cancel resumed this request. Only retry if it settled without a usable list.
        if (token === generation.current && token.view === 'resumed') {
          void discover(orgId)
        }
      }
    },
    [onError, onSignedOut, viaInstallLogin]
  )

  const invalidate = useCallback(() => {
    generation.current = null
  }, [])

  useEffect(() => invalidate, [invalidate])
  useEffect(() => {
    const token = generation.current
    if (selection?.kind === 'confirm') {
      if (token) {
        token.view = 'confirm'
      }
      return
    }
    if (selection?.kind !== 'agents') {
      invalidate()
      return
    }
    if (selection.resume) {
      if (!token) {
        return
      }
      if (token.pending && token.org === selection.org) {
        token.view = 'resumed'
        return
      }
    }
    void discover(selection.org)
  }, [discover, invalidate, selection])

  return { agents, discover, org, orgs }
}

interface TransferCardProps {
  copy: Copy
  hint: string
  owner: TransferEndpoint
}

/** The done lines: how many agents arrived, which bots came over switched off and how many routines
 *  paused (when any did), which sign-ins to redo there, and any agent the cloud machine refused. */
function doneBody(copy: Copy, cloud: string, result: AgentsResult, locale: string): string {
  const list = (items: string[]) => new Intl.ListFormat(locale, { style: 'long', type: 'conjunction' }).format(items)
  const lines = [copy.doneAgents(result.created.length, cloud)]
  const bots = [...new Set(Object.values(result.messagingOff).flat())]
  const paused = Object.values(result.routinesPaused).reduce((sum, count) => sum + count, 0)
  const signIns = [...new Set(Object.values(result.signIns).flat())]

  if (bots.length) {
    lines.push(copy.botsOff(list(bots), cloud))
  }
  if (paused > 0) {
    lines.push(copy.routinesPaused(paused, cloud))
  }
  if (signIns.length) {
    lines.push(copy.signInsAgain(list(signIns), cloud))
  }
  for (const failed of result.failed) {
    lines.push(copy.notAdded(failed.name, failed.error))
  }

  return lines.join('\n\n')
}

function useOrphanRestore(selected: Phase, target?: TransferEndpoint) {
  const targets = useStore($busyTransferTargets)
  const orphan = selected.kind === 'confirm' ? targets.orphan(selected.agent, target) : undefined
  const key = orphan?.[0]
  useEffect(() => () => {
    if (key) {
      pauseRestore(key)
    }
  }, [key])
  return orphan?.[1]
}

type StoredTransfer = ReturnType<typeof $agentTransfers.get>[string]

// The unknown restore this screen shows: its own, one whose source profile is gone, or another
// profile's for the agent being confirmed. Only its own resumes the status reads closing paused.
function usePendingRestore(selected: Phase, operation?: StoredTransfer) {
  const targets = useStore($busyTransferTargets)
  const orphan = useOrphanRestore(selected, operation?.target)
  const shared = selected.kind === 'confirm' && !orphan ? targets.unknown(selected.agent, operation?.target) : undefined
  const pending = orphan ?? shared ?? operation
  useEffect(() => {
    if (!shared && pending?.status.kind === 'unknown' && pending.polling.signal.aborted) {
      void checkRestore(pending)
    }
  }, [pending, shared])
  return { detached: Boolean(orphan || shared), pending }
}

function TransferCard({ copy, hint, owner }: TransferCardProps) {
  const navigate = useNavigate()
  const { locale, t } = useI18n()
  const redesign = usePortalShell()
  const key = transferKey(transferOwner(owner))
  useEffect(() => () => pauseRestore(key), [key])
  const operation = useStore($agentTransfers, { keys: [key] })[key]
  const [selection, setSelection] = useState<Selection>({ kind: 'agents' })
  const signedOut = useCallback(() => setSelection({ kind: 'signin' }), [])
  const failed = useCallback(
    (message: string, org?: string) =>
      setSelection({
        kind: 'error',
        message: message || copy.machinesNotListed,
        retry: () => setSelection({ kind: 'agents', org })
      }),
    [copy.machinesNotListed]
  )
  const consent = useCallback(() => setSelection({ kind: 'consent' }), [])
  const cloud = useCloudAgents(operation ? null : selection, signedOut, failed, consent)
  useEffect(() => {
    if (selection.kind !== 'consent') {
      return
    }
    // The re-consent is the install's Nous sign-in; once it lands, list the machines.
    return $desktopOnboarding.listen(({ flow }) => {
      if (flow.status === 'success' && flow.provider.id === 'nous') {
        setSelection({ kind: 'agents' })
      }
    })
  }, [selection.kind])
  const openPortal = () => openExternalLink(PORTAL_AGENTS_URL)

  const [openFailed, setOpenFailed] = useState<null | string>(null)
  const backToAgents = () => {
    setOpenFailed(null)
    setSelection({ kind: 'agents', org: operation?.org ?? cloud.org })
    if (operation) {
      dismissTransfer(operation)
    }
  }

  const revert = () => {
    if (operation) {
      // Only a successful Undo drops the operation and reveals this local confirmation.
      void undoAgentTransfer(operation)
      setSelection({ agent: operation.agent, kind: 'undone' })
    }
  }

  const targets = useStore($busyTransferTargets)
  const selected: Phase = operation ? { ...operation.status, agent: operation.agent } : selection
  const { detached, pending } = usePendingRestore(selected, operation)
  const phase: Phase = pending?.status.kind === 'unknown' ? { ...pending.status, agent: pending.agent } : selected
  const target = 'agent' in phase ? phase.agent : undefined
  const activity = target && targets.activity(target, operation?.target, operation?.controller)
  const busy = activity && target && {
    backup: copy.backupRunning,
    restore: copy.stepRestore(target.name),
    undoing: copy.undoing,
    upload: copy.stepUpload
  }[activity]

  const pickFailed = useCallback(
    (message: string) => setSelection({ kind: 'error', message, retry: () => setSelection({ kind: 'agents' }) }),
    []
  )
  const pick = useAgentPick(phase.kind === 'confirm' ? phase.agent : undefined, operation?.org ?? cloud.org, owner, pickFailed)

  const signIn = () =>
    hostHas('cloudPortalLogin') ? void cloudLogin().then(backToAgents) : navigate(PROVIDER_ACCOUNTS_ROUTE)

  const views: Record<Phase['kind'], () => React.ReactNode> = {
    consent: () => (
      <ListRow
        action={<Button onClick={runCloudNousSignIn}>{copy.allowAccess}</Button>}
        description={copy.allowAccessHelp}
        title={copy.allowAccessTitle}
      />
    ),
    signin: () =>
      redesign ? (
        <ListRow
          action={<Button onClick={signIn}>{hostHas('cloudPortalLogin') ? copy.signIn : copy.openProviders}</Button>}
          description={hostHas('cloudPortalLogin') ? copy.signInHelp : copy.signInWebappHelp}
          title={copy.signInTitle}
        />
      ) : (
        <div className="flex flex-col items-start gap-2">
          <p className="text-sm font-medium">{copy.signInTitle}</p>
          <p className="text-xs text-muted-foreground">
            {hostHas('cloudPortalLogin') ? copy.signInHelp : copy.signInWebappHelp}
          </p>
          <Button onClick={signIn}>{hostHas('cloudPortalLogin') ? copy.signIn : copy.openProviders}</Button>
        </div>
      ),
    agents: () =>
      cloud.orgs ? (
        <OrgPicker copy={copy} onPick={org => void cloud.discover(org)} orgs={cloud.orgs} />
      ) : (
        <AgentList
          agents={cloud.agents}
          copy={copy}
          hint={hint}
          onOpenPortal={openPortal}
          onPick={agent => setSelection({ agent, kind: 'confirm' })}
        />
      ),
    confirm: () =>
      phase.kind === 'confirm' && (
        <AgentsPanel
          busy={busy}
          cloud={phase.agent.name}
          copy={copy}
          onCancel={operation ? backToAgents : () => setSelection({ kind: 'agents', org: cloud.org, resume: true })}
          onChange={pick.change}
          onCopy={() =>
            operation ? retryTransfer(operation, pick.choices) : startTransfer(owner, phase.agent, pick.choices, cloud.org)
          }
          rows={pick.rows}
        />
      ),
    unknown: () =>
      pending && phase.kind === 'unknown' && (
        <Outcome
          actions={[
            ...(detached ? [{ label: copy.cancel, onClick: backToAgents }] : []),
            { label: t.shell.gatewayMenu.checkAgain, onClick: () => void checkRestore(pending), primary: true }
          ]}
          body={phase.error.cause instanceof TransferTargetChanged
            ? `${copy.restoreUnknown}\n\n${t.prompts.reconnect}: ${phase.agent.name}`
            : copy.restoreUnknown}
          title={t.shell.gatewayMenu.machineStatus(phase.agent.name, t.shell.statusbar.unknown)}
        />
      ),
    working: () =>
      phase.kind === 'working' && (
        <ProgressSteps
          agent={phase.agent.name}
          copy={copy}
          fraction={phase.progress.fraction}
          line={phase.progress.line}
          onCancel={phase.progress.phase === 'restore' ? undefined : backToAgents}
          phase={phase.progress.phase}
        />
      ),
    done: () =>
      phase.kind === 'done' && (
        <Outcome
          actions={[
            {
              label: copy.startAgain,
              onClick: backToAgents
            },
            {
              disabled: Boolean(busy),
              label: copy.undo,
              onClick: revert
            },
            {
              // A failed activation stays here, with why and a Retry: it never opens the wrong agent.
              label: openFailed ? copy.retry : copy.openAgent,
              // One agent copied: open it. Several: the machine's agents, where they now sit together.
              onClick: () => {
                const [only, ...more] = phase.result.created
                const single = only !== undefined && more.length === 0
                setOpenFailed(null)
                ensureGatewayAgent(phase.target.connectionId, single ? only : phase.target.profile, {
                  rejectIfNotActivated: true
                }).then(
                  () => navigate(single ? '/' : PROFILES_ROUTE),
                  error => setOpenFailed(transferErrorMessage(error))
                )
              },
              primary: true
            }
          ]}
          body={[doneBody(copy, phase.agent.name, phase.result, locale), openFailed].filter(Boolean).join('\n\n')}
          busy={busy}
          title={copy.doneTitle}
        />
      ),
    undoing: () =>
      phase.kind === 'undoing' && <Outcome actions={[]} body={phase.line ?? copy.undoing} title={copy.undoing} />,
    undone: () =>
      phase.kind === 'undone' && (
        <Outcome
          actions={[{ label: copy.startAgain, onClick: backToAgents, primary: true }]}
          body={copy.undoneHelp(phase.agent.name)}
          title={copy.undoneTitle}
        />
      ),
    failed: () => {
      if (!operation || phase.kind !== 'failed') {
        return null
      }
      const partial = phase.action === 'transfer' && operation.points.get(phase.agent.id)
      const changed = requiresConfirmation(operation)
      const message = changed ? copy.sourceChanged : phase.error instanceof TransferTargetChanged
        ? `${t.prompts.reconnect}: ${phase.agent.name}`
        : transferErrorMessage(phase.error)
      return (
        <Outcome
          actions={[
            ...(changed ? [] : [{ label: copy.cancel, onClick: backToAgents }]),
            ...(partial ? [{ disabled: Boolean(busy), label: copy.undo, onClick: revert }] : []),
            {
              disabled: Boolean(busy),
              label: changed ? copy.startAgain : copy.retry,
              onClick: changed ? backToAgents : phase.action === 'undo' ? revert : () => retryTransfer(operation),
              primary: true
            }
          ]}
          body={partial ? `${message}\n\n${copy.partialHelp(phase.agent.name)}` : message}
          busy={busy}
          title={copy.errorTitle}
          tone="error"
        />
      )
    },
    error: () =>
      phase.kind === 'error' && (
        <Outcome
          actions={[
            { label: copy.cancel, onClick: backToAgents },
            { label: copy.retry, onClick: phase.retry, primary: true }
          ]}
          body={phase.message}
          title={copy.errorTitle}
          tone="error"
        />
      )
  }

  const signingIn = phase.kind === 'working' || phase.kind === 'confirm'

  if (redesign) {
    // "Choose the cloud machine" is the machine list's own heading, not the help's last sentence.
    // The pick step connects to the machine already (to read its agents' names): a Webapp sign-in
    // it starts must be finishable there too, not only while copying.
    return (
      <SettingsGroup description={copy.transferHelp} title={copy.transferTitle}>
        <SettingsCard>
          <PitchCard copy={copy} />
        </SettingsCard>
        <SettingsCard>
          {views[phase.kind]()}
          {signingIn && (
            <div className="global-settings-card-body pt-3">
              <WebappOauthPasteField />
            </div>
          )}
        </SettingsCard>
      </SettingsGroup>
    )
  }

  return (
    <SettingsSection icon={CloudUpload} title={copy.transferTitle}>
      <p className="mb-3 text-xs text-muted-foreground">{copy.transferHelp}</p>
      <PitchCard copy={copy} />
      {views[phase.kind]()}
      {signingIn && <WebappOauthPasteField />}
    </SettingsSection>
  )
}

/**
 * Settings ▸ Backup & Transfer. Acts on the profile Settings is editing on the active connection;
 * the mount site keys it by that owner, so a scope switch remounts it and a flow never splits.
 */
export function BackupSettings() {
  const { t } = useI18n()
  const copy = t.settings.backup
  const profile = useStore($settingsScopeProfile)
  const connectionId = useStore($activeConnectionId)
  const owner = useMemo(() => ({ connectionId, profile }), [connectionId, profile])
  const { search } = useLocation()
  const hint = useMemo(() => (new URLSearchParams(search).get(CLOUD_AGENT_PARAM) ?? '').trim(), [search])
  const transfer = transferAvailable()
  const redesign = usePortalShell()
  // Backup is also the first leg of a transfer: both copy config.yaml. Until the machine answers,
  // neither starts (Transfer's card opens a cloud sign-in on mount).
  const support = useHostSupport(profile)
  const unavailable = !support.configFile

  const transferSection = transfer
    ? unavailable
      ? redesign
        ? (
            <SettingsGroup description={copy.transferHelp} title={copy.transferTitle}>
              <SettingsCard>
                <div className="global-settings-card-body py-1">
                  <UnavailableNote copy={copy} />
                </div>
              </SettingsCard>
            </SettingsGroup>
          )
        : (
            <SettingsSection icon={CloudUpload} title={copy.transferTitle}>
              <p className="text-xs text-muted-foreground">{copy.transferHelp}</p>
              <UnavailableNote copy={copy} />
            </SettingsSection>
          )
      : support.pending
        ? null
        : <TransferCard copy={copy} hint={hint} owner={owner} />
    : null

  return (
    <SettingsContent>
      {transfer &&
        (redesign ? (
          <SettingsPageDescription>{copy.intro}</SettingsPageDescription>
        ) : (
          <p className="mb-4 pt-2 text-xs text-muted-foreground">{copy.intro}</p>
        ))}
      {redesign ? (
        <SettingsOverview>
          <BackupCard copy={copy} owner={owner} pending={support.pending} unavailable={unavailable} />
          {transferSection}
        </SettingsOverview>
      ) : (
        <>
          <BackupCard copy={copy} owner={owner} pending={support.pending} unavailable={unavailable} />
          {transferSection}
        </>
      )}
    </SettingsContent>
  )
}
