import { type ReactNode, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { EmptyState } from '@/components/ui/empty-state'
import { Loader } from '@/components/ui/loader'
import type { DesktopRegistryConnection } from '@/global'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { Check, Cloud, Loader2, MoreHorizontal, Plus, RefreshCw } from '@/lib/icons'
import { notifyError } from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'

import type {
  CloudAccount,
  CloudAccountSnapshot,
  CloudMachine,
  CloudMachinesBridge,
  CloudMachinesSnapshot
} from '../../../electron/cloud-machines-types'

import { CreateMachineDialog } from './cloud-create-machine-dialog'
import { type CloudMachinesCopy, useCloudMachinesCopy } from './cloud-machines-copy'
import {
  accountTeamName,
  actionErrorMessage,
  cloudConnectionOrigins,
  cloudMachinesBridge,
  type CloudMachinesLoad,
  isSelfMachine,
  machineHealthLabel,
  machineStatusKind,
  machineStatusLabel,
  STATUS_TONE,
  useCloudMachines
} from './cloud-machines-state'
import { CloudSignInDialog, useCloudSignIn } from './cloud-sign-in-dialog'
import { ListRow, Pill, SectionHeading } from './primitives'
import { SettingsAddRow, SettingsCard, SettingsGroup } from './settings-card'

/** The gateway's account `errorCode` for a sign-in without the Hermes Cloud scope. */
const SCOPE_REQUIRED = 'cloud_scope_required'

/** Switching to a saved Cloud row: which one is live in this window, which is mid-switch, and how.
 *  `wake` (a sleeping machine) runs inside the switch, which owns the busy state and drops it once
 *  a newer choice is made (`selectConnection`'s `wake`). */
export interface CloudUseMachine {
  activeConnectionId: null | string
  connectingId: null | string
  onUse: (connectionId: string, url?: string, wake?: () => Promise<boolean>) => void
}

interface CloudMachinesSectionProps {
  bridge: CloudMachinesBridge
  load: CloudMachinesLoad
  publish: (snapshot: CloudMachinesSnapshot) => void
  retry: () => void
  /** Present on the Machines page, so a saved machine offers Use machine. */
  use?: CloudUseMachine
}

/** "Active in this window" for the live row, else Use machine. */
export function UseMachineAction({
  connectionId,
  url,
  use
}: {
  connectionId: string
  url?: string
  use: CloudUseMachine
}) {
  const copy = useCloudMachinesCopy()

  if (use.activeConnectionId === connectionId) {
    return (
      <Pill tone="primary">
        <Check className="size-3" />
        {copy.page.active}
      </Pill>
    )
  }

  return (
    <Button
      disabled={use.connectingId !== null}
      onClick={() => use.onUse(connectionId, url)}
      size="sm"
      variant="outline"
    >
      {use.connectingId === connectionId ? <Loader2 className="animate-spin" /> : null}
      {copy.page.useMachine}
    </Button>
  )
}

/**
 * The Machines page's Hermes Cloud section: one sign-in row with no account, else every account
 * the gateway holds (a person in a team) with its machines, a Create machine flow per account and
 * a way to add another account. The gateway saves the machines as connections.
 */
export function CloudMachinesSection({ bridge, load, publish, retry, use }: CloudMachinesSectionProps) {
  const copy = useCloudMachinesCopy()
  const redesign = usePortalShell()
  const signIn = useCloudSignIn(bridge, publish)
  const signingIn = signIn.state.phase !== 'closed'
  const [createFor, setCreateFor] = useState<CloudAccountSnapshot | null>(null)
  const [signOutTarget, setSignOutTarget] = useState<CloudAccount | null>(null)

  const body: ReactNode =
    load.state === 'loading' ? (
      <SettingsCard classicClassName="">
        <div className="flex justify-center py-4">
          <Loader className="size-6 text-(--ui-text-tertiary)" label={copy.loading} type="rose-curve" />
        </div>
      </SettingsCard>
    ) : load.state === 'error' || load.state === 'unreachable' ? (
      <SettingsCard classicClassName="">
        <EmptyState
          action={
            <Button onClick={retry} size="sm" variant="outline">
              {copy.retry}
            </Button>
          }
          title={load.state === 'unreachable' ? copy.noGateway : copy.loadFailed}
        />
      </SettingsCard>
    ) : load.snapshot.accounts.length === 0 ? (
      <SettingsCard classicClassName="">
        <ListRow
          action={
            <Button disabled={signingIn} onClick={() => void signIn.begin()} size="sm">
              {signingIn ? <Loader2 className="animate-spin" /> : null}
              {copy.signIn}
            </Button>
          }
          description={copy.page.signInDesc}
          title={copy.title}
        />
      </SettingsCard>
    ) : (
      <>
        {load.snapshot.accounts.map(entry => (
          <CloudAccountCard
            bridge={bridge}
            entry={entry}
            key={entry.account.id}
            onConnect={() => void signIn.begin()}
            onCreate={() => setCreateFor(entry)}
            onSignOut={() => setSignOutTarget(entry.account)}
            publish={publish}
            signingIn={signingIn}
            snapshot={load.snapshot}
            use={use}
          />
        ))}
        <SettingsCard classicClassName="mt-3">
          <AddAction disabled={signingIn} onClick={() => void signIn.begin()}>
            {copy.addAccount}
          </AddAction>
        </SettingsCard>
      </>
    )

  const dialogs = (
    <>
      <CloudSignInDialog onClose={signIn.close} onRetry={() => void signIn.begin()} state={signIn.state} />
      {createFor && <CreateMachineDialog bridge={bridge} entry={createFor} onClose={() => setCreateFor(null)} open />}
      <ConfirmDialog
        confirmLabel={copy.signOut}
        description={signOutTarget ? copy.signOutDesc(accountTeamName(signOutTarget)) : ''}
        destructive
        onClose={() => setSignOutTarget(null)}
        onConfirm={async () => {
          if (!signOutTarget) {
            return
          }

          try {
            publish(await bridge.removeAccount(signOutTarget.id))
          } catch (err) {
            notifyError(err, copy.signOutFailed)
          }
        }}
        open={Boolean(signOutTarget)}
        title={copy.signOutTitle}
      />
    </>
  )

  if (!redesign) {
    return (
      <div className="mt-8 border-t border-border/60 pt-6" data-slot="cloud-machines">
        <SectionHeading icon={Cloud} title={copy.title} />
        <p className="mb-3 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
          {copy.desc}
        </p>
        {body}
        {dialogs}
      </div>
    )
  }

  return (
    <SettingsGroup description={copy.desc} title={copy.title}>
      <div className="grid gap-3" data-slot="cloud-machines">
        {body}
      </div>
      {dialogs}
    </SettingsGroup>
  )
}

/** A list card's trailing "+ action" row in the redesign, an outline button in classic. */
function AddAction({ children, disabled, onClick }: { children: ReactNode; disabled?: boolean; onClick: () => void }) {
  const redesign = usePortalShell()

  const handle = () => {
    triggerHaptic('selection')
    onClick()
  }

  return redesign ? (
    <SettingsAddRow disabled={disabled} onClick={handle}>
      {children}
    </SettingsAddRow>
  ) : (
    <Button disabled={disabled} onClick={handle} size="sm" variant="outline">
      <Plus className="size-3.5" /> {children}
    </Button>
  )
}

interface CloudAccountCardProps {
  bridge: CloudMachinesBridge
  entry: CloudAccountSnapshot
  onConnect: () => void
  onCreate: () => void
  onSignOut: () => void
  publish: (snapshot: CloudMachinesSnapshot) => void
  signingIn: boolean
  snapshot: CloudMachinesSnapshot
  use?: CloudUseMachine
}

function CloudAccountCard({
  bridge,
  entry,
  onConnect,
  onCreate,
  onSignOut,
  publish,
  signingIn,
  snapshot,
  use
}: CloudAccountCardProps) {
  const copy = useCloudMachinesCopy()
  const { account } = entry
  const team = accountTeamName(account)
  const [refreshing, setRefreshing] = useState(false)

  const refresh = async () => {
    setRefreshing(true)

    try {
      publish(await bridge.refresh(account.id))
    } catch (err) {
      notifyError(err, copy.refreshFailed)
    } finally {
      setRefreshing(false)
    }
  }

  const source = account.source === 'install' ? copy.accountProvider : copy.accountDesktop
  const scopeRequired = entry.errorCode === SCOPE_REQUIRED

  return (
    <SettingsCard classicClassName="mt-3 rounded-lg border border-border/60 px-3 pb-3" data-account={account.id}>
      <ListRow
        action={
          <AccountMenu
            account={account}
            copy={copy}
            onRefresh={() => void refresh()}
            onSignOut={onSignOut}
            refreshing={refreshing}
            team={team}
          />
        }
        description={[account.label, source].filter(Boolean).join(' · ')}
        title={
          <span className="flex items-center gap-2">
            <Cloud aria-hidden className="size-4 shrink-0 text-muted-foreground" />
            <span className="truncate">{team}</span>
          </span>
        }
      />
      <AccountMachines bridge={bridge} copy={copy} entry={entry} publish={publish} snapshot={snapshot} use={use} />
      {!account.canConnect && (
        <ListRow
          action={
            <Button disabled={signingIn} onClick={onConnect} size="sm" variant="outline">
              {scopeRequired ? copy.signInAgain : copy.connect}
            </Button>
          }
          description={scopeRequired ? copy.scopeRequiredHint : copy.connectHint}
          title={scopeRequired ? copy.signInAgain : copy.connect}
        />
      )}
      <AddAction disabled={!account.canCreate} onClick={onCreate}>
        {copy.createMachine}
      </AddAction>
      {!account.canCreate && !scopeRequired && (
        <p className="pb-2 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
          {copy.createNeedsPermission}
        </p>
      )}
    </SettingsCard>
  )
}

function AccountMenu({
  account,
  copy,
  onRefresh,
  onSignOut,
  refreshing,
  team
}: {
  account: CloudAccount
  copy: CloudMachinesCopy
  onRefresh: () => void
  onSignOut: () => void
  refreshing: boolean
  team: string
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button aria-label={copy.accountMenu(team)} size="icon-sm" variant="ghost">
          {refreshing ? <Loader2 className="animate-spin" /> : <MoreHorizontal />}
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuItem disabled={refreshing} onSelect={onRefresh}>
          <RefreshCw />
          {copy.refresh}
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        {account.source === 'added' ? (
          <DropdownMenuItem onSelect={onSignOut} variant="destructive">
            {copy.signOut}
          </DropdownMenuItem>
        ) : (
          <DropdownMenuLabel className="max-w-64 font-normal whitespace-normal">
            {copy.providerSignOutHint}
          </DropdownMenuLabel>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

interface AccountMachinesProps {
  bridge: CloudMachinesBridge
  copy: CloudMachinesCopy
  entry: CloudAccountSnapshot
  publish: (snapshot: CloudMachinesSnapshot) => void
  snapshot: CloudMachinesSnapshot
  use?: CloudUseMachine
}

function AccountMachines({ bridge, copy, entry, publish, snapshot, use }: AccountMachinesProps) {
  const { account, error, machines, state } = entry
  // The account card's sign-in-again row already says why this listing failed.
  const stale = state === 'error' && entry.errorCode !== SCOPE_REQUIRED

  if (machines.length === 0) {
    if (state === 'idle' || state === 'loading') {
      return (
        <div className="flex justify-center py-3">
          <Loader className="size-5 text-(--ui-text-tertiary)" label={copy.loading} type="rose-curve" />
        </div>
      )
    }

    if (entry.errorCode === SCOPE_REQUIRED) {
      return null
    }

    return <EmptyState title={stale ? copy.listStale(error ?? '') : copy.noMachines} />
  }

  return (
    <>
      {stale && (
        <p className="pt-2 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)" role="status">
          {copy.listStale(error ?? '')}
        </p>
      )}
      {machines.map(machine => (
        <CloudMachineRow
          account={account}
          bridge={bridge}
          copy={copy}
          key={machine.id}
          machine={machine}
          publish={publish}
          self={isSelfMachine(machine, snapshot)}
          use={use}
        />
      ))}
    </>
  )
}

interface CloudMachineRowProps {
  account: CloudAccount
  bridge: CloudMachinesBridge
  copy: CloudMachinesCopy
  machine: CloudMachine
  publish: (snapshot: CloudMachinesSnapshot) => void
  self: boolean
  use?: CloudUseMachine
}

type MachineAction = 'none' | 'start' | 'thisDevice' | 'use'

/** A machine that must be started (woken) before it answers: stopped or asleep. */
const ASLEEP: ReadonlySet<string> = new Set(['sleeping', 'stopped'])

/** What a machine row offers, first match wins. A saved machine that is asleep offers Use
 *  machine, which wakes it first; one not saved yet offers Start. */
function machineAction(
  machine: CloudMachine,
  account: CloudAccount,
  self: boolean,
  use: CloudUseMachine | undefined
): MachineAction {
  const usable = Boolean(use && machine.connectionId && machine.dashboardUrl)
  const rules: [boolean, MachineAction][] = [
    [self, 'thisDevice'],
    [machine.missing, 'none'],
    [usable, 'use'],
    [ASLEEP.has(machineStatusKind(machine)) && account.canCreate, 'start']
  ]

  return rules.find(([when]) => when)?.[1] ?? 'none'
}

function CloudMachineRow({ account, bridge, copy, machine, publish, self, use }: CloudMachineRowProps) {
  const { locale } = useI18n()
  const [starting, setStarting] = useState(false)
  const kind = machineStatusKind(machine)
  const health = machineHealthLabel(machine, copy)

  // The user's own action is the one thing that wakes a machine: background reads never do.
  const start = async (): Promise<boolean> => {
    setStarting(true)

    try {
      await bridge.startMachine(account.id, machine.id)
      publish(await bridge.refresh(account.id))

      return true
    } catch (err) {
      notifyError(new Error(actionErrorMessage(err, copy, locale)), copy.startFailed)

      return false
    } finally {
      setStarting(false)
    }
  }

  const wakeFirst = account.canCreate && ASLEEP.has(kind)

  const rowUse: CloudUseMachine | undefined = use && {
    ...use,
    onUse: (id, url) => (wakeFirst ? use.onUse(id, url, start) : use.onUse(id, url))
  }

  const actions: Record<MachineAction, () => ReactNode> = {
    none: () => undefined,
    start: () => (
      <Button disabled={starting} onClick={() => void start()} size="sm" variant="outline">
        {starting ? <Loader2 className="animate-spin" /> : null}
        {copy.start}
      </Button>
    ),
    thisDevice: () => <Pill tone="primary">{copy.page.thisDevice}</Pill>,
    use: () =>
      rowUse && machine.connectionId ? (
        <UseMachineAction connectionId={machine.connectionId} url={machine.dashboardUrl ?? undefined} use={rowUse} />
      ) : undefined
  }

  const description = self
    ? copy.page.thisDeviceDesc
    : machine.missing
      ? copy.missing
      : machine.dashboardUrl
        ? hostOf(machine.dashboardUrl)
        : undefined

  return (
    <div data-machine={machine.id} data-self={self || undefined}>
      <ListRow
        action={actions[machineAction(machine, account, self, use)]()}
        description={description}
        title={
          <span className="flex min-w-0 flex-wrap items-center gap-2">
            <span className="truncate">{machine.name}</span>
            {!machine.missing && <Pill tone={STATUS_TONE[kind]}>{machineStatusLabel(machine, copy)}</Pill>}
            {health && <Pill tone="warn">{health}</Pill>}
            {machine.connectionId && !machine.missing && !self && !use && <Pill tone="primary">{copy.saved}</Pill>}
          </span>
        }
      />
    </div>
  )
}

function hostOf(url: string): string {
  try {
    return new URL(url).host
  } catch {
    return url
  }
}

/**
 * Everything the Saved connections section needs from Hermes Cloud, in one place: which saved
 * rows are machines Desktop saved itself, the editor's Cloud tab wiring, the Remove copy for an
 * auto-saved machine (it comes back with its account's next listing). The accounts themselves
 * are listed under the Hermes Cloud connection mode (CloudModePanel).
 */
export function useCloudRegistryWiring(
  editor: { id?: null | string; kind: string } | null,
  removeConfirmDesc: (label: string) => string,
  saved: readonly DesktopRegistryConnection[] = []
) {
  const copy = useCloudMachinesCopy()
  const bridge = cloudMachinesBridge()
  const machines = useCloudMachines(bridge)
  const snapshot = machines.load.state === 'ready' ? machines.load.snapshot : null
  const origins = useMemo(() => cloudConnectionOrigins(snapshot), [snapshot])

  const editorCloud = bridge
    ? {
        // Only a row the gateway saved itself hides the address and sign-in fields: a hand-saved row
        // the sync adopted (same URL) carries the machine's ids but stays the user's connection.
        autoSaved: Boolean(
          editor?.id && origins.has(editor.id) && saved.some(row => row.id === editor.id && row.autoDiscovered === true)
        ),
        bridge,
        load: machines.load,
        publish: machines.publish
      }
    : undefined

  const removeDescription = (target: DesktopRegistryConnection): string => {
    const origin = origins.get(target.id)

    return origin ? copy.removeAutoDesc(target.label, accountTeamName(origin.account)) : removeConfirmDesc(target.label)
  }

  return { editorCloud, origins, removeDescription }
}
