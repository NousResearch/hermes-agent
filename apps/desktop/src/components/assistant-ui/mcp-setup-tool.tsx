'use client'

import { type ToolCallMessagePartProps, useAuiState } from '@assistant-ui/react'
import type { ConnectionTargetLaunchKind } from '@hermes/shared'
import { useEffect, useMemo, useRef, useState } from 'react'

import { CONNECTOR_CARD_PHASES, MARK_LABEL, useConnectorFocusHandoff } from '@/components/assistant-ui/connector-tool'
import { ToolFallback } from '@/components/assistant-ui/tool/fallback'
import { WIDGET_SHELL_CLASS } from '@/components/chat/widget-shell'
import { Button } from '@/components/ui/button'
import { ConnectorCard, ConnectorRow, type ConnectorRowAction, ConnectorSummary } from '@/components/ui/connector-card'
import { SetupFormDialog } from '@/components/ui/setup-form-dialog'
import { useI18n } from '@/i18n'
import { connectorText, type McpTarget, mcpTargets } from '@/lib/connector-tools'
import { Loader2 } from '@/lib/icons'
import { prettyName } from '@/lib/text'
import { cn } from '@/lib/utils'
import { type ConnectOffer, runTarget, skipRemainingTargets, skipTarget } from '@/store/connect-card'
import type { ConnectionTarget, ConnectionTargetState } from '@/store/connection-target'
import { notifyError } from '@/store/notifications'

import { selectMessageRunning } from './tool/fallback-model'
import { parseMaybeObject } from './tool/fallback-model/format'

type SetupAction = McpTarget['action']
type DisplayAction = SetupAction | 'update'
type SetupCopy = ReturnType<typeof useI18n>['t']['assistant']['mcpSetup']

const displayAction = (action: SetupAction, update?: boolean): DisplayAction =>
  action === 'install' && update ? 'update' : action

const SHELL_CLASS = `${WIDGET_SHELL_CLASS} text-[length:var(--conversation-text-font-size)] text-(--ui-text-primary)`

const TITLE = {
  authorize: (copy: SetupCopy) => copy.authorizeTitle,
  disable: (copy: SetupCopy) => copy.disableTitle,
  enable: (copy: SetupCopy) => copy.enableTitle,
  install: (copy: SetupCopy) => copy.installTitle,
  remove: (copy: SetupCopy) => copy.removeTitle,
  update: (copy: SetupCopy) => copy.updateTitle
} satisfies Record<DisplayAction, (copy: SetupCopy) => string>

const VERB = {
  authorize: (copy: SetupCopy) => copy.authorizeAction,
  disable: (copy: SetupCopy) => copy.disableAction,
  enable: (copy: SetupCopy) => copy.enableAction,
  install: (copy: SetupCopy) => copy.installAction,
  remove: (copy: SetupCopy) => copy.removeAction,
  update: (copy: SetupCopy) => copy.updateAction
} satisfies Record<DisplayAction, (copy: SetupCopy) => string>

const LAUNCH_LINE = {
  remote: (copy: SetupCopy, target: string) => copy.launchRemote(target),
  stdio: (copy: SetupCopy, target: string) => copy.launchCommand(target)
} satisfies Record<ConnectionTargetLaunchKind, (copy: SetupCopy, target: string) => string>

/** The row's one verb. `approve` is the user's consent, `working` is the backend acting on it, `open`
 *  is a sign-in link the backend already minted, `reissue` asks for a fresh attempt. */
type McpVerb = 'approve' | 'none' | 'open' | 'reissue' | 'working'

const MCP_VERBS = {
  connected: 'none',
  expired: 'reissue',
  failed: 'reissue',
  initiated: 'open',
  not_connected: 'none',
  pending: 'approve',
  skipped: 'none'
} satisfies Record<ConnectionTargetState, McpVerb>

// Two states read differently per action. A pending OAuth authorize is the backend still minting the
// link, so there is nothing for the user to consent to; an authorize that replaces saved credentials
// carries their fields and reads like an install. An initiated row with a link is that link waiting
// to be opened, whatever the action: an install of an OAuth entry reaches it too. An initiated row
// with no link is the backend working.
const rowVerb = (target: ConnectionTarget, action: SetupAction): McpVerb => {
  if (action === 'authorize' && target.requiredEnv.length === 0) {
    return target.state === 'pending' ? 'none' : MCP_VERBS[target.state]
  }

  if (target.state === 'initiated') {
    return target.connectUrl ? 'open' : 'working'
  }

  return MCP_VERBS[target.state]
}

const setupAction = (target: ConnectionTarget | undefined): SetupAction =>
  target && target.action !== 'connect' && target.action !== 'reconnect' ? target.action : 'install'

function readSetupAction(args: unknown): SetupAction {
  const [target] = mcpTargets('manage_connections', parseMaybeObject(args))

  return target?.action ?? 'install'
}

interface SettledTarget {
  name: string
  state: string
  tools: number
  toolsUnavailable: boolean
  update?: boolean
}

/** A settled operation is a scaffold row per server: its state in words, then any detail it earned. */
function McpSetupSummary({ action, rows }: { action: SetupAction; rows: SettledTarget[] }) {
  const { t } = useI18n()
  const copy = t.assistant.mcpSetup
  const disconnects = action === 'disable' || action === 'remove'

  return (
    <div className="my-2 grid min-w-0 max-w-lg gap-1" data-connector-offer>
      {rows.map(row => {
        const title = prettyName(row.name)
        const succeeded = row.state === 'connected'
        const connected = succeeded && !disconnects
        const status = succeeded
          ? action === 'disable'
            ? copy.disabled(title)
            : action === 'remove'
              ? copy.removed(title)
              : t.connectors.connected
          : row.state === 'skipped'
            ? t.connectors.skipped
            : t.connectors.notConnected
        const detail = connected
          ? row.toolsUnavailable
            ? t.connectors.authorizedToolsUnavailable
            : row.tools > 0
              ? copy.toolCount(row.tools)
              : undefined
          : undefined

        return (
          <ConnectorSummary
            connector={{ name: row.name, title }}
            detail={detail}
            key={row.name}
            status={status}
            tone={connected ? 'ok' : undefined}
          />
        )
      })}
    </div>
  )
}

function readSetupResult(result: unknown): SettledTarget[] {
  const row = parseMaybeObject(result)
  const targets = Array.isArray(row.targets) ? row.targets.map(parseMaybeObject) : []

  return targets.flatMap(target => {
    const name = connectorText(target.name)

    return name
      ? [
          {
            name,
            state: connectorText(target.state) ?? '',
            tools: Number.isInteger(target.tool_count)
              ? Number(target.tool_count)
              : Array.isArray(target.tools)
                ? target.tools.length
                : 0,
            toolsUnavailable: Boolean(connectorText(target.discovery_error)),
            update: target.update === true
          }
        ]
      : []
  })
}

/** An MCP setup call without an open card: its result, or a spinner until the card arrives. */
export const McpSetupTool = (props: ToolCallMessagePartProps) =>
  props.result === undefined ? <McpSetupWaiting {...props} /> : <McpSetupSettled {...props} />

function McpSetupSettled({ args, result }: ToolCallMessagePartProps) {
  const action = useMemo(() => readSetupAction(args), [args])
  const rows = useMemo(() => readSetupResult(result), [result])

  return <McpSetupSummary action={action} rows={rows} />
}

function McpSetupWaiting(props: ToolCallMessagePartProps) {
  const { t } = useI18n()
  const messageRunning = useAuiState(selectMessageRunning)

  if (!messageRunning) {
    return <ToolFallback {...props} />
  }

  return (
    <div className={cn(SHELL_CLASS, 'my-1.5 flex items-center gap-2')} data-slot="connector-card">
      <Loader2 aria-hidden className="size-4 animate-spin text-(--ui-text-tertiary)" />
      <span className="text-(--ui-text-tertiary)">{TITLE[readSetupAction(props.args)](t.assistant.mcpSetup)}</span>
    </div>
  )
}

/** One row per target, one verb per row, Not now below. */
export function McpSetupOffer({ offer }: { offer: ConnectOffer }) {
  const { t } = useI18n()
  const copy = t.assistant.mcpSetup
  // One call sets one action for all of its servers.
  const action = setupAction(offer.targets[0])
  const unresolved = offer.targets.some(target => !CONNECTOR_CARD_PHASES[target.state].resolved)
  // A resolved row is a confirmation worth keeping; dismissing now skips only the rest.
  const anyResolved = offer.targets.some(target => CONNECTOR_CARD_PHASES[target.state].resolved)

  const cardAction: DisplayAction =
    offer.targets.length > 0 && offer.targets.every(target => target.action === 'install' && target.update)
      ? 'update'
      : action

  // A DOM handle for the focus handoff, never rendered state.
  const cardRef = useRef<HTMLDivElement | null>(null)

  useConnectorFocusHandoff(offer.targets, cardRef)

  if (offer.settled) {
    const settledRows = offer.targets.map(target => ({
      name: target.name,
      state: target.state,
      tools: target.tools.length,
      toolsUnavailable: Boolean(target.discoveryError),
      update: target.update
    }))

    return <McpSetupSummary action={action} rows={settledRows} />
  }

  return (
    <div className="my-2 grid min-w-0 max-w-lg gap-1" data-connector-offer ref={cardRef}>
      <ConnectorCard title={TITLE[cardAction](copy)}>
        {offer.targets.map(target => (
          <McpSetupRow action={action} key={target.name} offer={offer} target={target} />
        ))}
      </ConnectorCard>
      {unresolved ? (
        <div className="px-3.5">
          <Button className="connector-skip" onClick={() => skipRemainingTargets(offer)} size="xs" variant="secondary">
            {anyResolved ? t.connectors.skipRemaining : t.connectors.skip}
          </Button>
        </div>
      ) : null}
    </div>
  )
}

interface McpSetupRowProps {
  action: SetupAction
  offer: ConnectOffer
  target: ConnectionTarget
}

function McpSetupRow({ action, offer, target }: McpSetupRowProps) {
  const { t } = useI18n()
  const copy = t.assistant.mcpSetup
  const [setupOpen, setSetupOpen] = useState(false)
  const server = target.name
  const phase = CONNECTOR_CARD_PHASES[target.state]
  const verb = rowVerb(target, action)
  const fields = target.requiredEnv
  const busy = offer.busy(server)

  useEffect(() => {
    if (target.state === 'connected') {
      if (!target.discoveryError) {
        setSetupOpen(false)
      }
    } else if (target.state === 'skipped') {
      setSetupOpen(false)
    }
  }, [target.discoveryError, target.state])

  const send = (sent: boolean) => {
    if (!sent) {
      notifyError(new Error(copy.sendFailed), copy.sendFailed)
    }
  }

  const approve = (env?: Record<string, string>) => send(runTarget(offer, server, env))

  const cancelSetup = () => {
    setSetupOpen(false)
    send(skipTarget(offer, server))
  }

  const label = VERB[displayAction(action, target.update)](copy)

  const ACTIONS = {
    approve: {
      busy: fields.length === 0 && busy,
      disabled: fields.length === 0 && busy,
      label,
      onClick: () => (fields.length > 0 ? setSetupOpen(true) : approve())
    },
    open: {
      disabled: target.connectUrl === null,
      // An install reaches this step too, so the action's verb would read "Install" twice.
      label: action === 'authorize' ? label : t.connectors.openInBrowser,
      onClick: () => {
        if (target.connectUrl) {
          void window.hermesDesktop?.openExternal?.(target.connectUrl)
        }
      }
    },
    // The credentials given before are kept: a plain retry repeats them, and the form changes them.
    reissue: {
      busy,
      disabled: busy,
      label: t.connectors.retry,
      onClick: () => approve()
    },
    working: { busy: true, label, onClick: () => {} }
  } satisfies Record<Exclude<McpVerb, 'none'>, ConnectorRowAction>

  const displayServer = prettyName(server)

  const rowCue = target.discoveryError
    ? t.connectors.authorizedToolsUnavailable
    : verb === 'open'
      ? t.connectors.waiting
      : undefined

  // What approving runs or contacts, shown until the row resolves. Plain text from the backend's
  // scrubbed line: React escapes it. The backend never cuts the line, so it wraps in full; a very
  // long one scrolls inside a bounded box, and every argument stays reachable without hover.
  const launch = target.launch && !phase.resolved ? target.launch : null
  const mark = target.state === 'initiated' ? 'waiting' : phase.mark

  return (
    <>
      <ConnectorRow
        action={verb === 'none' ? undefined : ACTIONS[verb]}
        connector={{ name: server, title: displayServer }}
        cue={rowCue}
        mark={mark}
        markLabel={MARK_LABEL[mark](t.connectors)}
      >
        {launch ? (
          <p
            className="max-h-40 overflow-y-auto break-all whitespace-pre-wrap pl-[2.125rem] font-mono text-[0.6875rem] leading-4 text-(--ui-text-tertiary)"
            data-slot="mcp-launch-target"
          >
            {LAUNCH_LINE[launch.kind](copy, launch.target)}
            {launch.previous_target ? (
              <span className="block">{copy.launchPrevious(launch.previous_target)}</span>
            ) : null}
            {launch.cwd ? <span className="block">{copy.launchCwd(launch.cwd)}</span> : null}
            {launch.env?.length ? <span className="block">{copy.launchEnv(launch.env.join(', '))}</span> : null}
          </p>
        ) : null}
      </ConnectorRow>
      <SetupFormDialog
        copy={{
          cancel: t.connectors.setupCancel,
          connect: t.connectors.connect,
          openInBrowser: t.connectors.openInBrowser,
          setup: t.connectors.setup
        }}
        detail={target.detail}
        fields={fields}
        instructions={target.instructions}
        onCancel={cancelSetup}
        onConnect={approve}
        onOpenBrowser={() => {
          if (target.connectUrl) {
            void window.hermesDesktop?.openExternal?.(target.connectUrl)
          }
        }}
        open={setupOpen}
        pending={busy || target.state === 'initiated'}
        server={displayServer}
        status={target.state}
        url={target.connectUrl}
      />
    </>
  )
}
