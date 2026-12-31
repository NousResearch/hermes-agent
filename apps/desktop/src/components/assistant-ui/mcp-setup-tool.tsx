'use client'

import { type ToolCallMessagePartProps, useAuiState } from '@assistant-ui/react'
import type { ConnectionTargetLaunchKind } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import {
  connectionRequestOwnsPart,
  CONNECTOR_CARD_PHASES,
  MARK_LABEL,
  reissueConnectionTarget,
  useConnectorFocusHandoff
} from '@/components/assistant-ui/connector-tool'
import { ToolFallback } from '@/components/assistant-ui/tool/fallback'
import { useConnectionOwner } from '@/components/assistant-ui/use-connection-owner'
import { WIDGET_SHELL_CLASS } from '@/components/chat/widget-shell'
import { Button } from '@/components/ui/button'
import { ConnectorCard, ConnectorRow, type ConnectorRowAction, ConnectorSummary } from '@/components/ui/connector-card'
import { SetupFormDialog } from '@/components/ui/setup-form-dialog'
import { useI18n } from '@/i18n'
import { connectorText, type McpTarget, mcpTargets } from '@/lib/connector-tools'
import { Loader2 } from '@/lib/icons'
import { signInFailureText, signInFromCard } from '@/lib/mcp-card-sign-in'
import { prettyName } from '@/lib/text'
import { cn } from '@/lib/utils'
import {
  connectionOpOf,
  type ConnectionOwner,
  type ConnectionRequest,
  type ConnectionTarget,
  type ConnectionTargetState,
  respondToConnectionRequest,
  skipRemainingTargets,
  toolConnectionRequest
} from '@/store/connection-request'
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

function readSetupAction(args: unknown): SetupAction {
  const [target] = mcpTargets('manage_connections', parseMaybeObject(args))

  return target?.action ?? 'install'
}

interface SettledTarget {
  name: string
  /** Why it did not connect; empty when nothing failed. */
  reason: string
  state: string
  tools: number
  toolsUnavailable: boolean
  update?: boolean
}

/** One quiet line under a row that did not connect. */
const SignInReason = ({ text }: { text: string }) => (
  <p
    className="break-words pl-6 text-[0.6875rem] leading-4 text-(--ui-text-tertiary)"
    data-slot="mcp-sign-in-reason"
    role="status"
  >
    {text}
  </p>
)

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

        const reason = row.state === 'not_connected' || row.state === 'failed' ? signInFailureText(row.reason) : ''

        return (
          <div className="min-w-0" key={row.name}>
            <ConnectorSummary
              connector={{ name: row.name, title }}
              detail={detail}
              status={status}
              tone={connected ? 'ok' : undefined}
            />
            {reason ? <SignInReason text={reason} /> : null}
          </div>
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
            reason: connectorText(target.detail) ?? '',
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

export const McpSetupTool = (props: ToolCallMessagePartProps) => {
  if (props.result !== undefined) {
    return <McpSetupSettled {...props} />
  }

  return <McpSetupLive {...props} />
}

const McpSetupLive = (props: ToolCallMessagePartProps) => {
  const messageRunning = useAuiState(selectMessageRunning)

  if (!messageRunning) {
    return <ToolFallback {...props} />
  }

  return <McpSetupPending {...props} />
}

function McpSetupSettled({ args, result }: ToolCallMessagePartProps) {
  const action = useMemo(() => readSetupAction(args), [args])
  const rows = useMemo(() => readSetupResult(result), [result])

  return <McpSetupSummary action={action} rows={rows} />
}

export function McpSetupPending(props: ToolCallMessagePartProps) {
  const { t } = useI18n()
  const copy = t.assistant.mcpSetup
  const view = useSessionView()
  // Use the rendering transcript's session, not the globally active one.
  const sessionId = useStore(view.$runtimeId)
  // Owner routes and hints are keyed by the stored id, not the runtime id the events carry.
  const storedId = useStore(view.$storedId)
  const opId = connectionOpOf(props.args)
  const running = props.result === undefined

  const $request = useMemo(
    () => toolConnectionRequest(sessionId, props.toolCallId, opId, running),
    [opId, props.toolCallId, running, sessionId]
  )

  const request = useStore($request)
  const action = useMemo(() => readSetupAction(props.args), [props.args])
  // The session's operation belongs to one tool call; another call's request never paints here.
  const live = connectionRequestOwnsPart(props, request)
  const owner = useConnectionOwner(storedId, live)

  // `tool.start` arrives before `connection.request`.
  if (!live || !request) {
    return (
      <div className={cn(SHELL_CLASS, 'my-1.5 flex items-center gap-2')} data-slot="connector-card">
        <Loader2 aria-hidden className="size-4 animate-spin text-(--ui-text-tertiary)" />
        <span className="text-(--ui-text-tertiary)">{TITLE[action](copy)}</span>
      </div>
    )
  }

  return <McpSetupOffer action={action} owner={owner} request={request} />
}

interface McpSetupOfferProps {
  action: SetupAction
  /** Null until the session's owner resolves; only Try again needs it, so the rest of the card works. */
  owner: ConnectionOwner | null
  request: ConnectionRequest
}

/** The card is a projection of the operation: one row per target, one verb per row, Continue below. */
export function McpSetupOffer({ action, owner, request }: McpSetupOfferProps) {
  const { t } = useI18n()
  const copy = t.assistant.mcpSetup
  const [reissuing, setReissuing] = useState<ReadonlySet<string>>(new Set())
  const unresolved = request.targets.some(target => !CONNECTOR_CARD_PHASES[target.state].resolved)
  // A resolved row is a confirmation worth keeping; dismissing now skips only the rest.
  const anyResolved = request.targets.some(target => CONNECTOR_CARD_PHASES[target.state].resolved)

  const settledRows = request.targets.map(target => ({
    name: target.name,
    reason: target.detail,
    state: target.state,
    tools: target.tools.length,
    toolsUnavailable: Boolean(target.discoveryError),
    update: target.update
  }))

  const cardAction: DisplayAction =
    request.targets.length > 0 && request.targets.every(target => target.action === 'install' && target.update)
      ? 'update'
      : action

  // A DOM handle for the focus handoff, never rendered state.
  const cardRef = useRef<HTMLDivElement | null>(null)

  useConnectorFocusHandoff(request.targets, cardRef)

  // Try again is one RPC on the open operation. An authorize target comes back with a fresh link,
  // which opens at once; install and enable simply run again and report through connection.update.
  const reissue = async (name: string): Promise<void> => {
    if (!owner) {
      return
    }

    setReissuing(current => new Set(current).add(name))

    try {
      // The re-minted link reaches the row through connection.update; the user opens it from the row.
      await reissueConnectionTarget(owner, request, name)
    } catch (error) {
      notifyError(error, copy.failed(prettyName(name)))
    } finally {
      setReissuing(current => {
        const next = new Set(current)
        next.delete(name)

        return next
      })
    }
  }

  if (request.settled) {
    return <McpSetupSummary action={action} rows={settledRows} />
  }

  return (
    <div className="my-2 grid min-w-0 max-w-lg gap-1" data-connector-offer ref={cardRef}>
      <ConnectorCard title={TITLE[cardAction](copy)}>
        {request.targets.map(target => (
          <McpSetupRow
            action={action}
            key={target.name}
            onReissue={() => void reissue(target.name)}
            owner={owner}
            reissueBlocked={!owner || reissuing.size > 0}
            reissuing={reissuing.has(target.name)}
            request={request}
            target={target}
          />
        ))}
      </ConnectorCard>
      {unresolved ? (
        <div className="px-3.5">
          <Button
            className="connector-skip"
            onClick={() => void skipRemainingTargets(request)}
            size="xs"
            variant="secondary"
          >
            {anyResolved ? t.connectors.skipRemaining : t.connectors.skip}
          </Button>
        </div>
      ) : null}
    </div>
  )
}

interface McpSetupRowProps {
  action: SetupAction
  onReissue: () => void
  owner: ConnectionOwner | null
  /** The owner has not resolved, or another row's Try again is in flight. */
  reissueBlocked: boolean
  reissuing: boolean
  request: ConnectionRequest
  target: ConnectionTarget
}

/** The row's sign-in from this window, and the one line that says why the row is not connected. */
function useRowSignIn(owner: ConnectionOwner | null, request: ConnectionRequest, target: ConnectionTarget) {
  const { t } = useI18n()
  // While this window's own link is being made; not while the user is in the browser.
  const [signingIn, setSigningIn] = useState(false)
  // Why this window's own attempt could not work; the row itself is still open for another try.
  const [problem, setProblem] = useState('')

  const signIn = async () => {
    setProblem('')
    setSigningIn(true)

    try {
      setProblem((await signInFromCard(owner, request, target, () => setSigningIn(false))) ?? '')
    } catch (error) {
      notifyError(error, t.assistant.mcpSetup.failed(prettyName(target.name)))
    } finally {
      setSigningIn(false)
    }
  }

  const reason =
    target.state === 'failed' ? signInFailureText(target.detail) : target.state === 'initiated' ? problem : ''

  return { reason, signIn, signingIn }
}

function McpSetupRow({ action, onReissue, owner, reissueBlocked, reissuing, request, target }: McpSetupRowProps) {
  const { t } = useI18n()
  const copy = t.assistant.mcpSetup
  const [setupOpen, setSetupOpen] = useState(false)
  // The operation's seq when the consent was sent; null when nothing is in flight.
  const [sentAtSeq, setSentAtSeq] = useState<null | number>(null)
  const { reason, signIn, signingIn } = useRowSignIn(owner, request, target)
  const server = target.name
  const phase = CONNECTOR_CARD_PHASES[target.state]
  const verb = rowVerb(target, action)
  const fields = target.requiredEnv

  useEffect(() => {
    if (target.state === 'connected') {
      if (!target.discoveryError) {
        setSetupOpen(false)
      }
    } else if (target.state === 'skipped') {
      setSetupOpen(false)
    }
  }, [target.discoveryError, target.state])

  // The verb stays held until the backend answers with a frame, not until the RPC returns: a second
  // click in that window would send the consent twice. The answer is any frame past the seq the
  // click saw: usually the row moves, but a partial approval (a required credential missing) leaves
  // the row where it was with a new detail, and the verb must come back for the retry. A send the
  // store refused (the operation is gone or settled under the card) sent nothing, so nothing is held.
  const sending = sentAtSeq !== null && request.seq <= sentAtSeq

  const approve = async (env?: Record<string, string>) => {
    setSentAtSeq(request.seq)

    try {
      const sent = await respondToConnectionRequest(request, {
        targets: [env ? { env, name: server, status: 'approved' } : { name: server, status: 'approved' }]
      })

      if (!sent) {
        setSentAtSeq(null)
      }
    } catch (error) {
      notifyError(error, copy.sendFailed)
      setSentAtSeq(null)
    }
  }

  const cancelSetup = async () => {
    setSetupOpen(false)

    try {
      await respondToConnectionRequest(request, { targets: [{ name: server, status: 'skipped' }] })
    } catch (error) {
      notifyError(error, copy.sendFailed)
    }
  }

  const label = VERB[displayAction(action, target.update)](copy)

  const ACTIONS = {
    approve: {
      busy: fields.length === 0 && sending,
      disabled: fields.length === 0 && sending,
      label,
      onClick: () => (fields.length > 0 ? setSetupOpen(true) : void approve())
    },
    open: {
      busy: signingIn,
      disabled: target.connectUrl === null || signingIn,
      // An install reaches this step too, so the action's verb would read "Install" twice.
      label: action === 'authorize' ? label : t.connectors.openInBrowser,
      onClick: () => void signIn()
    },
    reissue: { busy: reissuing, disabled: reissueBlocked && !reissuing, label: t.connectors.retry, onClick: onReissue },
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
        {reason ? <SignInReason text={reason} /> : null}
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
        onCancel={() => void cancelSetup()}
        onConnect={env => void approve(env)}
        onOpenBrowser={() => void signIn()}
        open={setupOpen}
        pending={sending || target.state === 'initiated'}
        problem={reason}
        server={displayServer}
        status={target.state}
        url={target.connectUrl}
      />
    </>
  )
}
