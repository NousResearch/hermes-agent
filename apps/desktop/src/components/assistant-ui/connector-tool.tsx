import type { ToolCallMessagePartProps } from '@assistant-ui/react'
import type { ConnectionTargetState } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type RefObject, useEffect, useRef, useState } from 'react'
import { useInRouterContext, useNavigate } from 'react-router'

import { accountRenameRoute } from '@/app/capabilities/connectors/data/deep-link'
import { useSessionView } from '@/app/chat/session-view'
import { sessionRoute } from '@/app/routes'
import { ToolFallback } from '@/components/assistant-ui/tool/fallback'
import { TypedAnswer } from '@/components/assistant-ui/typed-answer'
import { useConnectionOwner } from '@/components/assistant-ui/use-connection-owner'
import { SCAFFOLD_LABEL_CLASS, ScaffoldRow } from '@/components/chat/scaffold-row'
import { Button } from '@/components/ui/button'
import { ConnectorCard, ConnectorRow, type ConnectorRowMark, ConnectorSummary } from '@/components/ui/connector-card'
import { ConnectorLogo } from '@/components/ui/connector-logo'
import { useI18n } from '@/i18n'
import {
  connectorIconUrl,
  connectorText,
  connectorTitle,
  recordOf,
  toolLabels,
  toolLabelTitle
} from '@/lib/connector-tools'
import { $cards } from '@/store/cards'
import { connectOffer, type ConnectOffer, runTarget, skipRemainingTargets } from '@/store/connect-card'
import type { ConnectionOwner } from '@/store/connection-owner'
import type { ConnectionTarget } from '@/store/connection-target'
import { notifyError } from '@/store/notifications'

/** The browser leg of a connection came back through `hermes://connections/done`: show the chat whose card opened it.
 *  Nothing in the link is trusted to move a row, and the backend reads the account by itself. An operation this
 *  window holds no card for, or one that already settled, is ignored: the tab can come back long after Continue, and
 *  a stale link must not pull the user away from where they are. */
export function openConnectionDoneLink(
  op: string,
  navigate: (to: string) => void,
  storedSessionIdFor: (runtimeSessionId: string) => string
): void {
  const offer = Object.values($cards.get())
    .map(connectOffer)
    .find(entry => entry?.data.op_id === op)

  if (offer && !offer.settled) {
    navigate(sessionRoute(storedSessionIdFor(offer.sessionId)))
  }
}

/** A `manage_connections` row without an open card: what a browsed list ended with, else the call itself. */
export function ConnectorTool(props: ToolCallMessagePartProps) {
  if (recordOf(props.args).action !== 'display') {
    return <ToolFallback {...props} />
  }

  if (props.result === undefined) {
    return null
  }

  return props.isError || recordOf(props.result).error !== undefined ? (
    <ToolFallback {...props} />
  ) : (
    <ConnectorDirectoryReceipt result={props.result} />
  )
}

// A timed-out card still names what the user connected before walking away.
function receiptText(copy: ConnectorCopy['directory'], outcome: ReturnType<typeof recordOf>, added: string[]): string {
  if (added.length > 0) {
    return copy.receiptConnected(added.map(connectorTitle).join(', '))
  }

  return outcome.timed_out === true ? copy.receiptTimedOut : copy.receiptNone
}

export function ConnectorDirectoryReceipt({ result }: { result: unknown }) {
  const { t } = useI18n()
  const copy = t.connectors.directory
  const outcome = recordOf(result)

  const added = Array.isArray(outcome.newly_connected)
    ? outcome.newly_connected.flatMap(name => connectorText(name) ?? [])
    : []

  const said = connectorText(outcome.said)?.trim()

  return (
    <>
      {added.length > 0 || !said ? (
        <div data-conversation-scaffold="" data-slot="connector-directory-receipt">
          <ScaffoldRow>
            {added.map(name => (
              <ConnectorLogo
                className="size-4 rounded-[0.25rem]"
                connector={{ iconUrl: connectorIconUrl(name), name, title: connectorTitle(name) }}
                key={name}
              />
            ))}
            <span className={SCAFFOLD_LABEL_CLASS}>{receiptText(copy, outcome, added)}</span>
          </ScaffoldRow>
        </div>
      ) : null}
      {said ? <TypedAnswer text={said} /> : null}
    </>
  )
}

type ConnectorCopy = ReturnType<typeof useI18n>['t']['connectors']
type ConnectorVerb = 'none' | 'open' | 'reissue'

/** The settled row's word; the card never says why. */
interface SettledWord {
  meta: string
  tone?: 'ok'
}

interface ConnectorCardPhase {
  mark: ConnectorRowMark
  resolved: boolean
  settled: (copy: ConnectorCopy) => SettledWord
  verb: ConnectorVerb
}

const connected = (copy: ConnectorCopy): SettledWord => ({ meta: copy.connected, tone: 'ok' })
const notConnected = (copy: ConnectorCopy): SettledWord => ({ meta: copy.notConnected })
const skipped = (copy: ConnectorCopy): SettledWord => ({ meta: copy.skipped })

export const CONNECTOR_CARD_PHASES = {
  connected: { mark: 'connected', resolved: true, settled: connected, verb: 'none' },
  expired: { mark: 'failed', resolved: false, settled: notConnected, verb: 'reissue' },
  failed: { mark: 'failed', resolved: false, settled: notConnected, verb: 'reissue' },
  // A row only spins once the user has opened its link (ConnectorOffer tracks that click); before
  // then offering Connect is the whole mark. One app gets one primary action, never an empty circle.
  initiated: { mark: 'none', resolved: false, settled: notConnected, verb: 'open' },
  not_connected: { mark: 'none', resolved: false, settled: notConnected, verb: 'none' },
  pending: { mark: 'none', resolved: false, settled: notConnected, verb: 'open' },
  skipped: { mark: 'none', resolved: true, settled: skipped, verb: 'none' }
} satisfies Record<ConnectionTargetState, ConnectorCardPhase>

// A disabled verb (a working row, a waiting row with no link yet) refuses focus, and the keyboard
// would land on the document body; so the first control that can take it, else the row itself.
const FOCUSABLE_IN_ROW = 'button:not([disabled]), [href], input:not([disabled])'
// The user is typing a credential; a row moving elsewhere on the card must not take the keyboard.
const EDITABLE = 'input, textarea, select, [contenteditable]:not([contenteditable="false"])'

function focusChangedRow(card: HTMLElement, name: string): void {
  const row = [...card.querySelectorAll<HTMLElement>('[data-connector-row]')].find(
    node => node.dataset.connectorRow === name
  )

  ;(row?.querySelector<HTMLElement>(FOCUSABLE_IN_ROW) ?? row)?.focus()
}

/** Move focus to the row the backend changed. Only while the card already holds focus, and never
 *  out of a field the user is typing in — a transition the user is not looking at must not take
 *  the keyboard away from wherever they are. */
export function useConnectorFocusHandoff(
  targets: readonly ConnectionTarget[],
  cardRef: RefObject<HTMLDivElement | null>
): void {
  const seen = useRef<Map<string, ConnectionTargetState> | null>(null)
  const states = targets.map(target => `${target.name}=${target.state}`).join('|')

  // The ref holds what the last frame said, for comparison only: nothing renders from it, so it
  // cannot lag a render the way a mirrored atom would.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref
  useEffect(() => {
    const previous = seen.current
    seen.current = new Map(targets.map(target => [target.name, target.state]))

    const card = cardRef.current

    const moved = targets.find(target => {
      const before = previous?.get(target.name)

      return before !== undefined && before !== target.state
    })

    const active = document.activeElement

    if (!previous || !moved || !card?.contains(active) || active?.matches(EDITABLE)) {
      return
    }

    focusChangedRow(card, moved.name)
    // The target states are the whole input; `states` changes exactly when one of them moves.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [states])
}

export const MARK_LABEL = {
  connected: (copy: ConnectorCopy) => copy.connected,
  failed: (copy: ConnectorCopy) => copy.failed,
  none: (copy: ConnectorCopy) => copy.notConnected,
  waiting: (copy: ConnectorCopy) => copy.waiting
} satisfies Record<ConnectorRowMark, (copy: ConnectorCopy) => string>

/** Says so when a new link could not be made: the row alone goes back to how it was. */
function useRefusedRetryNotice(offer: ConnectOffer, copy: ConnectorCopy): void {
  const wasBusy = useRef<ReadonlySet<string>>(new Set())

  // Compares two frames only; nothing renders from it.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref
  useEffect(() => {
    for (const target of offer.targets) {
      if (wasBusy.current.has(target.name) && !offer.busy(target.name) && target.state === 'failed') {
        notifyError(new Error(target.detail), copy.connectErrorFor(connectorTitle(target.name)))
      }
    }

    wasBusy.current = new Set(offer.targets.map(target => target.name).filter(offer.busy))
  }, [copy, offer])
}

export function ConnectorOffer({ offer }: { offer: ConnectOffer }) {
  const { t } = useI18n()
  const copy = t.connectors
  // Rows whose link the user opened from this card. `initiated` only means a link was minted: the
  // connect-first handoff (D85) mints on the watcher's first pass, before anyone clicks, so the
  // "Waiting for your browser…" cue belongs to a row the user actually opened. Keyed by link: a new one is unopened.
  const [opened, setOpened] = useState<ReadonlySet<string>>(new Set())
  const unresolved = offer.targets.some(target => !CONNECTOR_CARD_PHASES[target.state].resolved)
  // One row already answered: dismissing now skips only what is left, keeping that confirmation.
  const anyResolved = offer.targets.some(target => CONNECTOR_CARD_PHASES[target.state].resolved)
  // A DOM handle for the focus handoff, never rendered state.
  const cardRef = useRef<HTMLDivElement | null>(null)

  useConnectorFocusHandoff(offer.targets, cardRef)
  useRefusedRetryNotice(offer, copy)

  // A settled operation is a static per-target summary: no controls, no polling, nothing live.
  if (offer.settled) {
    return (
      <div className="my-2 grid min-w-0 max-w-lg gap-1" data-connector-offer>
        {offer.targets.map(target => {
          const { meta, tone } = CONNECTOR_CARD_PHASES[target.state].settled(copy)

          return (
            <ConnectorSummary
              connector={{
                iconUrl: connectorIconUrl(target.name),
                name: target.name,
                title: connectorTitle(target.name)
              }}
              key={target.name}
              status={meta}
              tone={tone}
            />
          )
        })}
        <NamedAccountNotices targets={offer.targets} />
      </div>
    )
  }

  return (
    <div className="my-2 grid min-w-0 max-w-lg gap-1" data-connector-offer ref={cardRef}>
      <ConnectorCard title={copy.title}>
        {offer.targets.map(target => {
          const phase = CONNECTOR_CARD_PHASES[target.state]
          const busy = offer.busy(target.name)
          // The click is the only thing that turns a Connect row into a waiting one; every other row
          // keeps its own verb, so connecting one app never stalls another.
          const mark =
            (target.state === 'pending' || target.state === 'initiated') &&
            target.connectUrl !== null &&
            opened.has(target.connectUrl)
              ? 'waiting'
              : phase.mark

          const action =
            phase.verb === 'none'
              ? undefined
              : {
                  busy,
                  // A row without a minted link has nothing to open yet; every other row stays live.
                  disabled: phase.verb === 'open' && target.connectUrl === null,
                  label: phase.verb === 'open' ? copy.connect : copy.retry,
                  onClick: () => {
                    if (phase.verb === 'open' && target.connectUrl && window.hermesDesktop?.openExternal) {
                      const url = target.connectUrl
                      void window.hermesDesktop.openExternal(url)
                      setOpened(current => new Set(current).add(url))
                    }

                    if (phase.verb === 'reissue') {
                      runTarget(offer, target.name)
                    }
                  }
                }

          return (
            <ConnectorRow
              action={action}
              connector={{
                iconUrl: connectorIconUrl(target.name),
                name: target.name,
                title: connectorTitle(target.name)
              }}
              cue={mark === 'waiting' ? copy.waiting : undefined}
              key={target.name}
              mark={mark}
              markLabel={MARK_LABEL[mark](copy)}
            />
          )
        })}
      </ConnectorCard>
      <NamedAccountNotices targets={offer.targets} />
      {unresolved ? (
        <div className="px-3.5">
          <Button className="connector-skip" onClick={() => skipRemainingTargets(offer)} size="xs" variant="secondary">
            {anyResolved ? copy.skipRemaining : copy.skip}
          </Button>
        </div>
      ) : null}
    </div>
  )
}

/** One line per account Hermes named and connected; Rename opens that account's editor on the Connectors tab. */
function NamedAccountNotices({ targets }: { targets: readonly ConnectionTarget[] }) {
  const named = targets.filter(target => target.state === 'connected' && target.alias)
  // Owner routes and hints are keyed by the stored id, not the runtime id the events carry.
  const owner = useConnectionOwner(useStore(useSessionView().$storedId), named.length > 0)

  if (named.length === 0) {
    return null
  }

  return (
    <div className="grid gap-1 px-3.5" data-slot="connector-named-account">
      {named.map(target => (
        <NamedAccountNotice
          alias={target.alias ?? ''}
          connectionId={target.connectionId}
          key={target.name}
          name={target.name}
          owner={owner}
        />
      ))}
    </div>
  )
}

interface NamedAccountProps {
  alias: string
  /** The account the line is about; the Rename link goes by it, since the name can change hands. */
  connectionId: string
  name: string
  /** Null until the chat's owner resolves; only the Rename link needs it. */
  owner: ConnectionOwner | null
}

function NamedAccountNotice({ alias, connectionId, name, owner }: NamedAccountProps) {
  const { t } = useI18n()
  const inRouter = useInRouterContext()

  return (
    <p className="flex flex-wrap items-center gap-x-1.5 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-secondary)">
      {t.connectors.namedAccount(connectorTitle(name), alias)}
      {inRouter && connectionId && owner ? (
        <RenameAccountLink connectionId={connectionId} name={name} owner={owner} />
      ) : null}
    </p>
  )
}

// useNavigate() throws outside a Router; the parent mounts this only inside one.
function RenameAccountLink({
  connectionId,
  name,
  owner
}: {
  connectionId: string
  name: string
  owner: ConnectionOwner
}) {
  const { t } = useI18n()
  const navigate = useNavigate()

  return (
    <Button onClick={() => navigate(accountRenameRoute(name, connectionId, owner))} size="inline" variant="textStrong">
      {t.connectors.renameAccount}
    </Button>
  )
}

const MISSING_CALL_RESULT = { error: 'No result for this call.' }

/** Keep execution output in the standard disclosure, with one row per inner call.
 *  The gateway labels every call the tool_search bridge runs — hosted, MCP or local —
 *  so hosted-only, MCP-only and mixed batches all render the same way. */
export function ConnectorExecution(props: ToolCallMessagePartProps) {
  const labels = toolLabels(props.args)
  const output = recordOf(props.result)
  const results = Array.isArray(output.results) ? output.results : []

  if (labels.length === 0) {
    return <ToolFallback {...props} />
  }

  const input = recordOf(props.args)
  const batch = Array.isArray(input.calls) ? input.calls : [input]

  return (
    <>
      {labels.map((label, index) => {
        // A hosted batch answers one result per call; anything else answers once for the
        // whole call, and every row shows that same outcome (a rejected batch, an error).
        // A batch that answered short says so on the rows it left out.
        const item = results[index] ?? (results.length > 0 ? MISSING_CALL_RESULT : props.result)
        const result = recordOf(item)

        return (
          <ToolFallback
            {...props}
            args={recordOf(recordOf(batch[index]).arguments ?? props.args)}
            innerToolName={props.toolName === 'tool_call' ? label.name : props.toolName}
            isError={Boolean(result.error) || props.isError === true}
            key={`${props.toolCallId}:${index}`}
            result={item}
            toolCallId={`${props.toolCallId}:${index}`}
            toolName={toolLabelTitle(label)}
          />
        )
      })}
    </>
  )
}
