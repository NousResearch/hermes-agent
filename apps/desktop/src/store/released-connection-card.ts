/**
 * Connect cards of a gateway released before the card protocol (v1.1.0 and older). It opens a connection operation with
 * `connection.request`, moves it with `connection.update`, lists it as `pending_connection` on a resume and takes the
 * answers as calls. Each frame becomes a card question here, so nothing past this file knows the difference.
 *
 * Without it that gateway's tool would wait ten minutes for a card this app never draws. Delete the file, its
 * callers and `OWNER_CONNECTION_VERBS` once no supported gateway sends `connection.request`.
 */

import type {
  CardAnswerResult,
  CardField,
  CardRequestParams,
  ConnectData,
  ConnectionOperationTarget,
  ServerRequest
} from '@hermes/shared'

import { translateNow } from '@/i18n'

import { $cards, dropCards, isCardSettled, openCards, parkCard } from './cards'
import { connectionOwnerFor } from './connection-owner'
import { $gateway, requestGatewayForAgent } from './gateway'
import { notifyError } from './notifications'
import { rememberServerRequest } from './server-requests'

export interface ReleasedOperation {
  /** Sent by a gateway that has cards, for its clients that draw none. This app holds that card already. */
  card_id?: null | string
  deadline_at: number
  display?: ConnectData['display']
  op_id: string
  seq: number
  settled?: boolean
  targets: ConnectionOperationTarget[]
  tool_call_id?: null | string
}

// A new sign-in link is made at the vendor before the call answers.
const CALL_TIMEOUT_MS = 45_000

const SWITCHES = ['agent_half', 'desktop_half', 'enable', 'force']
const TEXTS = ['ref', 'target_profile']

const isCatalog = (target: ConnectionOperationTarget): boolean => target.kind === 'plugin' || target.kind === 'skill'
const isDead = (target: ConnectionOperationTarget): boolean => target.state === 'failed' || target.state === 'expired'

const fieldsOf = (target: ConnectionOperationTarget): CardField[] => {
  const field = (name: string, kind: CardField['kind']): CardField => ({
    id: `${name}:${target.name}`,
    kind,
    label: name
  })

  return [
    ...(target.required_env ?? []).map(({ name, secret }) => field(name, secret ? 'secret' : 'text')),
    ...(isCatalog(target)
      ? [...SWITCHES.map(name => field(name, 'toggle')), ...TEXTS.map(name => field(name, 'text'))]
      : [])
  ]
}

export const releasedCardId = (operation: Pick<ReleasedOperation, 'op_id'>): string => `connection:${operation.op_id}`

/** The operation as the `card` frame a current gateway would have sent. */
export function releasedCard(operation: ReleasedOperation, sessionId: string): CardRequestParams {
  const held = $cards.get()[releasedCardId(operation)]
  const heldDisplay = held?.card.type === 'connect' ? held.card.data.display : null

  return {
    card: {
      data: {
        display: operation.display ?? heldDisplay,
        op_id: operation.op_id,
        targets: operation.targets
      },
      type: 'connect'
    },
    card_id: releasedCardId(operation),
    deadline_at: operation.deadline_at,
    rev: operation.seq,
    session_id: sessionId,
    state: operation.settled ? 'done' : 'open',
    tool_call_id: operation.tool_call_id ?? held?.tool_call_id,
    view: {
      actions: [
        ...operation.targets.flatMap(({ name }) => [`run:${name}`, `skip:${name}`]),
        'skip_rest',
        'say',
        'continue'
      ].map(id => ({
        id,
        label: id,
        role: id === 'continue' ? ('decline' as const) : ('secondary' as const)
      })),
      fields: operation.targets.flatMap(fieldsOf),
      title: operation.targets.map(target => target.name).join(', ') || translateNow('connectors.title')
    }
  }
}

/** That gateway has one operation open per chat, so a new one means the one before it is over. */
export const dropReplacedCards = ({ card_id, session_id }: CardRequestParams): void =>
  dropCards(
    openCards(session_id)
      .map(card => card.card_id)
      .filter(id => id.startsWith('connection:') && id !== card_id)
  )

const skippedByNotNow = (target: ConnectionOperationTarget): boolean =>
  isCatalog(target)
    ? target.state === 'pending'
    : target.state === 'initiated'
      ? target.kind === 'connector' || Boolean(target.connect_url)
      : target.state === 'pending' || isDead(target)

interface ReleasedAnswer {
  said?: boolean | string
  settled_by?: 'continue'
  targets?: { env?: Record<string, string>; name: string; status: 'approved' | 'skipped' }[]
}

type ReleasedCall =
  | ['connection.respond', { op_id: string; result: ReleasedAnswer }]
  | ['connectors.connect', { connectors: string[]; reconnect: true }]

function callFor(operation: ReleasedOperation, { action, values = {} }: CardAnswerResult): ReleasedCall {
  const respond = (result: ReleasedAnswer): ReleasedCall => ['connection.respond', { op_id: operation.op_id, result }]

  const [verb, ...rest] = (action ?? 'continue').split(':')
  const name = rest.join(':')
  const target = operation.targets.find(entry => entry.name === name)

  const env = Object.fromEntries(
    Object.entries(values).map(([id, value]) => [
      id.split(':')[0],
      value === true ? '1' : value === false ? '0' : value
    ])
  )

  switch (verb) {
    case 'run':
      return target && isDead(target) && !isCatalog(target) && Object.keys(env).length === 0
        ? ['connectors.connect', { connectors: [name], reconnect: true }]
        : respond({ targets: [{ env, name, status: 'approved' }] })

    case 'skip':
      return respond({ targets: [{ name, status: 'skipped' }] })

    case 'skip_rest': {
      const waiting = operation.targets.filter(skippedByNotNow)

      return respond(
        waiting.length > 0
          ? {
              targets: waiting.map(entry => ({
                name: entry.name,
                status: 'skipped'
              }))
            }
          : { settled_by: 'continue' }
      )
    }

    case 'say':
      return respond({ said: values.said, settled_by: 'continue' })

    default:
      return respond({ settled_by: 'continue' })
  }
}

// The answer on its way for each card: `respond` returns before the call does.
const deliveries = new Map<string, Promise<boolean>>()

/** Whether the last answer to a card reached its gateway; true at once for a card answered by a response frame. */
export const answerDelivered = (cardId: string): Promise<boolean> => deliveries.get(cardId) ?? Promise.resolve(true)

async function send(operation: ReleasedOperation, sessionId: string, answer: CardAnswerResult): Promise<boolean> {
  const [method, params] = callFor(operation, answer)
  let delivered = true

  try {
    const owner = await connectionOwnerFor(sessionId, method)
    const call = {
      ...params,
      owner: { session_id: sessionId, type: 'session' }
    }

    await (owner
      ? requestGatewayForAgent(owner.connectionId, owner.profile, method, call, CALL_TIMEOUT_MS)
      : $gateway.get()?.request(method, call))
  } catch (error) {
    delivered = false
    notifyError(error, translateNow('assistant.mcpSetup.sendFailed'))
  }

  // Such a gateway asks once. Unless a newer frame already did, the card can be answered again as it stands.
  const held = $cards.get()[releasedCardId(operation)]

  if (held && !isCardSettled(held) && held.requestId === null) {
    askReleased(operation, sessionId)
  }

  return delivered
}

type SentAnswer = Parameters<ServerRequest['respond']>[0]

/** `answerCard` is the only one to answer this request. */
const isCardAnswer = (answer: SentAnswer): answer is CardAnswerResult & SentAnswer => 'action' in answer && 'rev' in answer

export function releasedRequest(operation: ReleasedOperation, sessionId: string): ServerRequest {
  return {
    fail: () => undefined,
    id: `${releasedCardId(operation)}:${operation.seq}`,
    method: 'card',
    params: { ...releasedCard(operation, sessionId) },
    respond: answer => {
      if (isCardAnswer(answer)) {
        deliveries.set(releasedCardId(operation), send(operation, sessionId, answer))
      }

      return true
    }
  }
}

/** Hold the card without drawing a row for it (a resume projects the row itself) and return the question's id. */
export function askReleased(operation: ReleasedOperation, sessionId: string): string {
  const request = releasedRequest(operation, sessionId)

  rememberServerRequest(request)
  parkCard(releasedCard(operation, sessionId), request.id)

  return request.id
}
