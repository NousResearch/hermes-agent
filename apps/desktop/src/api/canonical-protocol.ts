// Canonical session authority wire adapter, for private native dials and remote owners
// advertising session_authority in gateway.ready. Remote legacy servers keep their
// existing protocol; wire negotiation never changes the transport's auth credentials.
// Unsupported explicit semantics fail before network admission.

import { randomUuid, type ServerRequest } from '@hermes/shared'
import { isOptionWord, typedModelWords } from '@hermes/shared/slash-input'

export const CANONICAL_GATEWAY_PROTOCOL = 'hermes-gateway-v1'

/** Dial `/api/ws` or a sibling stream beside it. A local gateway's one-use ticket leaves the URL
 *  for the gateway subprotocol; a remote route keeps its own query credential. */
export function openGatewaySocket(url: string): WebSocket {
  const parsed = new URL(url)

  if (!parsed.searchParams.has('native_dial')) {
    return new WebSocket(url)
  }
  const ticket = parsed.searchParams.get('ticket')

  if (!ticket) {
    throw new Error('Native gateway requires a fresh private ticket')
  }
  parsed.searchParams.delete('ticket')

  return new WebSocket(parsed.toString(), [CANONICAL_GATEWAY_PROTOCOL, `hermes-gateway-ticket.${ticket}`])
}

export const canonicalProfile = (profile: unknown): string =>
  typeof profile === 'string' && profile ? profile : 'default'

export const canonicalSessionKey = (sessionId: unknown, profile?: unknown): string =>
  JSON.stringify([canonicalProfile(profile), sessionId])

type AdmissionObserver = (admissionId: string, status: string, submissionId?: string, sessionId?: string) => void

const admissionObservers = new Set<AdmissionObserver>()

/** Every `prompt.submit` this Desktop's canonical clients send (composer, edit and regenerate,
 *  Quick Entry, bots) reports its accepted admission here, whichever surface sent it, with the
 *  `submission_id` the send chose (how a sender finds its own admission) and the session it went to. */
export function observeCanonicalAdmissions(observer: AdmissionObserver): () => void {
  admissionObservers.add(observer)

  return () => admissionObservers.delete(observer)
}

/** Live events and retained snapshots must describe the same answerable card. */
export function canonicalPromptParams(
  kind: unknown,
  sessionId: string,
  prompt: Record<string, unknown>
): Record<string, unknown> {
  const choices = Array.isArray(prompt.choices) ? prompt.choices : []

  return kind === 'clarify'
    ? {
        session_id: sessionId,
        answers: prompt.answers,
        questions: Array.isArray(prompt.questions)
          ? prompt.questions
          : [{ qid: prompt.prompt_id, question: prompt.question, choices, multi_select: prompt.multi_select }]
      }
    : {
        session_id: sessionId,
        request_id: prompt.prompt_id,
        command: prompt.command,
        description: prompt.description,
        choices,
        allow_permanent: choices.includes('always'),
        edit: prompt.edit,
        kind: prompt.approval_kind,
        jobs: prompt.jobs,
        why: prompt.why,
        effect: prompt.effect,
        file_diff: prompt.file_diff,
        ...(typeof prompt.runs_on === 'string' ? { runs_on: prompt.runs_on } : {}),
        ...(prompt.boundary && typeof prompt.boundary === 'object' ? { boundary: prompt.boundary } : {})
      }
}

// Only the authenticated adapter can establish this renderer-side provenance;
// a JSON-RPC payload's ordinary `profile` property cannot impersonate it.
const canonicalOwners = new WeakMap<object, string>()
export const canonicalOwnerProfile = (value: object): string | undefined => canonicalOwners.get(value)

export const recordCanonicalOwner = (value: object, profile: string): void => {
  canonicalOwners.set(value, profile)
}

/** Stamp a `plugin.request` with the agent whose copy of the chat asks. The gateway names none and asks only
 *  sockets attached to the chat: attached to one agent's copy, it is that one. Attached to several with the
 *  same id nobody can tell, and the socket's own tag stays. */
export function ownPluginRequest(
  request: ServerRequest,
  attachedAs: (sessionId: string) => Set<string>,
  displayNames: ReadonlyMap<string, string>
): ServerRequest {
  const sessionId = request.method === 'plugin.request' ? request.params.session_id : undefined

  if (typeof sessionId === 'string') {
    const [profile, another] = attachedAs(sessionId)

    if (profile && !another) {
      recordCanonicalOwner(request, displayNames.get(canonicalSessionKey(sessionId, profile)) ?? profile)
    }
  }

  return request
}

// Mirrors hermes_cli/gateway_mutations.slash_mutation: the typed directives
// that are canonical mutations, not gateway-executed slash commands. `--provider`
// (and `--session`) map onto the model mutation like the picker's value; other
// model flags (--global/--once/--refresh) have no canonical mutation and stay on
// the exec path so the authority refuses them explicitly.
export function slashMutation(command: string): { operation: string; payload: Record<string, unknown> } | null {
  const [name, ...rest] = command.trim().replace(/^\/+/, '').split(/\s+/)
  const arg = rest.join(' ').trim()

  if (name === 'model') {
    const payload = typedModel(rest.join(' '))

    return payload ? { operation: 'model', payload } : null
  }

  const field = ({ branch: 'title', compress: 'focus' } as Record<string, string>)[name]

  if (!field) {
    return null
  }

  return { operation: name, payload: arg ? { [field]: arg } : {} }
}

// `<model> [--provider <id>]`, where the id may contain spaces (`kimi-k3/Trae CN`). `--session` is a no-op
// on the always session-scoped mutation; one that is `--provider`'s value stays for the parser to refuse.
// Any other option refuses the command, so it can never end up inside the model id.
function typedModel(arg: string): { model: string; provider?: string } | null {
  const words = typedModelWords(arg).filter((word, i, all) => word !== '--session' || all[i - 1] === '--provider')
  const optionAt = words.findIndex(isOptionWord)
  const model = words.slice(0, optionAt < 0 ? undefined : optionAt).join(' ')

  if (!model) {
    return null
  }

  if (optionAt < 0) {
    return { model }
  }
  const [option, provider, ...extra] = words.slice(optionAt)

  return option === '--provider' && provider && !isOptionWord(provider) && !extra.length ? { model, provider } : null
}

// The composer picker's `config.set key=model` value: `<model> --provider <id> [--session]`. The
// canonical model mutation is always session-scoped policy (the authority never rewrites
// config.yaml from it), so `--session` carries no extra meaning; any other ending has no canonical
// field and stays on config.set for the authority to refuse explicitly. The id is a listed one,
// not something typed: it is sent exactly as it is.
export function pickerModelMutation(value: unknown): { model: string; provider: string } | null {
  const pick = /^(.+) --provider ([^\s-]\S*)(?: --session)?$/s.exec(String(value ?? '').trim())

  return pick ? { model: pick[1], provider: pick[2] } : null
}

function mutationSummary(operation: string, value: Record<string, unknown>): string {
  if (operation === 'model') {
    // `/model reset` already on the configured default answers with the owner's note.
    return typeof value.note === 'string'
      ? value.note
      : `model: ${value.model}${value.provider ? ` (${value.provider})` : ''}`
  }

  if (operation === 'branch') {
    return `branch: ${value.branched_session_id}`
  }

  if (operation === 'compress') {
    return value.status === 'preview'
      ? (value.lines as string[]).join('\n')
      : `compress: ${value.target_session_id ?? value.session_id}`
  }

  return `${operation}: ok`
}

// Explicit desktop methods that travel as canonical `session.mutate`.
// `session.branch_stored` / `session.branch_whole` are legacy whole-history branches keyed by a
// stored parent id; the authority has ONE branch, a `branch` mutation on the parent, whose child
// is a local route the authority can restore (a legacy-minted child has no local policy and every
// resume on it answers not_found).

// A message-level branch (`count` = the selected prefix) keeps rows through `through_message_id`.
// Without that durable id the authority would copy the whole history, so it refuses instead.
function branchBoundary(params: Record<string, unknown>): Record<string, unknown> {
  const through = params.through_message_id

  if (typeof through === 'number' && Number.isInteger(through) && through > 0) {
    return { through_message_id: through }
  }

  if (params.count !== undefined) {
    throw new Error('This message is not saved yet; wait for it to settle, then branch from it again')
  }

  return {}
}

const RELAY_HANDLE = /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/
const RELAY_SENDER_STAMP = /^(Message from 🤖 [\s\S]+? \(@)[A-Za-z0-9_-]+(\): )/u

// The canonical `bot_relay.deliver` is a closed key set without the legacy `from_*` sender
// fields. Translate them as the legacy bridge did (tui_gateway/methods_bot_relay.py): a bot
// author keyed by the sender's connection (`delivery_turn_author`), and the message's
// `(@handle)` stamp qualified with that connection so a reply never lands on the recipient's
// own same-named bot (#103731; `<handle>@<connection>` always resolves there).
function canonicalBotDelivery(params: Record<string, unknown>): Record<string, unknown> {
  const { from_profile: rawProfile, from_handle: rawHandle, from_connection: rawConnection, ...rest } = params
  const [profile, connection] = [String(rawProfile ?? '').trim(), String(rawConnection ?? '').trim()]
  const handle = String(rawHandle ?? '')
    .trim()
    .replace(/^@/, '')

  if (!profile) {
    return rest
  }

  const author = {
    id: connection ? `bot:${connection}/${profile}` : `bot:${profile}`,
    name: handle || profile,
    is_bot: true
  }
  const qualify = typeof rest.message === 'string' && RELAY_HANDLE.test(handle) && RELAY_HANDLE.test(connection)
  const message = qualify
    ? String(rest.message).replace(RELAY_SENDER_STAMP, `$1${handle}@${connection}$2`)
    : rest.message

  return { ...rest, message, author }
}

// The legacy `prompt.submit` truncation keys (edit / regenerate / restore). The owner has no such
// keys: the cut is a revision-fenced `rewind` mutation on the user row, then a plain submit. The
// deep-cut confirm (#133716) guards the legacy sidecar's implicit cut; the owner's rewind names its
// row explicitly and the user already confirmed before Desktop sent it, so it is dropped here too.
const TRUNCATE_KEYS = [
  'confirm_truncate',
  'confirm_empty_truncate',
  'confirm_deep_truncate',
  'truncate_before_row_id',
  'truncate_before_message_id',
  'truncate_before_user_ordinal',
  'rebind_survivor_row_ids'
]

export function splitRewindSubmit(
  params: Record<string, unknown>
): { rewind: Record<string, unknown> | null; submit: Record<string, unknown> } | null {
  if (!TRUNCATE_KEYS.some(key => key in params)) {
    return null
  }
  const row = params.truncate_before_row_id
  const submit = Object.fromEntries(Object.entries(params).filter(([key]) => !TRUNCATE_KEYS.includes(key)))

  if (typeof row === 'number' && Number.isInteger(row) && row > 0) {
    return {
      rewind: {
        session_id: params.session_id,
        target_message_id: row,
        ...(params.profile !== undefined ? { profile: params.profile } : {})
      },
      submit
    }
  }

  // Only a durable row id names the owner's cut; a message id or ordinal would be a guess.
  if (
    ['truncate_before_row_id', 'truncate_before_message_id', 'truncate_before_user_ordinal'].some(key => key in params)
  ) {
    throw new Error('This message is not saved yet; wait for it to settle, then edit it again')
  }

  return { rewind: null, submit }
}

// A scheduled run's first message shows only the job's own prompt. Resent or edited, it goes back inside everything
// the run was given (session_rules/typed_ask.py::job_prompt_replay does the same for the legacy submit).
export function withJobFrame(submit: Record<string, unknown>, receipt: unknown): Record<string, unknown> {
  const target = (
    receipt as { target_message?: { content?: unknown; display_metadata?: { job_prompt?: unknown } | null } } | null
  )?.target_message

  const [content, prompt] = [target?.content, target?.display_metadata?.job_prompt]

  if (typeof content !== 'string' || typeof prompt !== 'string' || !prompt || typeof submit.text !== 'string') {
    return submit
  }
  const at = content.lastIndexOf(prompt)

  return at < 0 ? submit : { ...submit, text: content.slice(0, at) + submit.text + content.slice(at + prompt.length) }
}

// The manage_connections card's calls the owner serves for a session-owned operation (gateway/session_connections.py); any other session-owned connector call stays refused.
const OWNER_CONNECTION_VERBS = new Set([
  'connection.respond',
  'connection.sign_in',
  'connectors.operation.status',
  'connectors.operation.wake',
  'connectors.connect'
])

// `config.set` keys the owner serves (tui_gateway/contracts/canonical_projections.py::CanonicalConfigSetParams;
// gateway/session_tui_config.py), with the keys that take a `scope` (`reasoning --global`, the
// Shift+click global yolo zap).
const CANONICAL_CONFIG_KEYS = new Set([
  'busy',
  'verbose',
  'yolo',
  'model',
  'reasoning',
  'fast',
  'daybreak',
  'personality',
  'approvals.mode',
  'voice.voice_chat_mode',
  'display.message_reactions',
  'display.in_app_tips',
  'display.in_app_tours'
])

const SCOPED_CONFIG_KEYS = new Set(['reasoning', 'yolo'])

// The one guard between a Desktop producer and the owner's closed contracts: translate a legacy
// shape the owner has a canonical form for, refuse by name what it does not serve.
function canonicalProducerFrame(method: string, params: Record<string, unknown>): Record<string, unknown> {
  // Any other key, or a scope on a key without one: refuse before the wire, like Ink, instead of a
  // bare invalid_params.
  if (
    method === 'config.set' &&
    (!CANONICAL_CONFIG_KEYS.has(String(params.key)) ||
      ('scope' in params && !SCOPED_CONFIG_KEYS.has(String(params.key))))
  ) {
    throw new Error(
      `Changing ${params.key}${'scope' in params ? ` (${params.scope})` : ''} is not available on the shared gateway yet`
    )
  }

  const sessionConnector =
    method.startsWith('connect') &&
    (params.owner as { type?: unknown } | undefined)?.type === 'session' &&
    !OWNER_CONNECTION_VERBS.has(method)

  if (sessionConnector) {
    throw new Error(`${method} is not available on the shared gateway yet`)
  }

  // The owner admits identified input only. An identityless producer (session tile, quick entry,
  // bot chats) is a fresh send on every call, which is what the legacy wire did with it.
  if (method === 'prompt.submit' && !params.submission_id && !params.input_id) {
    return { ...params, submission_id: randomUuid() }
  }

  // The question id alone names it on the wire; the chat only routed and attached it (`QuestionSets`).
  if (method === 'clarify.lock') {
    const { session_id: _routed, ...lock } = params

    return lock
  }

  return method === 'bot_relay.deliver' ? canonicalBotDelivery(params) : params
}

type MutationFrame = { operation: string; payload: Record<string, unknown> }

/** The metadata edits a method names (unfenced, retained until acknowledged). `voice_chat`: the chat
 *  of a voice call the voice answered itself, named at derived authority and listed with no message. */
const METADATA_MUTATIONS: Record<string, (params: Record<string, unknown>) => MutationFrame> = {
  'session.archive': params => ({ operation: 'archive', payload: { archived: params.archived } }),
  'session.title': params => ({
    operation: 'rename',
    payload: { title: params.title, ...(params.voice_chat === true && { voice_chat: true }) }
  })
}

// The levels `hermes_constants.parse_reasoning_effort` accepts: a session `/reasoning <level>` is the
// owner's `reasoning` mutation; the display words (show/hide/full/clamp) are config.yaml writes.
const REASONING_EFFORTS = new Set([
  'none',
  'false',
  'disabled',
  'minimal',
  'low',
  'medium',
  'high',
  'xhigh',
  'max',
  'ultra',
  'persistent'
])

// Frozen-policy edits: a session-scope `/reasoning <level>` (`--global` stays the named refusal, no
// owner config-write verb) and Move to project, which re-homes the execution cwd and TERMINAL_CWD
// with the row (`session_key` names the sidebar row).
function policyEdit(
  method: string,
  params: Record<string, unknown>
): { session: unknown; operation: string; payload: Record<string, unknown> } | null {
  const effort = String(params.value ?? '')
    .trim()
    .toLowerCase()

  if (
    method === 'config.set' &&
    params.key === 'reasoning' &&
    params.scope !== 'global' &&
    REASONING_EFFORTS.has(effort)
  ) {
    return { session: params.session_id, operation: 'reasoning', payload: { effort } }
  }

  // The composer's folder picker on an open chat (main's session.cwd.set) is the same re-home.
  if (method === 'session.cwd.set') {
    return { session: params.session_id, operation: 'workspace', payload: { cwd: params.cwd } }
  }

  return method === 'session.workspace.move'
    ? { session: params.session_key, operation: 'workspace', payload: { cwd: params.cwd } }
    : null
}

// The owner's typed refusal payload: its reason code and the fences it names. Anything may be thrown
// (a transport error, the RPC error, the owner's refusal), so each field is narrowed, never cast.
function refusalData(error: unknown): { reason?: unknown; revision?: unknown; execution_generation?: unknown } {
  const data = error && typeof error === 'object' && 'data' in error ? error.data : undefined

  if (!data || typeof data !== 'object') {
    return {}
  }

  return {
    reason: 'reason' in data ? data.reason : undefined,
    revision: 'revision' in data ? data.revision : undefined,
    execution_generation: 'execution_generation' in data ? data.execution_generation : undefined
  }
}

/** The owner refused an edit's fences, not its value: another edit of the chat landed first. */
export function isFenceRefusal(error: unknown): boolean {
  const { reason } = refusalData(error)

  return reason === 'revision_conflict' || reason === 'stale_generation'
}

// Desktop methods that become `session.mutate` once prepareMutation chose an operation.
const POLICY_EDIT_METHODS = new Set(['slash.exec', 'config.set', 'session.workspace.move', 'session.cwd.set'])
const BRANCH_METHODS = new Set(['session.branch', 'session.branch_stored', 'session.branch_whole'])
// Value-setting mutations: re-applying one is harmless, so a later acknowledged edit retires it.
const VALUE_OPERATIONS = new Set(['rename', 'archive', 'model', 'reasoning', 'workspace'])
// `session.model`: a whole canonical model selection (model / provider / reasoning) plus the owner's
// token, as the owner asked it (a deferred pick's confirmation): the same request the TUI resends.
const MUTATION_METHODS = new Set([
  'session.title',
  'session.archive',
  'session.compress',
  'session.rewind',
  'session.model',
  ...BRANCH_METHODS
])

export class CanonicalDesktopProtocol {
  private creates = new Map<string, string>()
  private revisions = new Map<string, number>()
  private mutations = new Map<string, Record<string, unknown>>()
  // [owner, operation] → request id of the newest model / reasoning edit. Not `mutations`: the answer to an
  // earlier edit retires that record while the newer request is still on its way.
  private newestEdits = new Map<string, unknown>()
  private generations = new Map<string, number>()
  private prompts = new Map<string, Record<string, unknown>>()
  // admission_id → generation of a turn the authority recovered as `unknown`
  // (owner died mid-turn). Only these rows may be acknowledged, and only with
  // the generation the authority stamped on them, never the live one.
  private unknownAdmissions = new Map<
    string,
    { session_id: string; profile: string; generation: number; held: boolean }
  >()
  private pendingWatermarks = new Map<string, { epoch: string; sequence: number }>()
  // [owner, model payload] → the owner's one-time token from a `confirmation_required` model
  // answer (a guarded target: cost / data policy / large context; nothing was written). The
  // dialog's resend (`confirm_expensive_model: true`, the legacy handshake every Desktop surface
  // speaks) carries it as `payload.confirm`. It is spent by the owner's ANSWER to that resend,
  // not by sending it: until an answer (applied, refused, re-refused with a fresh token) arrives,
  // `sent` keeps the token so a retry after a lost reply re-sends the exact same token-bearing
  // request (same retained request id) instead of a new unconfirmed mutation. A re-refusal
  // replaces it with an unsent token, so it is never auto-confirmed.
  private modelConfirmations = new Map<string, { token: string; sent: boolean }>()

  executionGeneration(sessionId: unknown, profile?: unknown): number | undefined {
    return this.generations.get(canonicalSessionKey(sessionId, profile))
  }

  failure(params: Record<string, unknown>, error: unknown) {
    const { reason } = refusalData(error)

    // The owner answered (a typed refusal): the confirmed request's outcome is known. A transport
    // failure carries no reason; its outcome is unknown and the token stays for the exact retry.
    if (typeof reason === 'string') {
      this.settleModelConfirmation(params)
    }

    // Any typed refusal of a rewind wrote nothing. A derived /undo or /retry is retained by operation
    // alone, so keeping the refused request would resend it for every later /undo instead of deriving.
    if (typeof reason === 'string' && params.operation === 'rewind') {
      this.forgetMutation(params)
    }

    // A typed busy refusal of a rewind, a move or a branch wrote nothing either; the retry is a new
    // request at the new revision. A compression lock is the only busy a branch can still meet, and
    // it must not pin the retained mutation.
    if (
      reason !== 'revision_conflict' &&
      reason !== 'stale_generation' &&
      !(reason === 'session_busy' && ['rewind', 'workspace', 'branch'].includes(params.operation as string))
    ) {
      return
    }

    // A confirmed fence refusal did not mutate. Ambiguous transport failures keep
    // the original revision/id so a retry cannot overwrite another user's edit.
    this.forgetMutation(params)

    // The owner names its CURRENT fences on a mutation's refusal: adopt them so the next attempt
    // presents them. A refused turn control (Stop, steer, redirect, prompt answer) names its own
    // fence too, but adopting that one would move a cache no turn announcement backs, so the very
    // next control would present a generation the client never saw.
    if (typeof params.operation !== 'string') {
      return
    }
    const { revision, execution_generation } = refusalData(error)
    const owner = canonicalSessionKey(params.session_id, params.profile)

    // An older request's refusal can arrive after a newer edit committed: never move the fences backwards.
    if (typeof revision === 'number' && revision > (this.revisions.get(owner) ?? -1)) {
      this.revisions.set(owner, revision)
    }

    if (typeof execution_generation === 'number' && execution_generation > (this.generations.get(owner) ?? -1)) {
      this.generations.set(owner, execution_generation)
    }
  }

  // A fence refusal that named the owner's current fences is retried once at them: re-applying a value pick
  // (model / reasoning) is harmless, and a refused mutation wrote nothing. A branch retries only on
  // `revision_conflict` WHEN both fences agree it did not move: the owner's refusal names the same execution
  // generation the request fenced and our cache still holds it, so no `/reset` or `/compress` re-pointed the
  // transcript and the copied prefix still exists; a refused fence naming another generation (or none at all)
  // means it may not.
  // Only while no newer edit of the same kind was made: re-preparing an older one would undo that pick.
  retryableFence(params: Record<string, unknown>, error: unknown): boolean {
    const { reason, revision, execution_generation } = refusalData(error)
    const owner = canonicalSessionKey(params.session_id, params.profile)

    if (typeof revision !== 'number') {
      return false
    }

    if (params.operation === 'branch') {
      const current = [...this.mutations.values()].some(mutation => mutation.request_id === params.request_id)

      return (
        current &&
        reason === 'revision_conflict' &&
        typeof execution_generation === 'number' &&
        execution_generation === params.expected_generation &&
        this.generations.get(owner) === execution_generation
      )
    }

    return (
      isFenceRefusal(error) && this.newestEdits.get(JSON.stringify([owner, params.operation])) === params.request_id
    )
  }

  // An edit of the chat `session_id` names that travels as `session.mutate` at its cached fences.
  editsSession(method: string, params: Record<string, unknown>): boolean {
    if (method === 'slash.exec') {
      return slashMutation(String(params.command ?? '')) !== null
    }

    if (method === 'config.set' && params.key === 'model') {
      return pickerModelMutation(params.value) !== null
    }

    return (
      method === 'session.branch' ||
      (MUTATION_METHODS.has(method) && !BRANCH_METHODS.has(method)) ||
      policyEdit(method, params)?.session !== undefined
    )
  }

  // Wire method for a prepared request: composer metadata, branch and the
  // typed `/model <name>` / `/branch [title]` / `/compress [focus]` directives
  // and the dedicated compress action all travel as canonical `session.mutate`;
  // everything else keeps its name.
  wire(method: string, prepared: Record<string, unknown> = {}): string {
    if (MUTATION_METHODS.has(method)) {
      return 'session.mutate'
    }

    // The warm-cache re-attach: canonical attach is `session.resume`, which
    // rebinds the live event transport and returns the same snapshot shape.
    if (method === 'session.activate') {
      return 'session.resume'
    }

    return POLICY_EDIT_METHODS.has(method) && typeof prepared.operation === 'string' ? 'session.mutate' : method
  }

  // `derived`: the payload was derived from a snapshot (a typed /undo or /retry names the Nth newest user
  // turn). Keyed by operation alone, as Ink's mutateCanonical and the classic PreparedMutations do: a
  // retry after a lost reply re-presents the original target, never one re-derived from a transcript the
  // first attempt already rewound.
  private retainedMutation(
    sessionId: unknown,
    profile: unknown,
    operation: string,
    payload: Record<string, unknown>,
    withGeneration: boolean,
    derived = false,
    pinned?: { generation?: unknown; revision?: unknown }
  ): Record<string, unknown> {
    const owner = canonicalSessionKey(sessionId, profile)
    const key = JSON.stringify([owner, operation, derived ? null : payload])
    this.retireMutations(owner, key)
    const retained = this.mutations.get(key)

    if (retained) {
      return retained
    }
    // A derived target's fences are the ones its snapshot was read under (the metadata-only resume), never
    // whatever a later WS event moved the shared cache to.
    const revision = typeof pinned?.revision === 'number' ? pinned.revision : this.revisions.get(owner)

    if (revision === undefined) {
      throw new Error('Session revision unavailable; reopen the session before editing metadata')
    }
    const generation = typeof pinned?.generation === 'number' ? pinned.generation : this.generations.get(owner)

    if (withGeneration && generation === undefined) {
      throw new Error('Session execution identity unavailable; reconnect before this command')
    }

    const mutation: Record<string, unknown> = {
      session_id: sessionId,
      request_id: randomUuid(),
      expected_revision: revision,
      ...(withGeneration ? { expected_generation: generation } : {}),
      operation,
      payload
    }

    this.mutations.set(key, mutation)

    if (operation === 'model' || operation === 'reasoning') {
      this.newestEdits.set(JSON.stringify([owner, operation]), mutation.request_id)
    }

    return mutation
  }

  prepare(method: string, params: Record<string, unknown>): Record<string, unknown> {
    const prepared = this.preparePayload(method, params)

    // Routing belongs to the envelope, independently of the canonical payload.
    // Creation applies its own default-profile normalization.
    return method !== 'session.create' && params.profile !== undefined
      ? { ...prepared, profile: params.profile }
      : prepared
  }

  private fencedMutation(
    method: string,
    params: Record<string, unknown>,
    fenced: { operation: string; payload: Record<string, unknown> }
  ): Record<string, unknown> {
    // An edit / regenerate / restore names its target explicitly; a typed /undo or /retry derives it.
    const derived = method === 'session.rewind' && params.derived_target === true

    // A replay-only probe only ever re-presents the retained rewind (localAnswer handles the rest).
    if (derived && params.replay_only === true && !this.retainsDerivedRewind(params.session_id, params.profile)) {
      throw new Error('No retained rewind to replay')
    }

    return this.retainedMutation(
      params.session_id,
      params.profile,
      fenced.operation,
      fenced.payload,
      true,
      derived,
      derived ? { generation: params.expected_generation, revision: params.expected_revision } : undefined
    )
  }

  // A typed /undo or /retry whose reply was lost is still retained for its exact retry.
  private retainsDerivedRewind(sessionId: unknown, profile: unknown): boolean {
    return this.mutations.has(JSON.stringify([canonicalSessionKey(sessionId, profile), 'rewind', null]))
  }

  // A request this protocol answers without the owner, or undefined. A replay-only /undo or /retry
  // probe with no retained rewind owes nothing: no request is sent, and the command derives its target.
  localAnswer(method: string, params: Record<string, unknown>): Record<string, unknown> | undefined {
    if (
      method === 'session.rewind' &&
      params.replay_only === true &&
      !this.retainsDerivedRewind(params.session_id, params.profile)
    ) {
      return { session_id: params.session_id, status: 'nothing', rewound_count: 0 }
    }

    return undefined
  }

  // Drop the retained request the owner answered: its outcome is known, so no retry may resend it.
  private forgetMutation(params: Record<string, unknown>) {
    for (const [key, mutation] of this.mutations) {
      if (mutation.request_id === params.request_id) {
        this.mutations.delete(key)
      }
    }
  }

  // Only a session's very next control may retry an ambiguous one: any other verb retires the rest.
  private retireMutations(owner: string, keep?: string) {
    for (const key of [...this.mutations.keys()]) {
      if (key !== keep && JSON.parse(key)[0] === owner) {
        this.mutations.delete(key)
      }
    }
  }

  private preparePayload(method: string, params: Record<string, unknown>): Record<string, unknown> {
    const mutation = this.prepareMutation(method, params)

    if (mutation) {
      return mutation
    }

    if (method === 'prompt.submit') {
      this.retireMutations(canonicalSessionKey(params.session_id, params.profile))
    }

    if (method === 'session.create') {
      return this.prepareCreate(params)
    }

    if (method === 'session.activate') {
      return {
        session_id: params.session_id,
        source: 'desktop',
        ...(typeof params.omit_messages === 'boolean' ? { omit_messages: params.omit_messages } : {}),
        ...(params.profile ? { profile: params.profile } : {})
      }
    }

    // N93: a watch window's legacy `lazy` attach is not in the owner's resume contract (the owner
    // holds the agent; nothing to defer). It skipped the REST prefetch, so it takes the transcript.
    if (method === 'session.resume' && 'lazy' in params) {
      const { lazy: _lazy, ...resume } = params

      return { ...resume, source: 'desktop', omit_messages: false }
    }

    // The owner adds the REST history's display fields to the transcript of a resume that names Desktop.
    if (method === 'session.resume' && !params.omit_messages) {
      return { ...params, source: 'desktop' }
    }

    if (method === 'session.interrupt' || method === 'session.redirect' || method === 'session.steer') {
      const generation =
        params.execution_generation ?? this.generations.get(canonicalSessionKey(params.session_id, params.profile))

      if (typeof generation !== 'number') {
        throw new Error('Session execution identity unavailable; reconnect before controlling this turn')
      }

      return { ...params, session_id: params.session_id, execution_generation: generation }
    }

    if (method === 'prompt.resolve_unknown' || method === 'prompt.recheck_detached_hold') {
      return this.prepareUnknownTurn(method, params)
    }

    if (method === 'approval.respond' || method === 'clarify.respond') {
      return this.preparePromptResponse(method, params)
    }

    return canonicalProducerFrame(method, params)
  }

  // Metadata, branch and typed slash directives that travel as canonical `session.mutate`; null otherwise.
  private prepareMutation(method: string, params: Record<string, unknown>): Record<string, unknown> | null {
    const metadata = METADATA_MUTATIONS[method]?.(params)

    if (metadata) {
      return this.retainedMutation(params.session_id, params.profile, metadata.operation, metadata.payload, false)
    }

    // Branch and compress fence the execution generation like the slash directives.
    const fenced = (
      {
        'session.branch': () => ({ operation: 'branch', payload: branchBoundary(params) }),
        'session.compress': () => ({
          operation: 'compress',
          payload: params.focus_topic ? { focus: String(params.focus_topic) } : {}
        }),
        'session.rewind': () => ({ operation: 'rewind', payload: { target_message_id: params.target_message_id } })
      } as Record<string, () => { operation: string; payload: Record<string, unknown> }>
    )[method]?.()

    if (fenced) {
      return this.fencedMutation(method, params, fenced)
    }

    if (method === 'session.model') {
      const payload = {
        ...(params.payload as Record<string, unknown>),
        ...(typeof params.confirm === 'string' ? { confirm: params.confirm } : {})
      }

      return this.retainedMutation(params.session_id, params.profile, 'model', payload, true)
    }

    if (method === 'session.branch_stored' || method === 'session.branch_whole') {
      // The stored-parent form names the parent as `parent_session_id`; the live form as `session_id`.
      const parent = params.parent_session_id ?? params.session_id
      const payload = typeof params.title === 'string' && params.title ? { title: params.title } : {}

      return this.retainedMutation(parent, params.profile, 'branch', payload, true)
    }

    const policy = policyEdit(method, params)

    if (policy) {
      return this.retainedMutation(policy.session, params.profile, policy.operation, policy.payload, true)
    }

    if (method === 'config.set' && params.key === 'model') {
      const pick = pickerModelMutation(params.value)

      if (pick) {
        return this.retainedMutation(
          params.session_id,
          params.profile,
          'model',
          this.confirmedModel(params, pick),
          true
        )
      }
    }

    if (method === 'slash.exec') {
      const directive = slashMutation(String(params.command ?? ''))

      if (directive) {
        const payload =
          directive.operation === 'model' ? this.confirmedModel(params, directive.payload) : directive.payload

        return this.retainedMutation(params.session_id, params.profile, directive.operation, payload, true)
      }
    }

    return null
  }

  private modelConfirmationKey(params: Record<string, unknown>, payload: Record<string, unknown>): string {
    const { confirm: _token, ...target } = payload

    return JSON.stringify([canonicalSessionKey(params.session_id, params.profile), target])
  }

  // A user-confirmed resend of a guarded model target presents the owner's token. While that
  // confirmed request's outcome is unknown (reply lost), any retry of the same target is the same
  // confirmed intent and re-sends it verbatim: the token is part of the retained mutation's key,
  // so the retry keeps its request id and the owner resolves it as an exact retry.
  private confirmedModel(params: Record<string, unknown>, payload: Record<string, unknown>): Record<string, unknown> {
    const key = this.modelConfirmationKey(params, payload)
    const confirmation = this.modelConfirmations.get(key)

    if (!confirmation || !(params.confirm_expensive_model || confirmation.sent)) {
      return payload
    }
    confirmation.sent = true

    return { ...payload, confirm: confirmation.token }
  }

  // The owner answered a token-bearing model request: that token is spent.
  private settleModelConfirmation(params: Record<string, unknown>): void {
    const payload = params.payload as Record<string, unknown> | undefined

    if (params.operation !== 'model' || typeof payload?.confirm !== 'string') {
      return
    }
    const key = this.modelConfirmationKey(params, payload)

    if (this.modelConfirmations.get(key)?.token === payload.confirm) {
      this.modelConfirmations.delete(key)
    }
  }

  // The composer's per-session create options in the owner's create contract: the effort is the
  // frozen launch `reasoning`; a manual model pick keeps its `provider`; the speed pick is `service_tier` (main: an explicit tier wins, Fast
  // pins priority, Normal pins normal over a profile tier, omitted inherits); `cwd_explicit` is the
  // provenance that lets a named profile's own workspace beat an inherited cwd.
  private prepareCreate(input: Record<string, unknown>): Record<string, unknown> {
    // `room_plumbing` is the serve socket's flag for a room member session: it only skips the stored
    // runtime overrides (serve's agent_factory), which the owner calls `follow_profile_config`. It
    // does not imply hidden there, so `hidden` stays whatever the caller sent.
    const { reasoning_effort: effort, fast, service_tier: picked, room_plumbing: roomPlumbing, ...params } = input
    const tier =
      typeof picked === 'string' && picked ? picked : fast === true ? 'priority' : fast === false ? 'normal' : undefined

    if (roomPlumbing === true) {
      params.follow_profile_config = true
    }

    if (typeof effort === 'string' && effort) {
      params.reasoning = effort
    }

    if (tier) {
      params.service_tier = tier
    }

    if (typeof params.cwd_explicit !== 'boolean') {
      delete params.cwd_explicit
    }

    if (typeof params.project_id !== 'string' || !params.project_id.trim()) {
      delete params.project_id
    }

    const allowed = new Set([
      'request_id',
      'source',
      'cwd',
      'model',
      'provider',
      'toolsets',
      'reasoning',
      'profile',
      'cols',
      'title',
      'hidden',
      'follow_profile_config',
      'service_tier',
      'cwd_explicit',
      'project_id'
    ])
    const unsupported = Object.keys(params).filter(key => !allowed.has(key))

    if (unsupported.length) {
      throw new Error(`Canonical gateway does not support explicit session options: ${unsupported.join(', ')}`)
    }

    // RT-26: the picked profile always rides, `default` included: a socket launched as a named
    // profile (active-profile.json) reads an omitted profile as its own launch profile.
    const result = Object.fromEntries(
      Object.entries(params).filter(
        ([key, value]) =>
          [
            'request_id',
            'cwd',
            'model',
            'provider',
            'toolsets',
            'reasoning',
            'title',
            'hidden',
            'follow_profile_config',
            'service_tier',
            'cwd_explicit',
            'project_id'
          ].includes(key) ||
          (key === 'profile' && typeof value === 'string' && value !== '')
      )
    )

    const key = JSON.stringify(result)
    const requestId = params.request_id ?? this.creates.get(key) ?? randomUuid()
    this.creates.set(key, String(requestId))

    return { ...result, request_id: requestId, source: 'gui' }
  }

  /** Who raised a prompt this client saw, while the authority has not settled it: survives a redial. */
  promptOwner(id: string, route: unknown): { sessionId: string; profile: string } | undefined {
    const exact = this.prompts.get(canonicalSessionKey(id, route))
    const matches = exact ? [exact] : [...this.prompts.values()].filter(prompt => prompt.prompt_id === id)

    // An id cached under several profiles with no route to pick one is ambiguous: refuse to guess.
    if (matches.length !== 1 || typeof matches[0].session_id !== 'string') {
      return undefined
    }

    return { sessionId: matches[0].session_id, profile: canonicalProfile(matches[0].profile) }
  }

  private preparePromptResponse(method: string, params: Record<string, unknown>): Record<string, unknown> {
    const id = String(params.prompt_id ?? params.request_id ?? '')
    const prompt = this.prompts.get(canonicalSessionKey(id, params.profile))
    const sessionId = params.session_id ?? prompt?.session_id

    if (
      !prompt ||
      prompt.session_id !== sessionId ||
      prompt.profile !== canonicalProfile(params.profile) ||
      prompt.execution_generation !== this.generations.get(canonicalSessionKey(sessionId, params.profile))
    ) {
      throw new Error('Prompt is stale or unavailable; reconnect before responding')
    }

    const field = method === 'approval.respond' ? 'choice' : 'answer'
    // Only a prompt that lists its jobs takes `include`: the gateway refuses any other extra field.
    const include =
      method === 'approval.respond' && Array.isArray(prompt.jobs) && Array.isArray(params.include)
        ? { include: params.include }
        : {}

    return {
      session_id: sessionId,
      execution_generation: prompt.execution_generation,
      prompt_id: id,
      [field]: params[field],
      ...include
    }
  }

  private prepareUnknownTurn(method: string, params: Record<string, unknown>): Record<string, unknown> {
    const lost = this.unknownAdmissions.get(canonicalSessionKey(params.admission_id, params.profile))

    if (!lost || lost.session_id !== params.session_id || lost.profile !== canonicalProfile(params.profile)) {
      throw new Error('Admission is not an unknown lost turn; reopen the session before acknowledging')
    }
    if (lost.held !== (method === 'prompt.recheck_detached_hold')) {
      throw new Error('The unknown turn changed; reopen the chat')
    }

    return { session_id: params.session_id, admission_id: params.admission_id, execution_generation: lost.generation }
  }

  private reconcileUnknownAdmissions(
    sid: string,
    profile: string,
    pending: Array<Record<string, unknown>>,
    epoch: unknown,
    sequence: unknown
  ): void {
    // Releasing a hold does not bump the turn's generation. Order resume answers and
    // live pending frames just as the queue does, so a replay cannot swap its action.
    if (typeof epoch === 'string' && epoch && typeof sequence === 'number' && Number.isFinite(sequence)) {
      const owner = canonicalSessionKey(sid, profile)
      const latest = this.pendingWatermarks.get(owner)

      if (latest?.epoch === epoch && sequence < latest.sequence) {
        return
      }
      this.pendingWatermarks.set(owner, { epoch, sequence })
    }

    for (const [id, lost] of this.unknownAdmissions) {
      if (lost.session_id === sid && lost.profile === profile) {
        this.unknownAdmissions.delete(id)
      }
    }

    for (const row of pending) {
      if (
        row?.status === 'unknown' &&
        typeof row.admission_id === 'string' &&
        typeof row.execution_generation === 'number'
      ) {
        this.unknownAdmissions.set(canonicalSessionKey(row.admission_id, profile), {
          session_id: sid,
          profile,
          generation: row.execution_generation,
          held: Boolean(row.detached_hold)
        })
      }
    }
  }

  // Turns advance the CAS revision without a session.updated event; the pending session.info fanout
  // is where a viewer learns the value its next mutation must present. N91: another viewer's
  // committed mutation broadcasts its receipt as session.updated: adopt it monotonically (a
  // replayed older receipt never rewinds) and settle this viewer's superseded retained edits.
  private adoptEventRevision(type: string, sid: string, profile: string, payload: Record<string, unknown>): void {
    const owner = canonicalSessionKey(sid, profile)
    const revision = payload.revision

    if (typeof revision !== 'number') {
      return
    }

    if (type === 'session.info') {
      this.revisions.set(owner, revision)
    }

    if (
      type === 'session.updated' &&
      (payload.session_id ?? sid) === sid &&
      revision > (this.revisions.get(owner) ?? -1)
    ) {
      this.revisions.set(owner, revision)
      this.retireSupersededMutations({ session_id: sid, profile }, revision)
    }
  }

  event(event: {
    type: string
    session_id?: string
    profile?: string
    execution_generation?: unknown
    payload?: unknown
    replay_epoch?: unknown
    seq?: unknown
  }) {
    const payload = event.payload as Record<string, unknown> | undefined

    if (!payload || !event.session_id) {
      return
    }
    const sid = event.session_id
    const profile = canonicalProfile(event.profile)
    const owner = canonicalSessionKey(sid, profile)

    if (Array.isArray(payload.pending)) {
      payload.pending_submissions = payload.pending.map(row => ({ ...row, user: row.text }))
    }

    const generation = event.execution_generation ?? payload.execution_generation

    if (typeof generation === 'number') {
      const current = this.generations.get(owner) ?? -1

      if (generation < current) {
        return
      }
      this.generations.set(owner, generation)
    }

    // C20: only a frame that passed the generation fence may retire a live Discard action.
    if (Array.isArray(payload.pending)) {
      this.reconcileUnknownAdmissions(sid, profile, payload.pending, event.replay_epoch, event.seq)
    }

    this.adoptEventRevision(event.type, sid, profile, payload)

    // A pick deferred during a turn asked at the boundary (a guarded target): keep the owner's token, so
    // the user's confirmed resend of that target carries it exactly like an idle pick's confirmation.
    if (
      event.type === 'session.updated' &&
      payload.operation === 'model' &&
      payload.status === 'confirmation_required' &&
      typeof payload.confirm === 'string' &&
      payload.payload &&
      typeof payload.payload === 'object'
    ) {
      this.modelConfirmations.set(
        this.modelConfirmationKey({ session_id: sid, profile }, payload.payload as Record<string, unknown>),
        { token: payload.confirm, sent: false }
      )
    }

    if (typeof payload.prompt_id === 'string') {
      if (event.type.endsWith('.settled')) {
        this.prompts.delete(canonicalSessionKey(payload.prompt_id, profile))

        return
      }

      if (event.type === 'approval.request' || event.type === 'clarify.request') {
        payload.request_id = payload.prompt_id
        this.prompts.set(canonicalSessionKey(payload.prompt_id, profile), { ...payload, session_id: sid, profile })
      }
    }
  }

  result(method: string, params: Record<string, unknown>, value: any): any {
    if (!value || typeof value !== 'object') {
      return value
    }

    const mutation =
      MUTATION_METHODS.has(method) || (POLICY_EDIT_METHODS.has(method) && typeof params.operation === 'string')
    this.adoptRevision(params, value, mutation)

    if (mutation) {
      return this.mutationReceipt(method, params, value)
    }

    if (method === 'session.create') {
      for (const [key, id] of this.creates) {
        if (id === params.request_id) {
          this.creates.delete(key)
        }
      }
    }

    if (method === 'prompt.submit' || method === 'prompt.resolve_unknown') {
      return this.admissionReceipt(method, params, value)
    }

    if (method === 'session.resume' || method === 'session.create' || method === 'session.activate') {
      return this.snapshotResult(value, params.profile)
    }

    if (method === 'session.events.since') {
      for (const event of value.events ?? []) {
        this.event({ ...event, profile: canonicalProfile(params.profile) })
      }
    }

    return value
  }

  // An exact-retry mutation receipt replays its ORIGINAL revision; never move the CAS value backwards.
  private adoptRevision(params: Record<string, unknown>, value: any, mutation: boolean): void {
    if (typeof value.session_id !== 'string' || typeof value.revision !== 'number') {
      return
    }
    const owner = canonicalSessionKey(value.session_id, params.profile)

    if (!mutation || value.revision >= (this.revisions.get(owner) ?? -1)) {
      this.revisions.set(owner, value.revision)
    }
  }

  private admissionReceipt(method: string, params: Record<string, unknown>, value: any): any {
    if (method === 'prompt.submit') {
      // TUI-26: a bare stop phrase typed into a LOCAL voice chat ended that chat on the owner and
      // admitted nothing. An allowlisted no-admission variant: only these fields pass through.
      if (value.voice_stopped === true && value.admission_id === undefined && value.ref === undefined) {
        return {
          voice_stopped: true,
          session_id: params.session_id,
          submission_id: params.submission_id ?? params.input_id
        }
      }

      if (value.ref?.session_id !== params.session_id || typeof value.admission_id !== 'string') {
        throw new Error('Canonical admission receipt destination mismatch')
      }

      const submission = params.submission_id ?? params.input_id

      for (const observe of admissionObservers) {
        observe(
          value.admission_id,
          String(value.status ?? ''),
          typeof submission === 'string' ? submission : undefined,
          value.ref.session_id
        )
      }

      return { ...value, session_id: value.ref.session_id, submission_id: params.submission_id ?? params.input_id }
    }

    if (value.ref?.session_id !== params.session_id || value.admission_id !== params.admission_id) {
      throw new Error('Canonical admission receipt destination mismatch')
    }

    this.unknownAdmissions.delete(canonicalSessionKey(params.admission_id, params.profile))

    return { ...value, session_id: value.ref.session_id }
  }

  // A committed policy mutation raises the session's execution generation (the owner fences the
  // next one on it). The receipt names the value it reached; adopt it monotonically so this client
  // never trails its own write. The `session.updated` broadcast carries the same value, but a
  // viewer that misses that frame would otherwise send the pre-mutation generation on the next
  // edit and be refused `stale_generation`.
  private adoptGeneration(params: Record<string, unknown>, value: any): void {
    if (typeof value.session_id !== 'string' || typeof value.execution_generation !== 'number') {
      return
    }

    const owner = canonicalSessionKey(value.session_id, params.profile)

    if (value.execution_generation > (this.generations.get(owner) ?? -1)) {
      this.generations.set(owner, value.execution_generation)
    }
  }

  private mutationReceipt(method: string, params: Record<string, unknown>, value: any): any {
    if (value.session_id !== params.session_id) {
      throw new Error('Metadata receipt destination mismatch')
    }

    this.forgetMutation(params)
    this.settleModelConfirmation(params)
    this.retireSupersededMutations(params, value.revision)
    this.adoptGeneration(params, value)

    if (params.operation === 'model' && value.status === 'confirmation_required' && typeof value.confirm === 'string') {
      // The owner wrote nothing: answer in the legacy handshake (`confirm_required` +
      // `confirm_message`) so the shared confirm dialog asks, and keep the token for its resend.
      this.modelConfirmations.set(this.modelConfirmationKey(params, params.payload as Record<string, unknown>), {
        token: value.confirm,
        sent: false
      })
      const refusal = { ...value, confirm_required: true }

      return method === 'slash.exec' ? { ...refusal, type: 'exec', output: value.confirm_message } : refusal
    }

    if (BRANCH_METHODS.has(method)) {
      return {
        ...value,
        session_id: value.branched_session_id,
        stored_session_id: value.branched_session_id,
        parent_session_id: params.session_id,
        message_count: value.copied_messages
      }
    }

    if (method === 'slash.exec') {
      return { ...value, type: 'exec', output: mutationSummary(params.operation as string, value) }
    }

    // A pick on a running session is recorded for the next turn (the legacy `deferred` answer).
    if (params.operation === 'model' && value.status === 'deferred') {
      return { ...value, ok: true, deferred: true }
    }

    // The legacy config.set answer every reasoning caller reads (`result.value`).
    return params.operation === 'reasoning' ? { ...value, ok: true, value: value.effort } : { ...value, ok: true }
  }

  // An acknowledged mutation at revision R settles every older retained value-setting request of
  // the same owner: it either applied before R or can only be refused, so replaying its request
  // id would return a stale receipt for a later, equal edit. Its confirmed model token goes with
  // it. Branch/compress stay retained: a new request id there would execute a second time.
  private retireSupersededMutations(params: Record<string, unknown>, revision: unknown): void {
    if (typeof revision !== 'number') {
      return
    }
    const owner = canonicalSessionKey(params.session_id, params.profile)

    for (const [key, mutation] of this.mutations) {
      const [keyOwner, operation] = JSON.parse(key)

      if (keyOwner === owner && VALUE_OPERATIONS.has(operation) && (mutation.expected_revision as number) < revision) {
        this.mutations.delete(key)
        this.settleModelConfirmation({ ...mutation, profile: params.profile })
      }
    }
  }

  private snapshotResult(value: any, route: unknown): any {
    const sid = value.session_id
    const profile = canonicalProfile(route)
    this.event({
      type: 'session.info',
      session_id: sid,
      profile,
      payload: value,
      replay_epoch: value.replay_epoch,
      seq: value.last_sequence
    })

    const prompts = (value.prompts ?? []).map((prompt: Record<string, unknown>) => {
      const projected = { ...prompt, request_id: prompt.prompt_id }
      this.event({ type: `${prompt.kind}.request`, session_id: sid, profile, payload: projected })

      return projected
    })

    // The owner's server requests (setup cards, batch clarify, sudo) ride beside the projected prompts.
    const open_requests = [
      ...(value.open_requests ?? []),
      ...prompts.map((prompt: Record<string, unknown>) => ({
        id: prompt.prompt_id,
        method: prompt.kind,
        params: canonicalPromptParams(prompt.kind, sid, prompt)
      }))
    ]

    return {
      ...value,
      open_requests,
      pending_approval: prompts.find((p: any) => p.kind === 'approval'),
      pending_clarify: prompts.find((p: any) => p.kind === 'clarify'),
      info: {
        ...value.info,
        stored_session_id: value.stored_session_id,
        pending_submissions: value.pending_submissions,
        ...(typeof value.queue_held === 'boolean' ? { queue_held: value.queue_held } : {}),
        replay_epoch: value.replay_epoch,
        last_sequence: value.last_sequence,
        execution_generation: value.execution_generation,
        running: value.running,
        ...(typeof value.revision === 'number' ? { revision: value.revision } : {})
      }
    }
  }

  // The canonical compress receipt carries counts, not the retained transcript;
  // the compress action repaints only from `messages`, so resume the session
  // through the normal request path (which also re-primes revision/generation).
  async settle(
    method: string,
    params: Record<string, unknown>,
    value: any,
    request: (method: string, params: Record<string, unknown>) => Promise<any>
  ): Promise<any> {
    if (method !== 'session.compress' && !(method === 'slash.exec' && params.operation === 'compress')) {
      return value
    }

    // `--preview` in the focus argument is a read-only report: no transcript changed.
    if (value?.status === 'preview') {
      return { ...value, host_ack: { output: (value.lines as string[]).join('\n') } }
    }
    const resumed = await request('session.resume', {
      session_id: params.session_id,
      ...(params.profile !== undefined ? { profile: params.profile } : {})
    })

    return {
      ...value,
      messages: resumed.messages,
      info: resumed.info,
      host_ack: { output: `compressed context: ${value.message_count} messages retained` }
    }
  }
}
