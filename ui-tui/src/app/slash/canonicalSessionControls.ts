import { randomUUID } from 'node:crypto'

import { CANONICAL_REASONING_EFFORTS, isOptionWord, TUI_SESSION_MODEL_FLAG, typedModelWords } from '@hermes/shared/slash-input'

import { introMsg, toTranscriptMessages } from '../../domain/messages.js'
import { t } from '../../i18n/runtime.js'
import { asRpcResult, rpcErrorMessage } from '../../lib/rpc.js'
import { patchOverlayState } from '../overlayStore.js'
import { getUiState, patchUiState } from '../uiStore.js'

import type { SlashRunCtx } from './types.js'

interface MutationGateway {
  request: (method: string, params?: Record<string, unknown>) => Promise<unknown>
}

// Keep the original CAS tuple after a lost reply. Reissuing the same command
// must query that receipt, not silently authorize another write at a new revision.
const pending = new WeakMap<MutationGateway, Map<string, Record<string, unknown>>>()

function typedModelPayload(arg: string) {
  const parts = typedModelWords(arg)
  // Everything before the first option is the id: a local gateway's ids can contain spaces.
  const optionAt = parts.findIndex(isOptionWord)
  const model = parts.splice(0, optionAt < 0 ? parts.length : optionAt).join(' ')
  const payload: Record<string, string> = { model }

  if (!model) {
    throw new Error(t('canonical.controls.modelUsage'))
  }

  while (parts.length) {
    const flag = parts.shift()!

    if (flag === '--session' || flag === TUI_SESSION_MODEL_FLAG) {
      continue
    }

    if (flag === '--provider' && parts[0] && !isOptionWord(parts[0])) {
      payload.provider = parts.shift()!

      continue
    }

    // A picker-issued level (#138856) rides in the same selection: a busy session defers the pick
    // and commits model and level together. An unknown level is refused like any other flag.
    if (flag === '--reasoning' && CANONICAL_REASONING_EFFORTS.has(parts[0]?.toLowerCase() ?? '')) {
      payload.reasoning = parts.shift()!.toLowerCase()

      continue
    }

    throw new Error(t('canonical.controls.unsupportedModelOption', flag))
  }

  return payload
}

/** A listed id with the options a picker appends (`modelPickerCommand`): the id is never read as a command. */
const PICKED_MODEL = /^(.+?)(?: --provider (\S+))?(?: --reasoning (\S+))?(?: --(?:tui-)?session)?$/s

function pickedModelPayload(arg: string): Record<string, string> {
  const [, model = '', provider, level] = PICKED_MODEL.exec(arg.trim()) ?? []
  const reasoning = level?.toLowerCase()

  // Not something a picker writes: read it as typed, which names what it refuses.
  if (!model || (reasoning && !CANONICAL_REASONING_EFFORTS.has(reasoning))) {
    return typedModelPayload(arg)
  }

  return { model, ...(provider ? { provider } : {}), ...(reasoning ? { reasoning } : {}) }
}

export type CanonicalOperation = 'model' | 'branch' | 'compress' | 'delete' | 'rename' | 'rewind' | 'reasoning'

/** The snapshot a mutation's CAS tuple was read from; `payload` may derive its target from it. */
export interface MutationSnapshot {
  messages?: Array<Record<string, unknown>>
  /** The stored rows (content + row_id) behind a display-projected `messages`. */
  stored_messages?: Array<Record<string, unknown>>
  revision: number
  execution_generation: number
  /** The viewer attachment the revision read made (`session.resume` attaches). */
  subscription_id?: string
  /** The id the owner resolved the read to and subscribed under; may differ from the one sent. */
  session_id?: string
}

/** The CAS tuple read (`session.resume`, which attaches this client as a viewer). */
async function readCasTuple(gw: MutationGateway, sid: string, onRead?: (snapshot: MutationSnapshot) => void) {
  const snapshot = asRpcResult<MutationSnapshot>(await gw.request('session.resume', { session_id: sid }))

  if (snapshot) {
    onRead?.(snapshot)
  }

  return snapshot
}

/** One revision-fenced `session.mutate` (`gateway/session_mutations.py`). The CAS tuple comes from a
 * fresh `session.resume`; `payload` may be a function of that same snapshot (a rewind names its
 * target row from it) and return null for "nothing to do". Metadata edits (`rename`) carry no
 * generation fence, matching Desktop's `retainedMutation(..., withGeneration=false)`. */
/** Only a session's very next control may retry an ambiguous one: any other verb retires the rest. */
export function retireCanonicalControls(gw: MutationGateway, sid: string, keep?: string) {
  const requests = pending.get(gw)

  for (const key of [...(requests?.keys() ?? [])]) {
    if (key !== keep && JSON.parse(key)[0] === sid) {
      requests!.delete(key)
    }
  }
}

// A model / reasoning pick refused at a moved fence wrote nothing, and re-applying the same value is
// harmless (unlike a CAS edit of shared metadata): re-read the fences and send it again, as Desktop's
// `retryableFence` and the gateway's setting commands do. Same budget as the classic PreparedMutations.
const VALUE_PICKS = new Set<CanonicalOperation>(['model', 'reasoning'])
const FENCE_REFUSALS = new Set(['revision_conflict', 'stale_generation'])
const FENCE_ATTEMPTS = 3
// The newest pick per session and setting (a model pick can carry an effort): one the user has since
// replaced (low, then high) is not sent again, or it would land over the newer one.
const latestPick = new Map<string, string>()

export async function mutateCanonical(
  gw: MutationGateway,
  sid: string,
  operation: CanonicalOperation,
  payload: Record<string, unknown> | ((snapshot: MutationSnapshot) => null | Record<string, unknown>),
  stale: () => boolean = () => false,
  onRead?: (snapshot: MutationSnapshot) => void
) {
  const pick = JSON.stringify([operation, payload])

  const slots = [...VALUE_PICKS]
    .filter(setting => setting === operation || (VALUE_PICKS.has(operation) && setting in payload))
    .map(setting => JSON.stringify([sid, setting]))

  slots.forEach(slot => latestPick.set(slot, pick))
  // Only here, not per attempt: a retry must not drop what a newer control has pending since.
  retireCanonicalControls(gw, sid, controlKey(sid, operation, payload))

  for (let attempt = 1; ; attempt++) {
    try {
      return await mutateCanonicalOnce(gw, sid, operation, payload, stale, onRead)
    } catch (error) {
      const reason = (error as { data?: { reason?: string } })?.data?.reason

      const replaced = slots.some(slot => latestPick.get(slot) !== pick)

      if (
        !VALUE_PICKS.has(operation) ||
        !FENCE_REFUSALS.has(reason ?? '') ||
        attempt >= FENCE_ATTEMPTS ||
        replaced ||
        stale()
      ) {
        throw error
      }
    }
  }
}

const controlKey = (sid: string, operation: CanonicalOperation, payload: unknown) =>
  JSON.stringify([sid, operation, typeof payload === 'function' ? null : payload])

async function mutateCanonicalOnce(
  gw: MutationGateway,
  sid: string,
  operation: CanonicalOperation,
  payload: Record<string, unknown> | ((snapshot: MutationSnapshot) => null | Record<string, unknown>),
  stale: () => boolean,
  onRead?: (snapshot: MutationSnapshot) => void
) {
  let requests = pending.get(gw)

  if (!requests) {
    requests = new Map()
    pending.set(gw, requests)
  }

  // A derived payload is keyed by operation alone: a lost-reply retry must re-present the
  // original target, never re-derive one from a transcript the first attempt already rewound.
  const key = controlKey(sid, operation, payload)
  let params = requests.get(key)

  if (!params) {
    const snapshot = await readCasTuple(gw, sid, onRead)

    if (stale()) {
      return
    }

    if (!Number.isSafeInteger(snapshot?.revision) || !Number.isSafeInteger(snapshot?.execution_generation)) {
      throw new Error(t('canonical.controls.identityUnavailable'))
    }

    const body = typeof payload === 'function' ? payload(snapshot!) : payload

    if (!body) {
      return { result: null, expectedGeneration: snapshot!.execution_generation }
    }

    params = {
      session_id: sid,
      request_id: randomUUID(),
      expected_revision: snapshot!.revision,
      ...(operation === 'rename' ? {} : { expected_generation: snapshot!.execution_generation }),
      operation,
      payload: body
    }
    requests.set(key, params)
  }

  // Only this request: an overlapping control may have retired it, and the same pick may be pending anew.
  const forget = () => {
    if (requests.get(key) === params) {
      requests.delete(key)
    }
  }

  let result

  try {
    result = asRpcResult(await gw.request('session.mutate', params))

    if (!result) {
      throw new Error(t('session.common.invalidResponse', 'session.mutate'))
    }

    forget()
  } catch (error) {
    // A structured authority refusal is definitive; transport errors are not.
    if ((error as { data?: { reason?: string } })?.data?.reason) {
      forget()
    }

    throw error
  }

  return { result, expectedGeneration: (params.expected_generation ?? result.execution_generation) as number }
}

export async function mutateCanonicalSession(
  gw: MutationGateway,
  sid: string,
  operation: 'model' | 'branch' | 'compress',
  arg: string,
  stale: () => boolean = () => false,
  confirm?: string,
  typed = false
) {
  // `confirm`: the owner's one-time token for a guarded model target the user accepted. It keys a
  // separate retained request, so an ambiguous reply to the confirmed send retries that exact one.
  const modelPayload = typed ? typedModelPayload : pickedModelPayload

  const payload = {
    ...(operation === 'model' ? modelPayload(arg) : arg ? { [operation === 'branch' ? 'title' : 'focus']: arg } : {}),
    ...(confirm ? { confirm } : {})
  }

  const mutation = await mutateCanonical(gw, sid, operation, payload, stale)

  return mutation?.result ? { result: mutation.result, expectedGeneration: mutation.expectedGeneration } : undefined
}

type CanonicalControlResult = NonNullable<Awaited<ReturnType<typeof mutateCanonicalSession>>>['result']

interface ModelConfirmation {
  confirm: string
  confirm_message?: string
  status: 'confirmation_required'
  target_model?: string
}

const needsModelConfirmation = (result: CanonicalControlResult): result is ModelConfirmation =>
  result.status === 'confirmation_required' && typeof result.confirm === 'string'

/** The owner refused a guarded model target (cost / data policy / large context) and wrote
 *  nothing. Ask with the same dialog the legacy `config.set` path used; only "switch anyway"
 *  re-sends, once, with the owner's token. A confirmed send refused again (a turn or another
 *  switch landed first) is reported, never re-asked in a loop. */
function askModelConfirmation(refusal: ModelConfirmation, arg: string, ctx: SlashRunCtx, confirmed: boolean) {
  if (confirmed) {
    throw new Error(`${refusal.confirm_message ?? ''}\n\n${t('slashCmd.session.model.confirmStale')}`.trim())
  }

  openModelConfirmation(
    refusal.confirm_message,
    refusal.target_model ?? arg.trim().split(/\s+/)[0] ?? '',
    () => void runCanonicalSessionControl('model', arg, ctx, refusal.confirm)
  )
}

/** The guarded-model dialog: an idle pick's refusal and a deferred pick's boundary ask share it. */
export function openModelConfirmation(detail: string | undefined, target: string, onConfirm: () => void) {
  patchOverlayState({
    confirm: {
      cancelLabel: t('slashCmd.session.model.cancel'),
      confirmLabel: t('slashCmd.session.model.switchAnyway'),
      danger: true,
      detail: detail || t('slashCmd.session.model.expensiveDetail'),
      onConfirm,
      title: t('slashCmd.session.model.confirmTitle', target)
    }
  })
}

/** `baseline` is the session info the control started from: an epoch change or a newer turn wins. */
function isSupersededControl(
  operation: 'model' | 'branch' | 'compress',
  result: CanonicalControlResult,
  expectedGeneration: number,
  baseline: ReturnType<typeof getUiState>['info']
) {
  const current = getUiState().info

  return (
    operation !== 'branch' &&
    (current?.execution_epoch !== baseline?.execution_epoch ||
      (current?.execution_generation ?? 0) > (result.execution_generation ?? expectedGeneration))
  )
}

/** `/branch [--here|--stay] [name]`, read as the gateway's `parse_branch_args` does: only a leading flag
 *  counts. `--here` (switch to the copy) is what this terminal does anyway. */
export function parseBranchArgs(arg: string) {
  const [, flag, title = ''] = /^(?:(--here|--stay)(?:\s+|$))?(.*)$/is.exec(arg.trim()) ?? []

  return { stay: flag?.toLowerCase() === '--stay', title }
}

const storedTitle = async (gw: MutationGateway, sid: string) =>
  asRpcResult<{ title?: null | string }>(await gw.request('session.info', { session_id: sid }).catch(() => null))
    ?.title?.trim()

/** `/branch --stay`: this view keeps the original and names the copy. The owner attached this client to the
 *  copy it made (the switching /branch needs that), so hand the attachment back. */
async function announceKeptOriginal(result: CanonicalControlResult, arg: string, ctx: SlashRunCtx) {
  const gw: MutationGateway = ctx.gateway.gw
  const child = result.branched_session_id as string
  const copy = await readCasTuple(gw, child).catch(() => null)

  if (copy?.subscription_id) {
    // Ended as `branched`, so `--continue` prefers the original, whose message times the copy shares.
    const attached = { session_id: copy.session_id || child, subscription_id: copy.subscription_id }
    void gw.request('session.detach', { ...attached, end_reason: 'branched' }).catch(() => undefined)
  }

  ctx.transcript.sys(t('slashCmd.session.branch.stayed', (await storedTitle(gw, child)) || arg || child, child))
}

export async function applyBranchResult(result: CanonicalControlResult, arg: string, ctx: SlashRunCtx) {
  if (!result.branched_session_id) {
    throw new Error(t('session.common.invalidResponse', 'branch'))
  }

  // The child resume repaints the transcript; main's "branched →" line is printed after it, or the
  // reset wipes it.
  const child = result.branched_session_id as string

  await ctx.session.resumeById(child)

  // Main named the child by its title ("Slash lane #2" for an untitled branch of "Slash lane").
  const title = await storedTitle(ctx.gateway.gw, child)

  // The resume moved this view to the child, so the slash's own staleness check no longer applies:
  // print only while the child is still the view's session.
  if (getUiState().sid === child) {
    ctx.transcript.sys(t('slashCmd.session.branch.branched', title || arg || child))
  }
}

function applyModelResult(result: CanonicalControlResult, sys: (text: string) => void) {
  if (!result.model) {
    throw new Error(t('session.main.invalidModelSwitchResponse'))
  }

  if (result.status === 'deferred') {
    // A turn is running: the owner keeps the pick for the next turn, and session.info repaints the
    // model when it lands (or a refusal / confirmation follows on session.updated).
    sys(t('slashCmd.session.model.switchedDeferred', result.model))

    return
  }

  patchUiState(state => ({
    ...state,
    info: {
      ...state.info,
      model: result.model,
      execution_generation: Math.max(state.info?.execution_generation ?? 0, result.execution_generation ?? 0),
      skills: state.info?.skills ?? {},
      tools: state.info?.tools ?? {}
    }
  }))
  // `/model reset` on a session already on the configured default: the owner's note, nothing changed.
  sys(typeof result.note === 'string' ? result.note : t('session.main.modelSwitched', result.model))

  if (typeof result.effort === 'string') {
    // The level committed in the same selection (a deferred result carries none yet).
    sys(t('slashCmd.session.reasoning.current', result.effort))
  }
}

/** A model switch made outside `/model` (a window plan's limit card): the same revision-fenced
 *  `session.mutate` and guarded-target ask. `onApplied` runs only once the switch committed now,
 *  never for a refusal, a declined ask, or a pick deferred behind a running turn. Like `/model`, a
 *  reply that lands after the view moved to another chat (or a newer turn ran) applies nothing:
 *  `onApplied` re-sends via the active chat, so it must still be `sid`. */
export async function switchCanonicalModel(
  gw: MutationGateway,
  sid: string,
  arg: string,
  sys: (text: string) => void,
  onApplied: () => void,
  confirm?: string
): Promise<void> {
  const baseline = getUiState().info
  const stale = () => getUiState().sid !== sid
  const mutation = await mutateCanonicalSession(gw, sid, 'model', arg, stale, confirm)

  if (!mutation || stale() || isSupersededControl('model', mutation.result, mutation.expectedGeneration, baseline)) {
    return
  }

  const { result } = mutation

  if (needsModelConfirmation(result)) {
    if (confirm) {
      return sys(t('slashCmd.session.model.confirmStale'))
    }

    return openModelConfirmation(
      result.confirm_message,
      result.target_model ?? arg.trim().split(/\s+/)[0] ?? '',
      () =>
        void switchCanonicalModel(gw, sid, arg, sys, onApplied, result.confirm).catch((e: unknown) =>
          sys(`error: ${rpcErrorMessage(e)}`)
        )
    )
  }

  applyModelResult(result, sys)

  if (result.status !== 'deferred') {
    onApplied()
  }
}

type CompressSummary = { headline?: string; noop?: boolean; note?: string; token_line?: string } | null

/** The bar's prompt size is the previous reply. Manual /compress does not call the
 *  chat model, and nothing publishes `session.usage` for it, so that size would
 *  stay on screen. The classic CLI parks the reading at -1 and paints 0 until
 *  the next reply, and counts the compaction immediately. */
function usageAfterManualCompress<U extends { compressions?: null | number }>(usage: U): U {
  const prior = usage.compressions

  return {
    ...usage,
    compressions: (typeof prior === 'number' ? prior : 0) + 1,
    context_estimated: false,
    context_percent: 0,
    context_used: 0
  }
}

/** The authority's report (headline, token line, note), as the native /compress prints it. */
function printCompressSummary(summary: CompressSummary, ctx: SlashRunCtx) {
  ctx.transcript.sys(
    summary?.headline ? `${summary.noop ? '' : '✓ '}${summary.headline}` : t('canonical.controls.compressed')
  )

  for (const line of [summary?.token_line, summary?.note]) {
    if (line) {
      ctx.transcript.sys(`  ${line}`)
    }
  }
}

async function applyCompressResult(gw: MutationGateway, sid: string, result: CanonicalControlResult, ctx: SlashRunCtx) {
  const before = getUiState()
  const snapshot = asRpcResult(await gw.request('session.resume', { session_id: sid }))

  if (ctx.stale() || getUiState().info !== before.info || getUiState().busy !== before.busy) {
    return
  }

  if (!snapshot || !Array.isArray(snapshot.messages)) {
    throw new Error(t('session.common.invalidResponse', 'compressed transcript'))
  }

  const info = { ...before.info, ...snapshot.info }

  if (
    info.execution_epoch !== before.info?.execution_epoch ||
    (info.execution_generation ?? -1) < (result.execution_generation ?? 0)
  ) {
    throw new Error(t('canonical.controls.compressedStale'))
  }

  ctx.transcript.setHistoryItems([introMsg(info), ...toTranscriptMessages(snapshot.messages)])
  patchUiState(state => ({ ...state, info, usage: usageAfterManualCompress(state.usage) }))
  printCompressSummary(result.summary as CompressSummary, ctx)
}

export async function runCanonicalSessionControl(
  operation: 'model' | 'branch' | 'compress',
  arg: string,
  ctx: SlashRunCtx,
  confirm?: string
) {
  const gw = ctx.gateway.gw

  try {
    if (!ctx.sid) {
      throw new Error(t('slashCmd.core.status.noActiveSession'))
    }

    // A picker's choice arrives through `/model` too; only pickers append this option.
    const typed = !arg.endsWith(` ${TUI_SESSION_MODEL_FLAG}`)
    const branch = operation === 'branch' ? parseBranchArgs(arg) : null
    const value = branch ? branch.title : arg
    const mutation = await mutateCanonicalSession(gw, ctx.sid, operation, value, ctx.stale, confirm, typed)

    if (!mutation) {
      return
    }

    const { result, expectedGeneration } = mutation

    if (ctx.stale()) {
      return
    }

    if (isSupersededControl(operation, result, expectedGeneration, ctx.ui.info)) {
      return
    }

    if (operation === 'model' && needsModelConfirmation(result)) {
      askModelConfirmation(result, arg, ctx, Boolean(confirm))
    } else if (branch) {
      await (branch.stay ? announceKeptOriginal : applyBranchResult)(result, branch.title, ctx)
    } else if (operation === 'model') {
      applyModelResult(result, ctx.transcript.sys)
    } else if (result.status === 'preview') {
      // `--preview` is a read-only report; nothing to re-hydrate.
      ctx.transcript.sys((result.lines as string[]).join('\n'))
    } else if (result.status === 'noop') {
      // Nothing removable: main's "No changes from compression" report; the transcript is untouched.
      printCompressSummary(result.summary as CompressSummary, ctx)
    } else {
      await applyCompressResult(gw, ctx.sid, result, ctx)
    }
  } catch (error) {
    ctx.guardedErr(error)
  }
}
