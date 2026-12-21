import { DEFAULT_REASONING_EFFORT, REASONING_EFFORT_VALUES } from '@hermes/shared'

import { cachedPersistentReasoningSupport } from '@/lib/model-options'
import { activeGatewayConnectionId, requestGatewayForAgent } from '@/store/gateway'
import {
  $activeGatewayProfile,
  $newChatProfile,
  type AgentProfileRoute,
  ensureGatewayAgent,
  ensureGatewayProfile,
  normalizeProfileKey,
  resolveNewChatOwnerRoute
} from '@/store/profile'
import {
  $currentCwdExplicit,
  $currentFastMode,
  $currentReasoningEffort,
  $currentServiceTier,
  composerScopeForOwner,
  getComposerModelSelection,
  getComposerSelectionScope
} from '@/store/session'
import type { SessionCreateResponse } from '@/types/hermes'

type RequestGateway = <T>(method: string, params?: Record<string, unknown>) => Promise<T>

/** A backend predating a `session.create` field rejects the whole create at
 *  admission (`tui_gateway/contracts/registry.py::validate_params`, code 4000,
 *  handler never runs) — e.g. a Hermes Cloud backend behind a Desktop that
 *  updates from main (#128971). Each field below is safe to drop for them:
 *  - `cwd_explicit` (#122899): those backends always honoured the client `cwd`.
 *  - `service_tier` (Ultrafast): `fast` still rides, so they get Priority.
 *  Matched on the stable prefix, not `isOutOfSyncRpcParams`: v0.21.3 already
 *  rejects but predates the "out of sync" suffix.
 *  Delete a field once no supported backend predates it. */
const DROPPABLE_CREATE_FIELDS = ['cwd_explicit', 'service_tier', 'project_id'] as const

export type DroppableCreateField = (typeof DROPPABLE_CREATE_FIELDS)[number] | 'reasoning_effort'

// The main pane's sticky effort may belong to another model. Let the gateway
// decide eligibility (including the account catalog and profile default), and
// only fall back on a definite pre-admission refusal of that override.
function refusedPersistent(params: Record<string, unknown>, error: unknown): boolean {
  const effort = typeof params.reasoning_effort === 'string' ? params.reasoning_effort.trim().toLowerCase() : ''

  if (effort !== 'persistent') {
    return false
  }

  const data = (
    error as { data?: { reason?: unknown; field?: unknown; detail?: unknown; fields?: unknown } } | null
  )?.data

  if (data?.reason === 'invalid_params') {
    if (data.field === 'reasoning' || data.field === 'reasoning_effort') {
      return true
    }

    if (typeof data.detail === 'string' && /Persistent reasoning/i.test(data.detail)) {
      return true
    }

    if (Array.isArray(data.fields)) {
      for (const entry of data.fields) {
        const field = (entry as { field?: unknown })?.field
        const detail = String((entry as { detail?: unknown })?.detail ?? '')

        if ((field === 'reasoning' || field === 'reasoning_effort') && /Persistent reasoning/i.test(detail)) {
          return true
        }
      }
    } else if (data.fields && typeof data.fields === 'object') {
      const record = data.fields as Record<string, unknown>

      for (const field of ['reasoning', 'reasoning_effort']) {
        if (Object.hasOwn(record, field) && /Persistent reasoning/i.test(String(record[field] ?? ''))) {
          return true
        }
      }
    }
  }

  const message = error instanceof Error ? error.message : String(error)

  return /Persistent reasoning is only available/i.test(message)
}

function rejectedField(params: Record<string, unknown>, error: unknown): DroppableCreateField | undefined {
  const message = error instanceof Error ? error.message : String(error)

  // Never drop `project_id` on an `invalid_project` refusal (unknown/archived project on a capable backend).
  if (/\binvalid_project\b/.test(message)) {
    return undefined
  }

  const legacy = DROPPABLE_CREATE_FIELDS.find(
    field =>
      field in params &&
      (message.includes(`invalid params for session.create: ${field}:`) ||
        (message.includes('invalid_params') &&
          message.includes(field) &&
          /unknown create field|extra_forbidden|extra inputs are not permitted/i.test(message)))
  )

  if (legacy) {
    return legacy
  }

  const data = (error as { data?: { reason?: unknown; fields?: unknown } } | null)?.data

  if (data?.reason === 'invalid_params' && data.fields) {
    if (Array.isArray(data.fields)) {
      for (const entry of data.fields) {
        const field = (entry as { field?: unknown })?.field
        const detail = String((entry as { detail?: unknown })?.detail ?? '')

        if (
          typeof field === 'string' &&
          field in params &&
          (DROPPABLE_CREATE_FIELDS as readonly string[]).includes(field) &&
          /unknown|extra/i.test(detail)
        ) {
          return field as DroppableCreateField
        }
      }
    } else if (typeof data.fields === 'object') {
      const record = data.fields as Record<string, unknown>

      for (const field of DROPPABLE_CREATE_FIELDS) {
        if (field in params && Object.hasOwn(record, field) && /unknown|extra/i.test(String(record[field] ?? ''))) {
          return field
        }
      }
    }
  }

  return undefined
}

/** `session.create` on the captured owner route (or the window's gateway). */
export async function createGatewaySession(
  route: AgentProfileRoute | null,
  params: Record<string, unknown>,
  requestGateway: RequestGateway,
  options?: { onFieldDropped?: (field: DroppableCreateField) => void }
): Promise<SessionCreateResponse> {
  const send = (requestParams: Record<string, unknown>) =>
    route
      ? requestGatewayForAgent<SessionCreateResponse>(
          route.connectionId,
          route.profile,
          'session.create',
          requestParams,
          undefined,
          undefined,
          { spawnPriority: 'foreground' }
        )
      : requestGateway<SessionCreateResponse>('session.create', requestParams)

  // One resend per dropped field: a backend predating them rejects them one at a time.
  const create = async (requestParams: Record<string, unknown>): Promise<SessionCreateResponse> => {
    try {
      return await send(requestParams)
    } catch (error) {
      const field = refusedPersistent(requestParams, error) ? 'reasoning_effort' : rejectedField(requestParams, error)

      if (!field) {
        throw error
      }

      options?.onFieldDropped?.(field)
      const { [field]: _dropped, ...compatible } = requestParams

      if (field === 'reasoning_effort') {
        // Omitting effort can inherit global Persistent, which clamps to Max
        // on some routes. Older gateways don't report a per-model choice.
        const choice = (error as { data?: { model_reasoning_effort?: unknown } }).data?.model_reasoning_effort
        compatible.reasoning_effort = REASONING_EFFORT_VALUES.find(level => level !== 'persistent' && level === choice)
          ?? DEFAULT_REASONING_EFFORT
      }
      return create(compatible)
    }
  }

  return create(params)
}

// Snapshot the destination owner's saved composer pick before Send awaits
// gateway activation (or when a multiplexed profile rides the primary socket).
function composerPickForCreate(capturedRoute: AgentProfileRoute | null) {
  if (!capturedRoute) {
    return { picked: getComposerModelSelection(), activeMatchesTarget: true }
  }

  const targetProfile = normalizeProfileKey(capturedRoute.profile)
  const targetScope = composerScopeForOwner(capturedRoute.connectionId, targetProfile)
  const activeScope = getComposerSelectionScope()
  const activeMatchesTarget =
    capturedRoute.connectionId === activeGatewayConnectionId() &&
    targetProfile === normalizeProfileKey($activeGatewayProfile.get()) &&
    (activeScope === '' || activeScope === targetScope)

  return {
    picked: getComposerModelSelection(activeMatchesTarget ? undefined : targetScope),
    activeMatchesTarget
  }
}

// `session.create` params from the current profile + sticky-UI model/effort/fast,
// ensuring the gateway is on that profile first. Shared by the primary send path
// and the "open in split" tile path; `cwd` is the one thing that differs (the
// live composer cwd for a send, the resolved new-session cwd for a fresh tile).
//
// Resolving null profile to the active gateway's is load-bearing: in global-remote
// mode one backend serves every profile, so an omitted profile silently lands the
// chat on the launch (default) profile — the "rubberbands back to default" bug.
// A no-op for single-profile/local-pooled users (a backend resolves its own launch
// profile to None). Effort/fast still ride as per-session overrides. Model and
// provider only ride when the composer source is 'manual' — a default-sourced
// value is a mirror of Settings → Model and must not pin the new chat.
export async function desktopSessionCreateParams(
  cwd: string,
  capturedRoute = resolveNewChatOwnerRoute(),
  requestedProfile?: string,
  legacyProfileIntent = false,
  includeComposerSelection = true
): Promise<Record<string, unknown>> {
  // Treat Send as the linearization point for the user's sticky selection. The
  // profile handshake below can yield long enough for background config/model
  // refreshes to finish; reading atoms afterward would silently create the
  // session with a different selection than the one the user submitted.
  // Settings → Model while a session is live leaves $currentModel painted with
  // the live agent (applySavedMainModel) and only flips the source to 'default'.
  // Shipping that stale value as an override pins every new chat to the old
  // model. Omit model/provider unless the source is 'manual'.
  const { picked, activeMatchesTarget } = composerPickForCreate(capturedRoute)
  const isManualSelection = picked.source === 'manual'

  const rawEffort = $currentReasoningEffort.get().trim()
  const selection = {
    effort: rawEffort,
    fast: $currentFastMode.get(),
    serviceTier: $currentServiceTier.get().trim(),
    model: isManualSelection ? picked.model.trim() : '',
    provider: isManualSelection ? picked.provider.trim() : ''
  }

  const profile =
    capturedRoute?.profile ||
    requestedProfile ||
    $newChatProfile.get() ||
    normalizeProfileKey($activeGatewayProfile.get())

  if (selection.effort.toLowerCase() === 'persistent') {
    if (!activeMatchesTarget) {
      selection.effort = ''
    } else if (
      cachedPersistentReasoningSupport(
        { ownerConnectionId: capturedRoute?.connectionId ?? activeGatewayConnectionId(), profile },
        selection.provider,
        selection.model
      ) === false
    ) {
      selection.effort = ''
    }
  }

  if (capturedRoute) {
    await ensureGatewayAgent(capturedRoute.connectionId, profile)
  } else if (legacyProfileIntent) {
    await ensureGatewayProfile(profile, { forceLegacyRoute: true })
  } else {
    await ensureGatewayProfile(profile)
  }

  return {
    cols: 96,
    source: 'desktop',
    ...(cwd && { cwd }),
    // #52589: explicit provenance for the shipped cwd — an inherited app-global
    // workspace must not override the target profile's configured terminal.cwd.
    ...(cwd && { cwd_explicit: $currentCwdExplicit.get() }),
    ...(profile ? { profile: capturedRoute?.targetProfile || profile } : {}),
    ...(includeComposerSelection
      ? {
          ...(selection.model
            ? { model: selection.model, ...(selection.provider ? { provider: selection.provider } : {}) }
            : {}),
          ...(selection.effort ? { reasoning_effort: selection.effort } : {}),
          fast: selection.fast,
          // Only Ultrafast needs the tier: `fast` already pins Priority/normal, and a
          // pre-Ultrafast backend rejects the field (createGatewaySession drops it).
          ...(selection.serviceTier === 'ultrafast' ? { service_tier: 'ultrafast' } : {})
        }
      : {})
  }
}
