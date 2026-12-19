import { atom } from 'nanostores'

import { persistString, storedString } from '@/lib/storage'

import { notifyError } from './notifications'
import {
  $activeSessionId,
  $currentFastMode,
  $currentReasoningEffort,
  $currentReasoningEffortWire,
  $currentServiceTier,
  setCurrentFastMode,
  setCurrentReasoningEffort,
  setCurrentReasoningEffortWire,
  setCurrentServiceTier
} from './session'
import { $sessionStates, sessionTileDelegate } from './session-states'

const STORAGE_KEY = 'hermes.desktop.model-presets'
const pendingWrites = new Map<string, Promise<unknown>>()
const confirmedValues = new Map<string, string>()

/** Per-model reasoning/fast preset, remembered globally across sessions and
 *  re-applied to the session whenever that model is selected. Unset dimensions
 *  fall back to the Hermes default (medium effort, no fast). */
export interface ModelPreset {
  effort?: string
  fast?: boolean
  serviceTier?: string
}

export const modelPresetServiceTier = ({ fast, serviceTier }: ModelPreset): string | undefined =>
  serviceTier ?? (fast === undefined ? undefined : fast ? 'priority' : 'normal')

type RequestGateway = <T>(method: string, params?: Record<string, unknown>) => Promise<T>

/** Stable `provider::model` key (matches the visibility-store format). */
export const modelPresetKey = (provider: string, model: string): string => `${provider}::${model}`

function load(): Record<string, ModelPreset> {
  const raw = storedString(STORAGE_KEY)

  if (!raw) {
    return {}
  }

  try {
    const parsed = JSON.parse(raw)

    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, ModelPreset>) : {}
  } catch {
    return {}
  }
}

export const $modelPresets = atom<Record<string, ModelPreset>>(load())

export function getModelPreset(provider: string, model: string): ModelPreset {
  return $modelPresets.get()[modelPresetKey(provider, model)] ?? {}
}

/** Merge a partial preset for one model and persist. */
export function setModelPreset(provider: string, model: string, patch: ModelPreset): void {
  const key = modelPresetKey(provider, model)
  const tier = modelPresetServiceTier(patch)

  const next = {
    ...$modelPresets.get(),
    [key]: {
      ...$modelPresets.get()[key],
      ...patch,
      ...(tier !== undefined ? { serviceTier: tier, fast: tier !== 'normal' } : {})
    }
  }

  $modelPresets.set(next)
  persistString(STORAGE_KEY, JSON.stringify(next))
}

function rollbackPresetDimension(
  dimension: 'effort' | 'speed',
  confirmed: ModelPreset,
  attempted: { effort?: string; tier?: string },
  scope: { oldOwner: null | string; primary: boolean; sessionId: null | string }
): void {
  if (scope.primary && $activeSessionId.get() === scope.oldOwner) {
    if (dimension === 'effort' && $currentReasoningEffort.get() === attempted.effort) {
      setCurrentReasoningEffort(confirmed.effort ?? '')
    } else if (dimension === 'speed' && $currentServiceTier.get() === attempted.tier) {
      setCurrentFastMode(confirmed.fast ?? false)
      setCurrentServiceTier(confirmed.serviceTier ?? '')
    }
  }

  if (scope.sessionId && (!scope.primary || $activeSessionId.get() === scope.oldOwner)) {
    sessionTileDelegate()?.updateSession(scope.sessionId, state => {
      if (dimension === 'effort' && state.reasoningEffort === attempted.effort) {
        return { ...state, reasoningEffort: confirmed.effort ?? '', reasoningEffortWire: '' }
      }

      if (dimension === 'speed' && state.serviceTier === attempted.tier) {
        return { ...state, fast: confirmed.fast ?? false, serviceTier: confirmed.serviceTier ?? '' }
      }

      return state
    })
  }
}

/** Paint a picked model's remembered effort together with the model, while its
 *  switch is still in flight, so the effort pill never pairs the new model with
 *  the old model's level. Returns the level it replaced, which is still the
 *  session's confirmed effort, and an undo for a pick that does not apply. The
 *  undo leaves a newer effort edit, or another chat, alone. */
export function paintPresetEffort(
  effort: string,
  scope: { primary: boolean; sessionId: null | string }
): { previous: string; undo: () => void } {
  const owner = $activeSessionId.get()
  const slice = $sessionStates.get()[scope.sessionId ?? '']
  const previous = (scope.primary && !slice ? $currentReasoningEffort.get() : slice?.reasoningEffort) ?? ''

  if (scope.primary) {
    setCurrentReasoningEffort(effort)
  }

  if (scope.sessionId) {
    sessionTileDelegate()?.updateSession(scope.sessionId, state => ({
      ...state,
      reasoningEffort: effort,
      reasoningEffortWire: ''
    }))
  }

  const undo = () => {
    const stillOwner = !scope.primary || $activeSessionId.get() === owner

    if (scope.primary && stillOwner && $currentReasoningEffort.get() === effort) {
      // The model rollback has already restored the old route's wire stamp; keep it.
      const wire = $currentReasoningEffortWire.get()
      setCurrentReasoningEffort(previous)
      setCurrentReasoningEffortWire(wire)
    }

    if (scope.sessionId && stillOwner) {
      sessionTileDelegate()?.updateSession(scope.sessionId, state =>
        state.reasoningEffort === effort ? { ...state, reasoningEffort: previous } : state
      )
    }
  }

  return { previous, undo }
}

/** The levels a failed preset write falls back to: what the surface shows now,
 *  except an effort a pick already painted early, which `previousEffort` replaces. */
function presetBaseline(primary: boolean, sessionId: null | string, previousEffort?: string): ModelPreset {
  const slice = $sessionStates.get()[sessionId ?? '']

  const shown =
    primary && !slice
      ? { effort: $currentReasoningEffort.get(), fast: $currentFastMode.get(), serviceTier: $currentServiceTier.get() }
      : { effort: slice?.reasoningEffort, fast: slice?.fast, serviceTier: slice?.serviceTier }

  return previousEffort === undefined ? shown : { ...shown, effort: previousEffort }
}

/** Apply a model's preset to the composer, then push it to a live session.
 *  `undefined` skips that dimension; values are capability-gated upstream.
 *  Without a session the local draft still needs the preset, but must not call
 *  `config.set`: that falls back to persistent profile config when no session
 *  matches and would rewrite the user's defaults.
 *
 *  `primary: false` scopes the optimistic write to the tile's session slice —
 *  a tile's picker must not clobber the primary composer's effort/fast. */
export async function applyModelPreset(
  preset: ModelPreset,
  ctx: {
    failMessage: string
    primary?: boolean
    request: RequestGateway
    sessionId: null | string
    isCurrent?: (dimension: 'effort' | 'speed') => boolean
    scope?: string
    onFailure?: (dimension: 'effort' | 'speed', confirmed: ModelPreset) => void
    /** The session's confirmed effort when `paintPresetEffort` already painted this preset's level. */
    previousEffort?: string
  }
): Promise<void> {
  const { effort } = preset
  const tier = modelPresetServiceTier(preset)
  const fast = tier === undefined ? undefined : tier !== 'normal'
  const primary = ctx.primary ?? true
  const oldOwner = $activeSessionId.get()
  const previous = presetBaseline(primary, ctx.sessionId, ctx.previousEffort)

  const writeKey = (dimension: string) => `${ctx.scope ?? ''}::${ctx.sessionId}::${dimension}`
  const applyEffort = effort !== undefined && ctx.isCurrent?.('effort') !== false
  const applySpeed = fast !== undefined && ctx.isCurrent?.('speed') !== false

  if (primary) {
    if (applyEffort) {
      setCurrentReasoningEffort(effort)
    }

    if (applySpeed) {
      setCurrentFastMode(fast)
      setCurrentServiceTier(tier!)
    }
  }

  if (ctx.sessionId && (applyEffort || applySpeed)) {
    sessionTileDelegate()?.updateSession(ctx.sessionId, state => ({
      ...state,
      // Like setCurrentReasoningEffort: the wire level belongs to the previous
      // effort, so it stays unknown until the next session.info re-stamps it.
      ...(applyEffort ? { reasoningEffort: effort, reasoningEffortWire: '' } : {}),
      ...(applySpeed ? { fast, serviceTier: tier! } : {})
    }))
  }

  if (!ctx.sessionId) {
    return
  }

  // Each dimension has its own write/failure: an effort error must not skip
  // the speed request. A late failure cannot undo a newer edit or chat.
  await Promise.all(
    (
      [
        ['effort', applyEffort ? effort : undefined],
        ['speed', applySpeed ? tier : undefined]
      ] as const
    ).map(async ([dimension, value]) => {
      if (value === undefined) {
        return
      }

      const key = writeKey(dimension)
      const preceding = pendingWrites.get(key)

      if (!preceding) {
        confirmedValues.set(
          key,
          dimension === 'effort'
            ? (previous.effort ?? '')
            : previous.serviceTier || (previous.fast ? 'priority' : 'normal')
        )
      }

      let write: Promise<void> | undefined

      try {
        write = Promise.resolve(preceding)
          .catch(() => {})
          .then(async () => {
            if (ctx.isCurrent?.(dimension) === false) {
              return
            }

            await ctx.request('config.set', {
              key: dimension === 'effort' ? 'reasoning' : 'fast',
              session_id: ctx.sessionId,
              value: dimension === 'speed' && value === 'priority' ? 'fast' : value
            })
            confirmedValues.set(key, value)
          })

        pendingWrites.set(key, write)

        await write
      } catch (err) {
        const confirmedValue = confirmedValues.get(writeKey(dimension)) ?? ''

        const confirmed: ModelPreset =
          dimension === 'effort'
            ? { effort: confirmedValue }
            : { serviceTier: confirmedValue || 'normal', fast: !!confirmedValue && confirmedValue !== 'normal' }

        ctx.onFailure?.(dimension, confirmed)

        if (ctx.isCurrent?.(dimension) ?? true) {
          rollbackPresetDimension(
            dimension,
            confirmed,
            { effort, tier },
            { oldOwner, primary, sessionId: ctx.sessionId }
          )
        }

        notifyError(err, ctx.failMessage)
      } finally {
        // Rollback must read the last confirmed value before the final writer
        // releases the chain. Draft/skipped writes never enter these maps.
        if (pendingWrites.get(key) === write) {
          pendingWrites.delete(key)
          confirmedValues.delete(key)
        }
      }
    })
  )
}
