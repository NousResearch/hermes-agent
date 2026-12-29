import { atom } from 'nanostores'

import { persistString, storedString } from '@/lib/storage'

import {
  $composerReasoningEffort,
  getComposerReasoningScope,
  setComposerReasoningEffort
} from './composer-reasoning-effort'
import { composerSpeed } from './composer-speed'
import { notifyError } from './notifications'
import {
  $activeSessionId,
  $currentFastMode,
  $currentReasoningEffort,
  $currentServiceTier,
  setCurrentFastMode,
  setCurrentReasoningEffort,
  setCurrentServiceTier
} from './session'
import { $sessionStates, sessionTileDelegate } from './session-states'

const STORAGE_KEY = 'hermes.desktop.model-presets'
const pendingWrites = new Map<string, Promise<unknown>>()
const confirmedValues = new Map<string, string>()
const confirmedPicks = new Map<string, string>()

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

/** The pick an applied value leaves behind: none when it is only the default a model came with. */
const pickOf = (value: string, inherited?: boolean): string => (inherited ? '' : value)

function confirmPresetWrite(key: string, value: string, pick: string): void {
  confirmedValues.set(key, value)
  confirmedPicks.set(key, pick)
}

function rollbackPresetDimension(
  dimension: 'effort' | 'speed',
  confirmed: ModelPreset & { pick: string },
  attempted: { effort?: string; tier?: string },
  scope: { oldOwner: null | string; pickScope: null | string; primary: boolean; sessionId: null | string }
): void {
  if (scope.primary && $activeSessionId.get() === scope.oldOwner && getComposerReasoningScope() === scope.pickScope) {
    if (dimension === 'effort' && $currentReasoningEffort.get() === attempted.effort) {
      setComposerReasoningEffort(confirmed.pick)
      setCurrentReasoningEffort(confirmed.effort ?? '')
    } else if (dimension === 'speed' && $currentServiceTier.get() === attempted.tier) {
      composerSpeed.set(confirmed.pick)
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
    /** The effort is the profile default that comes with a model, not the user's pick. */
    inheritEffort?: boolean
    /** Same for the speed. */
    inheritSpeed?: boolean
    request: RequestGateway
    sessionId: null | string
    isCurrent?: (dimension: 'effort' | 'speed') => boolean
    scope?: string
    onFailure?: (dimension: 'effort' | 'speed', confirmed: ModelPreset) => void
  }
): Promise<void> {
  const { effort } = preset
  const tier = modelPresetServiceTier(preset)
  const fast = tier === undefined ? undefined : tier !== 'normal'
  const primary = ctx.primary ?? true
  const oldOwner = $activeSessionId.get()
  const slice = $sessionStates.get()[ctx.sessionId ?? '']
  const previousPicks = { effort: $composerReasoningEffort.get(), speed: composerSpeed.get() }
  const pickScope = getComposerReasoningScope()

  const previous =
    primary && !slice
      ? { effort: $currentReasoningEffort.get(), fast: $currentFastMode.get(), serviceTier: $currentServiceTier.get() }
      : {
          effort: $sessionStates.get()[ctx.sessionId ?? '']?.reasoningEffort,
          fast: $sessionStates.get()[ctx.sessionId ?? '']?.fast,
          serviceTier: $sessionStates.get()[ctx.sessionId ?? '']?.serviceTier
        }

  const writeKey = (dimension: string) => `${ctx.scope ?? ''}::${ctx.sessionId}::${dimension}`
  const applyEffort = effort !== undefined && ctx.isCurrent?.('effort') !== false
  const applySpeed = fast !== undefined && ctx.isCurrent?.('speed') !== false

  if (primary) {
    if (applyEffort) {
      setComposerReasoningEffort(pickOf(effort, ctx.inheritEffort))
      setCurrentReasoningEffort(effort)
    }

    if (applySpeed) {
      composerSpeed.set(pickOf(tier!, ctx.inheritSpeed))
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
        confirmPresetWrite(
          key,
          dimension === 'effort'
            ? (previous.effort ?? '')
            : previous.serviceTier || (previous.fast ? 'priority' : 'normal'),
          previousPicks[dimension]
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
            confirmPresetWrite(key, value, pickOf(value, dimension === 'effort' ? ctx.inheritEffort : ctx.inheritSpeed))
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
            { ...confirmed, pick: confirmedPicks.get(key) ?? '' },
            { effort, tier },
            { oldOwner, pickScope, primary, sessionId: ctx.sessionId }
          )
        }

        notifyError(err, ctx.failMessage)
      } finally {
        // Rollback must read the last confirmed value before the final writer
        // releases the chain. Draft/skipped writes never enter these maps.
        if (pendingWrites.get(key) === write) {
          pendingWrites.delete(key)
          confirmedValues.delete(key)
          confirmedPicks.delete(key)
        }
      }
    })
  )
}
