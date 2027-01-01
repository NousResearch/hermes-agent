import { isReasoningEffort } from '@hermes/shared'
import { atom } from 'nanostores'

import { isFenceRefusal } from '@/api/canonical-protocol'
import type { ClientSessionState } from '@/app/types'
import { translateNow } from '@/i18n/runtime'
import { persistString, storedString } from '@/lib/storage'
import { UnansweredValues } from '@/lib/unanswered-values'

import {
  getComposerReasoningScope,
  proposeComposerReasoningEffort,
  setComposerReasoningEffort
} from './composer-reasoning-effort'
import { composerSpeed } from './composer-speed'
import { notify, notifyError } from './notifications'
import { openChatPickScope } from './open-chat-pick-scope'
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
import { trackChange } from './unanswered-changes'

const STORAGE_KEY = 'hermes.desktop.model-presets'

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

const unanswered = new UnansweredValues()

const isEffort = (value: unknown): value is string =>
  typeof value === 'string' && (value === 'none' || isReasoningEffort(value))

/** Names the owner of a live chat in a write's key: the same chat id can exist on two machines. */
export const optionOwner = (connectionId: null | string | undefined, profile: string): string =>
  `${connectionId ?? ''}::${profile}`

// Where each option is shown (the open chat's mirror, a chat's own state), kept for new chats, and sent.
const OPTIONS = {
  effort: {
    mirror: () => $currentReasoningEffort.get(),
    setMirror: (effort: string) => setCurrentReasoningEffort(effort),
    of: (state?: ClientSessionState) => state?.reasoningEffort ?? '',
    // The wire level belongs to the previous effort: unknown until the next session.info re-stamps it.
    patch: (effort: string) => ({ reasoningEffort: effort, reasoningEffortWire: '' }),
    preset: (effort: string): ModelPreset => ({ effort }),
    pick: { propose: proposeComposerReasoningEffort, set: setComposerReasoningEffort },
    key: 'reasoning',
    word: (effort: string) => effort
  },
  speed: {
    mirror: () => $currentServiceTier.get() || ($currentFastMode.get() ? 'priority' : 'normal'),
    setMirror: (tier: string) => {
      setCurrentFastMode(tier !== 'normal')
      setCurrentServiceTier(tier)
    },
    of: (state?: ClientSessionState) => state?.serviceTier || (state?.fast ? 'priority' : 'normal'),
    patch: (tier: string) => ({ fast: tier !== 'normal', serviceTier: tier }),
    preset: (tier: string): ModelPreset => ({ fast: tier !== 'normal', serviceTier: tier }),
    pick: composerSpeed,
    key: 'fast',
    word: (tier: string) => (tier === 'priority' ? 'fast' : tier)
  }
} as const

interface OptionWrite {
  /** Made in the menu for this chat alone, not beside its message box. */
  chatOnly?: boolean
  failMessage: string
  /** False for a tile: it writes only its own chat, never the first tab's mirror or the pick for new chats. */
  primary?: boolean
  request: RequestGateway
  sessionId: null | string
  /** `optionOwner` of the chat. */
  scope?: string
}

/** Every effort or speed edit goes through here. It is shown and sent at once, and the gateway runs one chat's
 *  edits in the order they were sent. A refusal always tells the user and takes back only itself, in the chat it
 *  was made in and in its owner's pick for new chats, whatever is on screen by then. */
async function writeOption(
  dimension: keyof typeof OPTIONS,
  value: string,
  ctx: OptionWrite & { inherited?: boolean; onRefused?: (left: ModelPreset) => void }
): Promise<void> {
  const option = OPTIONS[dimension]
  const { primary = true, sessionId } = ctx
  const owner = getComposerReasoningScope()
  const active = $activeSessionId.get()
  const slice = $sessionStates.get()[sessionId ?? '']
  const before = primary && !slice ? option.mirror() : option.of(slice)

  const show = (next: string, replaces?: string): void => {
    const stillShown = $activeSessionId.get() === active && getComposerReasoningScope() === owner

    if (primary && stillShown && (replaces === undefined || option.mirror() === replaces)) {
      option.setMirror(next)
    }

    if (sessionId) {
      sessionTileDelegate()?.updateSession(sessionId, state => {
        const now = option.of(state)

        return now === next || (replaces !== undefined && now !== replaces)
          ? state
          : { ...state, ...option.patch(next) }
      })
    }
  }

  // A default that came with a model is no pick: new chats keep following the profile.
  const picked = ctx.inherited ? '' : value
  show(value)

  // Never `config.set` without a session: that rewrites the profile's own default.
  if (!sessionId) {
    if (primary) {
      option.pick.set(picked)
    }

    return
  }

  const pick = primary ? option.pick.propose(picked, openChatPickScope(owner)) : undefined
  const edit = unanswered.add(`${ctx.scope ?? ''}::${sessionId}::${dimension}`, before, value)

  try {
    const word = option.word(value)

    const sent = ctx.request<{ status?: unknown; value?: unknown } | undefined>('config.set', {
      key: option.key,
      session_id: sessionId,
      value: word
    })

    const reply = await trackChange(ctx.chatOnly ? 'reply' : 'message-box', sessionId, sent)

    if (reply?.status === 'deferred') {
      notify({
        id: `model-pick-deferred-${sessionId}`,
        kind: 'info',
        message: translateNow('shell.modelMenu.pickDeferred', word)
      })
    }

    const set = dimension === 'effort' && isEffort(reply?.value) ? reply.value : value
    pick?.accept(ctx.inherited ? undefined : set)
    const left = edit.accept(set)

    // An earlier edit's session.info can have repainted the chat meanwhile.
    if (left?.newest) {
      show(left.value)
    }
  } catch (error) {
    pick?.refuse()
    const left = edit.refuse()

    if (left) {
      show(left.value, value)
      ctx.onRefused?.(option.preset(left.value))
    }

    // Refused only because another edit landed first, and the user's newest value still stands or is still on
    // its way: nothing was lost.
    if (!isFenceRefusal(error) || (left?.newest && left.value !== value)) {
      notifyError(error, ctx.failMessage)
    }
  }
}

/** Apply an effort and/or speed to the composer and push it to its live session.
 *  `undefined` skips that dimension; values are capability-gated upstream. */
export async function applyModelPreset(
  preset: ModelPreset,
  ctx: OptionWrite & {
    /** The effort is the profile default that comes with a model, not the user's pick. */
    inheritEffort?: boolean
    /** Same for the speed. */
    inheritSpeed?: boolean
    onFailure?: (dimension: 'effort' | 'speed', confirmed: ModelPreset) => void
  }
): Promise<void> {
  const tier = modelPresetServiceTier(preset)

  const write = (dimension: 'effort' | 'speed', value: string | undefined, inherited?: boolean) =>
    value === undefined
      ? undefined
      : writeOption(dimension, value, { ...ctx, inherited, onRefused: left => ctx.onFailure?.(dimension, left) })

  await Promise.all([
    write('effort', preset.effort, ctx.inheritEffort),
    write('speed', tier, ctx.inheritSpeed)
  ])
}
