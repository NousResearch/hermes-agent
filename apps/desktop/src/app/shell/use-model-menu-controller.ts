import { DEFAULT_REASONING_EFFORT, type ModelOptionsResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { atom } from 'nanostores'
import { useCallback, useEffect, useRef } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import {
  bumpModelPickEpoch,
  currentModelPickEpoch,
  modelPickFamilyId,
  modelPickKey,
  readReconciledPickRoute
} from '@/app/session/hooks/model-pick-ledger'
import type { HermesGateway } from '@/hermes'
import { useI18n } from '@/i18n'
import { modelOptionsQueryKey, requestModelOptions } from '@/lib/model-options'
import { currentPickerSelection } from '@/lib/model-status-label'
import { $daybreakByProfile, daybreakKey, setDaybreak, syncDaybreak } from '@/store/daybreak'
import { markDraftOptionEdited } from '@/store/draft-option-edits'
import {
  $modelPresets,
  applyModelPreset,
  getModelPreset,
  type ModelPreset,
  modelPresetKey,
  modelPresetServiceTier,
  setModelPreset
} from '@/store/model-presets'
import { notify } from '@/store/notifications'
import { $currentModelSource, $defaultReasoningEffort } from '@/store/session'

import type { ModelMenuController } from './model-catalog-menu'

const UNKNOWN_SERVICE_TIER = atom('')
const UNKNOWN_FOLLOWS_DEFAULT = atom(false)
const optionEdits = new Map<string, symbol>()
const selectCallEpochs = new Map<number, number>()
let nextSelectCallId = 0

const nextEdit = (key: string) => {
  const revision = Symbol(key)
  optionEdits.set(key, revision)

  return revision
}

export interface ModelSelection {
  model: string
  provider: string
  /** Runtime id of the surface that opened the menu. When set, the switch
   *  targets that session (a tile) instead of the primary `$activeSessionId`. */
  sessionId?: null | string
}

export interface ModelMenuHostProps {
  gateway?: HermesGateway
  ownerConnectionId?: string
  /** Return this draft or open chat to following Settings → Model. */
  onFollowDefaultModel?: (sessionId?: null | string) => Promise<boolean | void> | void
  onSelectModel: (selection: ModelSelection) => Promise<boolean> | void
  profile?: string
  requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
}

/**
 * The controller that gives a model-menu edit its meaning on a chat surface —
 * write through to THIS surface's session, remember the pick as a global
 * preset, keep the optimistic stores honest, and roll back on a failed gateway
 * write. Shared by the composer's model menu and its reasoning menu so both
 * pills edit the same session through one code path.
 */
export function useModelMenuController({
  gateway,
  onFollowDefaultModel,
  onSelectModel,
  ownerConnectionId,
  profile = 'default',
  requestGateway
}: ModelMenuHostProps) {
  const { t } = useI18n()
  // Bind to THIS surface's SessionView (primary or tile) so each pane's menu
  // shows/switches its own model — not the primary-only globals.
  const view = useSessionView()
  const activeSessionId = useStore(view.$runtimeId)
  const storedSessionId = useStore(view.$storedId)
  const currentFastMode = useStore(view.$fast)
  const currentServiceTier = useStore(view.$serviceTier ?? UNKNOWN_SERVICE_TIER)
  const currentModel = useStore(view.$model)
  const currentProvider = useStore(view.$provider)
  const viewFollowsDefault = useStore(view.$modelFollowsDefault ?? UNKNOWN_FOLLOWS_DEFAULT)
  const modelSource = useStore($currentModelSource)
  const currentReasoningEffort = useStore(view.$reasoningEffort)
  const currentReasoningEffortWire = useStore(view.$reasoningEffortWire)
  const currentReasoningEffortPending = useStore(view.$reasoningEffortPending)
  const modelPresets = useStore($modelPresets)
  const defaultEffort = useStore($defaultReasoningEffort) || DEFAULT_REASONING_EFFORT
  const touchesPrimary = view.kind === 'primary'

  // Subscribe to the SAME query the menu runs (identical key ⇒ React Query
  // dedupes, no second fetch). It must be a live subscription, not a cache
  // peek: with no model in the session store yet, currentPickerSelection falls
  // back to the catalog's reported current, and a non-reactive read would
  // never repaint that fallback once the catalog resolved.
  const modelOptions = useQuery({
    queryKey: modelOptionsQueryKey(profile, activeSessionId, ownerConnectionId),
    queryFn: (catalog): Promise<ModelOptionsResult> =>
      requestModelOptions({ catalog, gateway, profile, request: requestGateway, sessionId: activeSessionId })
  })

  // Fallback for gateways that predate `default_model` on session-scoped `model.options`:
  // read the profile-global catalog only when the session payload omitted `default_model`.
  const globalModelOptions = useQuery({
    enabled: Boolean(onFollowDefaultModel && activeSessionId && !modelOptions.data?.default_model),
    queryKey: modelOptionsQueryKey(profile, null, ownerConnectionId),
    queryFn: (catalog): Promise<ModelOptionsResult> =>
      requestModelOptions({ catalog, gateway, profile, request: requestGateway, sessionId: null })
  })

  const { model: optionsModel, provider: optionsProvider } = currentPickerSelection(
    { model: currentModel, provider: currentProvider },
    modelOptions.data
  )

  const followingDefault = !activeSessionId && touchesPrimary ? modelSource !== 'manual' : viewFollowsDefault
  const defaultModel =
    modelOptions.data?.default_model ||
    globalModelOptions.data?.default_model ||
    globalModelOptions.data?.model ||
    (!activeSessionId && modelSource !== 'manual' ? optionsModel : '')

  const hostScope = `${ownerConnectionId ?? ''}::${profile}`
  const latestHostScope = useRef(hostScope)
  latestHostScope.current = hostScope

  // Daybreak is read only once this account's catalog lists a model for it (`capabilities.daybreak`).
  const daybreakListed = (modelOptions.data?.providers ?? []).some(row =>
    Object.values(row.capabilities ?? {}).some(caps => caps?.daybreak)
  )

  const daybreakOn = useStore($daybreakByProfile)[daybreakKey(profile, ownerConnectionId)] ?? false

  // The primary menu's shared requester follows focus when called, and a queued write (store/daybreak.ts)
  // can go out after focus moved: bind reads and writes to THIS connection's gateway when the host has one.
  // A tile's requester is already bound to its owner route.
  const daybreakRequester = useCallback(
    (requester: typeof requestGateway) =>
      gateway
        ? (method: string, params?: Record<string, unknown>) => gateway.request(method, params)
        : (method: string, params?: Record<string, unknown>) => requester(method, params),
    [gateway]
  )

  const daybreakRequest = useRef(daybreakRequester(requestGateway))
  daybreakRequest.current = daybreakRequester(requestGateway)

  useEffect(() => {
    if (daybreakListed) {
      void syncDaybreak((method, params) => daybreakRequest.current(method, params), profile, ownerConnectionId).catch(
        () => undefined
      )
    }
  }, [daybreakListed, ownerConnectionId, profile])

  const pickLedgerKey = modelPickKey(activeSessionId || 'draft', ownerConnectionId, profile)

  const matchesSurface = (route: { model: string; provider: string }) =>
    latestHostScope.current === hostScope &&
    view.$runtimeId.get() === activeSessionId &&
    (!view.$model.get() || modelPickFamilyId(view.$model.get()) === modelPickFamilyId(route.model)) &&
    (!view.$provider.get() || view.$provider.get() === route.provider)

  const resolvedSurfaceRoute = (row: { model: string; provider: string }) =>
    activeSessionId
      ? (readReconciledPickRoute(modelPickKey(activeSessionId, ownerConnectionId, profile), row) ?? row)
      : row

  const patchPreset = (
    patch: ModelPreset,
    row: { model: string; provider: string },
    failMessage: string,
    guard?: { pickEpoch?: number; surfaceRoute: { model: string; provider: string } }
  ) => {
    const surfaceRoute = guard?.surfaceRoute ?? resolvedSurfaceRoute(row)
    const pickEpoch = guard?.pickEpoch

    const dimensions = [
      ...(patch.effort !== undefined ? ['effort' as const] : []),
      ...(modelPresetServiceTier(patch) !== undefined ? ['speed' as const] : [])
    ]

    const stamps = new Map(
      dimensions.map(dimension => {
        const ownerKey = `${hostScope}::${activeSessionId ?? 'draft'}::${dimension}`
        const presetKey = `${modelPresetKey(row.provider, row.model)}::${dimension}`

        return [dimension, { ownerKey, presetKey, owner: nextEdit(ownerKey), preset: nextEdit(presetKey) }]
      })
    )

    setModelPreset(row.provider, row.model, patch)

    void applyModelPreset(patch, {
      failMessage,
      scope: hostScope,
      primary: touchesPrimary,
      // A level picked while a reply streams is the owner's for the next turn, like a model pick.
      request: async <T>(method: string, params?: Record<string, unknown>) => {
        const result = await requestGateway<T>(method, params)

        if ((result as { status?: unknown } | undefined)?.status === 'deferred') {
          notify({
            id: `model-pick-deferred-${activeSessionId}`,
            kind: 'info',
            message: t.shell.modelMenu.pickDeferred(String(params?.value ?? ''))
          })
        }

        return result
      },
      sessionId: activeSessionId,
      isCurrent: dimension => {
        const stamp = stamps.get(dimension)!

        return (
          optionEdits.get(stamp.ownerKey) === stamp.owner &&
          (pickEpoch === undefined || currentModelPickEpoch(pickLedgerKey) === pickEpoch) &&
          matchesSurface(surfaceRoute)
        )
      },
      onFailure: (dimension, confirmed) => {
        const stamp = stamps.get(dimension)!

        if (optionEdits.get(stamp.presetKey) !== stamp.preset) {
          return
        }

        const current = getModelPreset(row.provider, row.model)

        if (dimension === 'effort' && current.effort === patch.effort) {
          setModelPreset(row.provider, row.model, { effort: confirmed.effort })
        } else if (dimension === 'speed' && modelPresetServiceTier(current) === modelPresetServiceTier(patch)) {
          setModelPreset(row.provider, row.model, {
            fast: confirmed.fast ?? false,
            serviceTier: modelPresetServiceTier(confirmed) ?? 'normal'
          })
        }
      }
    }).finally(() => {
      // A settled request only releases its own stamps; a newer writer keeps
      // its identity, even when another session edits the same model preset.
      for (const stamp of stamps.values()) {
        if (optionEdits.get(stamp.ownerKey) === stamp.owner) {
          optionEdits.delete(stamp.ownerKey)
        }

        if (optionEdits.get(stamp.presetKey) === stamp.preset) {
          optionEdits.delete(stamp.presetKey)
        }
      }
    })
  }

  const controller: ModelMenuController = {
    // Selecting a model row restores that model's remembered preset onto the
    // session (effort/fast). applyModelPreset owns the batched gateway write.
    applyPreset: (preset, row, pickToken) => {
      let pickEpoch: number | undefined

      if (pickToken !== undefined) {
        pickEpoch = selectCallEpochs.get(pickToken)
        selectCallEpochs.delete(pickToken)

        if (pickEpoch === undefined || currentModelPickEpoch(pickLedgerKey) !== pickEpoch) {
          return
        }
      }

      const surfaceRoute = resolvedSurfaceRoute(row)

      if (!matchesSurface(surfaceRoute)) {
        return
      }

      patchPreset(preset, row, t.shell.modelOptions.updateFailed, { pickEpoch, surfaceRoute })
    },

    beginSelect: () => ++nextSelectCallId,

    current: {
      effort: currentReasoningEffort,
      effortPending: currentReasoningEffortPending,
      effortWire: currentReasoningEffortWire,
      fast: currentFastMode,
      serviceTier: currentServiceTier,
      model: optionsModel,
      provider: optionsProvider
    },

    ...(onFollowDefaultModel
      ? {
          defaultOption: {
            active: followingDefault,
            model: defaultModel,
            select: () => onFollowDefaultModel(activeSessionId || null)
          }
        }
      : {}),

    presetFor: (provider, model) => modelPresets[modelPresetKey(provider, model)] ?? {},

    daybreak: {
      on: daybreakOn,
      set: on => {
        void setDaybreak(daybreakRequester(requestGateway), profile, on, ownerConnectionId).then(ok => {
          if (!ok) {
            notify({ id: 'daybreak-update-failed', kind: 'error', message: t.shell.modelOptions.daybreakFailed })
          }
        })
      }
    },

    // The composer picker never persists the profile default. With a session it
    // scopes the switch to that session; with none it's UI state shipped on the
    // next session.create. Always stamp sessionId from this surface so a tile
    // switch never hits the primary (busy) session by accident.
    select: (model, provider, pickToken) => {
      const beforeEpoch = currentModelPickEpoch(pickLedgerKey)
      const pending = onSelectModel({ model, provider, sessionId: activeSessionId || null })
      const afterEpoch = currentModelPickEpoch(pickLedgerKey)
      const epoch = afterEpoch !== beforeEpoch ? afterEpoch : bumpModelPickEpoch(pickLedgerKey)

      if (pickToken !== undefined) {
        selectCallEpochs.set(pickToken, epoch)
      }

      if (!pending || typeof pending.then !== 'function') {
        return pending
      }

      return pending.then(
        applied => {
          if (applied === false && pickToken !== undefined) {
            selectCallEpochs.delete(pickToken)
          }

          return applied
        },
        err => {
          if (pickToken !== undefined) {
            selectCallEpochs.delete(pickToken)
          }

          throw err
        }
      )
    },

    setOptions: (patch, row) => {
      // Editing always records the model's global preset (keyed by
      // provider::model, not per-surface — a tile edit re-applies to that model
      // everywhere); the active model also gets it pushed onto its OWN session.
      // Non-active edits stay preset-only — no model switch, no session write.
      if (!row.isActive) {
        setModelPreset(row.provider, row.model, patch)

        // Invalidate a pending rollback for the same globally remembered dimension.
        if (patch.effort !== undefined) {
          nextEdit(`${modelPresetKey(row.provider, row.model)}::effort`)
        }

        if (modelPresetServiceTier(patch) !== undefined) {
          nextEdit(`${modelPresetKey(row.provider, row.model)}::speed`)
        }

        return
      }

      if (touchesPrimary && !activeSessionId && (patch.effort !== undefined || modelPresetServiceTier(patch))) {
        markDraftOptionEdited()
      }

      patchPreset(patch, row, t.shell.modelOptions.updateFailed)
    }
  }

  return { activeSessionId, controller, defaultEffort, modelOptions }
}
