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
import { currentModelCapabilities, modelOptionsQueryKey, requestModelOptions } from '@/lib/model-options'
import { currentPickerSelection } from '@/lib/model-status-label'
import { consumePendingConfirmCommit, type DeferredModelPick } from '@/store/composer-queued-pick'
import { $daybreakByProfile, daybreakKey, setDaybreak, syncDaybreak } from '@/store/daybreak'
import {
  $modelPresets,
  applyModelPreset,
  getModelPreset,
  type ModelPreset,
  modelPresetKey,
  modelPresetServiceTier,
  optionOwner,
  setModelPreset
} from '@/store/model-presets'
import { notify } from '@/store/notifications'
import { $defaultReasoningEffort, noteComposerEdit } from '@/store/session'

import type { ModelMenuController } from './model-catalog-menu'

const UNKNOWN_SERVICE_TIER = atom('')
const presetEdits = new Map<string, symbol>()
const selectCallEpochs = new Map<number, number>()
let nextSelectCallId = 0

/** Marks this as the newest edit of a model's remembered effort or speed; the answer tells whether it still is. */
const nextPresetEdit = (row: { model: string; provider: string }, dimension: 'effort' | 'speed') => {
  const key = `${modelPresetKey(row.provider, row.model)}::${dimension}`
  const edit = Symbol(key)
  presetEdits.set(key, edit)

  return () => presetEdits.get(key) === edit
}

export interface ModelSelection {
  model: string
  provider: string
  /** Runtime id of the surface that opened the menu. When set, the switch
   *  targets that session (a tile) instead of the primary `$activeSessionId`. */
  sessionId?: null | string
  /** Answer whether this pick ended up applied: wait for a confirmation dialog, and say no when a newer
   *  pick replaced it. Without it an open dialog answers `false` at once. */
  awaitOutcome?: boolean
}

export interface ModelMenuHostProps {
  /** The menu changes the open chat and nothing else (`useModelControls`' `chatOnly`): it applies a model's
   *  remembered effort and speed but never records them, for every chat shares those. */
  chatOnly?: boolean
  gateway?: HermesGateway
  ownerConnectionId?: string
  onSelectModel: (selection: ModelSelection) => Promise<boolean | DeferredModelPick> | void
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
  chatOnly = false,
  gateway,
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
  const currentReasoningEffort = useStore(view.$reasoningEffort)
  const currentReasoningEffortWire = useStore(view.$reasoningEffortWire)
  const currentReasoningEffortPending = useStore(view.$reasoningEffortPending)
  const modelPresets = useStore($modelPresets)
  const profileEffort = useStore($defaultReasoningEffort) || DEFAULT_REASONING_EFFORT
  const touchesPrimary = view.kind === 'primary' && !chatOnly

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

  const { model: optionsModel, provider: optionsProvider } = currentPickerSelection(
    { model: currentModel, provider: currentProvider },
    modelOptions.data
  )

  // What this model runs at while nobody picked a level: its `agent.reasoning_overrides` entry, else the profile default.
  const defaultEffort =
    currentModelCapabilities(modelOptions.data, optionsProvider, optionsModel)?.configured_effort || profileEffort

  const hostScope = optionOwner(ownerConnectionId, profile)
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
    {
      fromModelSelect = false,
      inheritEffort = false,
      inheritSpeed = false,
      speedInModelId = false
    }: { fromModelSelect?: boolean; inheritEffort?: boolean; inheritSpeed?: boolean; speedInModelId?: boolean } = {}
  ) => {
    const isNewest = {
      effort: chatOnly || patch.effort === undefined ? undefined : nextPresetEdit(row, 'effort'),
      speed:
        chatOnly || speedInModelId || modelPresetServiceTier(patch) === undefined
          ? undefined
          : nextPresetEdit(row, 'speed')
    }

    // Selecting a model's fallback must not turn that default into a remembered pick.
    if (!chatOnly) {
      setModelPreset(row.provider, row.model, {
        // The chat still drops a speed tier it had on another model; the remembered Fast choice stays.
        ...(speedInModelId ? { effort: patch.effort } : patch),
        ...(inheritEffort ? { effort: undefined } : {}),
        ...(inheritSpeed ? { fast: undefined, serviceTier: undefined } : {})
      })
    }

    // A model selection owns its composer route, including when its preset is queued.
    if (touchesPrimary && !fromModelSelect) {
      noteComposerEdit()
    }

    if (!matchesSurface(resolvedSurfaceRoute(row))) {
      return
    }

    void applyModelPreset(patch, {
      chatOnly,
      failMessage: t.shell.modelOptions.updateFailed,
      scope: hostScope,
      primary: touchesPrimary,
      request: requestGateway,
      sessionId: activeSessionId,
      inheritEffort,
      inheritSpeed,
      onFailure: (dimension, confirmed) => {
        const current = getModelPreset(row.provider, row.model)

        const unchanged =
          dimension === 'effort'
            ? current.effort === patch.effort
            : modelPresetServiceTier(current) === modelPresetServiceTier(patch)

        if (isNewest[dimension]?.() && unchanged) {
          setModelPreset(row.provider, row.model, confirmed)
        }
      }
    })
  }

  const controller: ModelMenuController = {
    consumeConfirmCommit: selection => consumePendingConfirmCommit(pickLedgerKey, selection),
    // Selecting a model row restores that model's remembered preset onto the
    // session (effort/fast). applyModelPreset owns the batched gateway write.
    applyPreset: (preset, row, pickToken, options) => {
      let pickEpoch: number | undefined

      if (pickToken !== undefined) {
        pickEpoch = selectCallEpochs.get(pickToken)
        selectCallEpochs.delete(pickToken)

        if (pickEpoch === undefined || currentModelPickEpoch(pickLedgerKey) !== pickEpoch) {
          return
        }
      }

      if (matchesSurface(resolvedSurfaceRoute(row))) {
        patchPreset(preset, row, { ...options, fromModelSelect: true })
      }
    },

    beginSelect: () => ++nextSelectCallId,
    chatOnly,

    current: {
      effort: currentReasoningEffort,
      effortPending: currentReasoningEffortPending,
      effortWire: currentReasoningEffortWire,
      fast: currentFastMode,
      serviceTier: currentServiceTier,
      model: optionsModel,
      provider: optionsProvider,
      standIn: Boolean(
        currentModel && currentProvider && (currentModel !== optionsModel || currentProvider !== optionsProvider)
      )
    },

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
    select: (model, provider, pickToken, awaitOutcome) => {
      const beforeEpoch = currentModelPickEpoch(pickLedgerKey)

      const pending = onSelectModel({
        model,
        provider,
        sessionId: activeSessionId || null,
        ...(awaitOutcome ? { awaitOutcome } : {})
      })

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
          if ((applied === false || (typeof applied === 'object' && !applied.accepted)) && pickToken !== undefined) {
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
        if (chatOnly) {
          return
        }

        setModelPreset(row.provider, row.model, patch)

        // Invalidate a pending rollback for the same globally remembered dimension.
        if (patch.effort !== undefined) {
          nextPresetEdit(row, 'effort')
        }

        if (modelPresetServiceTier(patch) !== undefined) {
          nextPresetEdit(row, 'speed')
        }

        return
      }

      patchPreset(patch, row)
    }
  }

  return { activeSessionId, controller, defaultEffort, modelOptions, profileEffort }
}
