import type { ModelOptionProvider } from '@hermes/shared'
import { useCallback, useEffect, useState } from 'react'

import { type ProfileScope, saveHermesConfig } from '@/hermes'
import { useI18n } from '@/i18n'
import { catalogProviderMatches } from '@/lib/model-options'
import { $activeConnectionId } from '@/store/connections'
import { setMainModelAssignment } from '@/store/model-assignment'
import { notify, notifyError } from '@/store/notifications'
import type { HermesConfigRecord, ModelAssignmentResponse, StaleAuxAssignment } from '@/types/hermes'

import { hermesConfigCacheWriter, useHermesConfigRecord } from '../hooks/use-config-record'

import { setNested } from './helpers'

export interface MainModelRoute {
  base_url?: string
  model: string
  provider: string
}

type OnAssigned = (receipt: MainModelRoute, result: ModelAssignmentResponse) => Promise<void>

/** An Apply snapshot, which a pill can finish even after its picker unmounts. */
export type MainModelApply = (onAssigned: OnAssigned, isCurrent?: () => boolean) => Promise<MainModelRoute | null>

export type ModelDefaultKey = 'agent.reasoning_effort' | 'agent.service_tier'
type Defaults = Partial<Record<ModelDefaultKey, boolean | string>>

function withDefaults(config: HermesConfigRecord, defaults: Defaults) {
  return Object.entries(defaults).reduce((record, [key, value]) => setNested(record, key, value), config)
}

function useAgentDefaults(scopeProfile: ProfileScope) {
  const { t } = useI18n()
  const { data: config, writeScope } = useHermesConfigRecord(scopeProfile)
  const failed = t.settings.model.defaultsFailed

  // The shared config cache is default-expanded. PUT deep-merges, so sending the snapshot would
  // undo changes from other clients (#95460). Only the edited keys go on the wire.
  async function writeDefaults(defaults: Defaults) {
    if (!config) {
      return false
    }

    // Bind rollback to the cache slot we wrote, even if the window switches gateway during PUT.
    const setConfig = hermesConfigCacheWriter(scopeProfile, $activeConnectionId.get())
    let previous = config
    setConfig(current => {
      previous = current ?? config

      return withDefaults(previous, defaults)
    })

    try {
      await saveHermesConfig(withDefaults({}, defaults), writeScope ?? scopeProfile)

      return true
    } catch (err) {
      setConfig(previous)
      notifyError(err, failed)

      return false
    }
  }

  return { config, writeDefaults }
}

interface MainModelDraft {
  applied: MainModelRoute | null
  immediate?: boolean
  needsSetup: boolean
  scopeProfile: ProfileScope
  selectedModel: string
  selectedProvider: string
  selectedProviderRow?: ModelOptionProvider
}

export function useMainModelApply({
  applied,
  immediate,
  needsSetup,
  scopeProfile,
  selectedModel,
  selectedProvider,
  selectedProviderRow
}: MainModelDraft) {
  const { config, writeDefaults } = useAgentDefaults(scopeProfile)
  const [staged, setStaged] = useState<Defaults>({})
  const reset = useCallback(() => setStaged({}), [])

  useEffect(reset, [reset, scopeProfile])

  const selected = { model: selectedModel, provider: selectedProvider }
  const modelReady = Boolean(!needsSetup && selectedModel && selectedProvider)
  const defaultsModel = !immediate && modelReady ? selected : applied
  const hasStaged = Object.keys(staged).length > 0
  const sameProvider =
    applied?.provider === selectedProvider ||
    (selectedProviderRow && applied && catalogProviderMatches(selectedProviderRow, applied.provider))
  const assignModel = !hasStaged || applied?.model !== selectedModel || !sameProvider
  // A provider that lost its credentials can still keep its existing route and save defaults.
  const canApply = !assignModel || modelReady
  const showApply = !needsSetup || canApply

  const onChange = (key: ModelDefaultKey, value: boolean | string) => {
    if (immediate) {
      return writeDefaults({ [key]: value })
    }

    setStaged(prev => ({ ...prev, [key]: value }))
  }

  const apply: MainModelApply = async (onAssigned, isCurrent = () => true) => {
    if (!canApply) {
      return null
    }

    const result = assignModel
      ? await setMainModelAssignment(
          { ...selected, ...(selectedProviderRow?.api_url ? { base_url: selectedProviderRow.api_url } : {}) },
          scopeProfile
        )
      : null

    if (!isCurrent()) {
      return null
    }

    const savedDefaults = !hasStaged || (await writeDefaults(staged))
    const receipt = result && { model: result.model || selectedModel, provider: result.provider || selectedProvider }

    // A failed defaults write must not hide a successful model assignment or make a retry reassign it.
    if (result && receipt && isCurrent()) {
      await onAssigned(receipt, result)
    }

    if (hasStaged && savedDefaults) {
      setStaged(current => (current === staged ? {} : current))
    }

    return receipt
  }

  return { apply, canApply, config, defaultsModel, onChange, reset, showApply, staged }
}

interface SettingsModelApply {
  apply: MainModelApply
  applying: boolean
  editsActiveAgent: boolean
  onMainModelChanged?: (provider: string, model: string) => void
  profileEpoch: { current: number }
  refresh: () => Promise<void>
  setApplying: (applying: boolean) => void
  setCaughtError: (err: unknown, fallback: string) => void
  setError: (message: string) => void
  setMainModel: (route: MainModelRoute) => void
  setSwitchStaleAux: (slots: StaleAuxAssignment[]) => void
}

export function useSettingsMainModelApply({
  apply,
  applying,
  editsActiveAgent,
  onMainModelChanged,
  profileEpoch,
  refresh,
  setApplying,
  setCaughtError,
  setError,
  setMainModel,
  setSwitchStaleAux
}: SettingsModelApply) {
  const { t } = useI18n()
  const m = t.settings.model

  return async () => {
    if (applying) {
      return
    }

    const epoch = profileEpoch.current
    setApplying(true)
    setError('')

    try {
      await apply(
        async ({ model, provider }, result) => {
          setMainModel({ model, provider })
          setSwitchStaleAux(result.stale_aux ?? [])
          notify({ kind: 'success', title: m.mainAppliedTitle, message: m.mainAppliedMessage(model) })

          // A different profile or machine must never repaint the live composer.
          if (editsActiveAgent) {
            onMainModelChanged?.(provider, model)
          }

          await refresh()
        },
        () => profileEpoch.current === epoch
      )
    } catch (err) {
      setCaughtError(err, m.loadFailed)
    } finally {
      setApplying(false)
    }
  }
}
