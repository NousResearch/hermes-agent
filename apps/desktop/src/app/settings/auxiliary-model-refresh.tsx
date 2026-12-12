import type { ModelOptionProvider } from '@hermes/shared'
import { useCallback, useEffect, useState } from 'react'
import type { MutableRefObject } from 'react'

import { Button } from '@/components/ui/button'
import { getGlobalModelOptions, setModelAssignment } from '@/hermes'
import type { AuxiliaryModelsResponse, ProfileScope, StaleAuxAssignment } from '@/hermes'
import { useI18n } from '@/i18n'
import { Loader2 } from '@/lib/icons'

export interface AuxiliaryModelActionsProps {
  canReset: boolean
  disabled: boolean
  onRefresh: () => void
  onReset: () => void
  portal?: boolean
  refreshing: boolean
}

export function AuxiliaryModelActions({
  canReset,
  disabled,
  onRefresh,
  onReset,
  portal,
  refreshing
}: AuxiliaryModelActionsProps) {
  const { t } = useI18n()

  return (
    <div className="flex items-center gap-1.5">
      <Button disabled={disabled || refreshing} onClick={onRefresh} size="sm" variant={portal ? 'ghost' : 'text'}>
        {refreshing && <Loader2 className="animate-spin" />}
        {t.shell.modelMenu.refreshModels}
      </Button>
      <Button
        disabled={!canReset || disabled || refreshing}
        onClick={onReset}
        size="sm"
        variant={portal ? 'secondary' : 'textStrong'}
      >
        {t.settings.model.resetAllToMain}
      </Button>
    </div>
  )
}

export function useAuxiliaryCatalogRefresh({
  fallbackMessage,
  profileEpoch,
  refreshScope,
  scopeProfile,
  setCatalogProviders,
  setCaughtError,
  setError
}: {
  fallbackMessage: string
  profileEpoch: MutableRefObject<number>
  refreshScope: () => Promise<void>
  scopeProfile?: ProfileScope
  setCatalogProviders: (providers: ModelOptionProvider[]) => void
  setCaughtError: (err: unknown, fallback: string) => void
  setError: (msg: string) => void
}) {
  const [refreshing, setRefreshing] = useState(false)

  const refresh = useCallback(async () => {
    const epoch = profileEpoch.current
    setRefreshing(true)
    setError('')

    try {
      const modelOptions = await getGlobalModelOptions({ refresh: true }, scopeProfile)

      if (profileEpoch.current !== epoch) {
        return
      }

      setCatalogProviders(modelOptions.providers || [])
    } catch (err) {
      if (profileEpoch.current === epoch) {
        setCaughtError(err, fallbackMessage)
      }
    } finally {
      if (profileEpoch.current === epoch) {
        setRefreshing(false)
      }
    }
  }, [fallbackMessage, profileEpoch, scopeProfile, setCatalogProviders, setCaughtError, setError])

  const reset = useCallback(() => setRefreshing(false), [])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- request-generation counter, not an atom mirror
  useEffect(() => {
    // A pinned Settings page can change scope without switching the active gateway profile.
    profileEpoch.current += 1
    setRefreshing(false)
    void refreshScope()

    return () => {
      profileEpoch.current += 1
    }
  }, [profileEpoch, refreshScope])

  return { refresh, refreshing, reset }
}

export function buildAuxEditDraft(
  auxiliary: AuxiliaryModelsResponse | null,
  mainModel: { model: string; provider: string } | null,
  task: string
): { model: string; provider: string; reasoningEffort: string } {
  const current = auxiliary?.tasks.find(entry => entry.task === task)
  const provider = current?.provider && current.provider !== 'auto' ? current.provider : (mainModel?.provider ?? '')
  const model = current?.model || mainModel?.model || ''

  return { model, provider, reasoningEffort: current?.reasoning_effort ?? '__inherit__' }
}

export function useResetAuxiliaryModels({
  fallbackMessage,
  mainModel,
  refresh,
  scopeProfile,
  setApplying,
  setCaughtError,
  setError,
  setSwitchStaleAux
}: {
  fallbackMessage: string
  mainModel: { model: string; provider: string } | null
  refresh: () => Promise<void>
  scopeProfile?: ProfileScope
  setApplying: (value: boolean) => void
  setCaughtError: (err: unknown, fallback: string) => void
  setError: (msg: string) => void
  setSwitchStaleAux: (value: StaleAuxAssignment[]) => void
}) {
  return useCallback(async () => {
    if (!mainModel) {
      return
    }

    setApplying(true)
    setError('')

    try {
      await setModelAssignment(
        { model: mainModel.model, provider: mainModel.provider, scope: 'auxiliary', task: '__reset__' },
        scopeProfile
      )
      setSwitchStaleAux([])
      await refresh()
    } catch (err) {
      setCaughtError(err, fallbackMessage)
    } finally {
      setApplying(false)
    }
  }, [fallbackMessage, mainModel, refresh, scopeProfile, setApplying, setCaughtError, setError, setSwitchStaleAux])
}
