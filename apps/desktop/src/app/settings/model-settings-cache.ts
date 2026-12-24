import type { ModelOptionProvider } from '@hermes/shared'
import type { QueryClient } from '@tanstack/react-query'
import { type MutableRefObject, useEffect, useState } from 'react'

import {
  type AuxiliaryModelsResponse,
  getAuxiliaryModels,
  getGlobalModelInfo,
  getGlobalModelOptions,
  getMoaModels,
  type MoaConfigResponse,
  type ProfileScope
} from '@/hermes'

import { scopedProfileSlot } from './scoped-cache-slot'

export interface ModelSettingsSnapshot {
  auxiliary: AuxiliaryModelsResponse | null
  catalogProviders: ModelOptionProvider[]
  mainModel: { model: string; provider: string } | null
  moa: MoaConfigResponse | null
}

export interface HydratedModelState {
  auxiliary: AuxiliaryModelsResponse | null
  catalogProviders: ModelOptionProvider[]
  loading: boolean
  mainModel: { model: string; provider: string } | null
  moa: MoaConfigResponse | null
  selectedMoaPreset: string
  selectedModel: string
  selectedProvider: string
}

export const modelSettingsSlot = scopedProfileSlot

export const modelSettingsCacheKey = (slot: string) => ['model-settings', slot] as const

export function modelSettingsSubpageFlags(subpage: string | undefined, onOpenSubpage: unknown) {
  const showMain = subpage === undefined || subpage === 'main'
  const showAuxiliary = subpage === undefined || subpage === 'auxiliary'
  const showMoa = subpage === undefined || subpage === 'moa'
  const needSummaries = Boolean(showMain && onOpenSubpage)

  return { fetchAux: showAuxiliary || needSummaries, fetchMoa: showMoa || needSummaries, showAuxiliary, showMain, showMoa }
}
const modelSettingsPartKey = (slot: string, part: 'auxiliary' | 'info' | 'moa' | 'options') =>
  ['model-settings', slot, part] as const

export const initialModelSettingsState = (snapshot: ModelSettingsSnapshot | undefined): HydratedModelState => ({
  auxiliary: snapshot?.auxiliary ?? null,
  catalogProviders: snapshot?.catalogProviders ?? [],
  loading: !snapshot?.mainModel,
  mainModel: snapshot?.mainModel ?? null,
  moa: snapshot?.moa ?? null,
  selectedMoaPreset: snapshot?.moa?.default_preset ?? '',
  selectedModel: snapshot?.mainModel?.model ?? '',
  selectedProvider: snapshot?.mainModel?.provider ?? ''
})

export const writeMoaSnapshot = (
  client: QueryClient,
  cacheKey: readonly unknown[],
  moa: MoaConfigResponse
): void => {
  client.setQueryData<ModelSettingsSnapshot>(cacheKey, prev =>
    prev ? { ...prev, moa } : { auxiliary: null, catalogProviders: [], mainModel: null, moa }
  )
}

export const mergeModelSettingsSnapshot = (
  prev: ModelSettingsSnapshot | undefined,
  next: {
    auxiliaryModels: AuxiliaryModelsResponse | null
    modelOptions: { providers?: ModelOptionProvider[] } | null
    moaModels: MoaConfigResponse | null
    resolvedMain: { model: string; provider: string } | null
    showAuxiliary: boolean
    showMoa: boolean
  }
): ModelSettingsSnapshot => ({
  auxiliary: next.showAuxiliary || next.auxiliaryModels !== null ? next.auxiliaryModels : (prev?.auxiliary ?? null),
  catalogProviders: next.modelOptions ? next.modelOptions.providers || [] : (prev?.catalogProviders ?? []),
  mainModel: next.resolvedMain
    ? { model: next.resolvedMain.model, provider: next.resolvedMain.provider }
    : (prev?.mainModel ?? null),
  moa: next.showMoa ? next.moaModels : (prev?.moa ?? null)
})

// One-shot handoff markers for prefetches started by ConfigSettings while
// waiting on config/schema so ModelSettings consumes them once without issuing
// a duplicate wave, while every later mount still revalidates with staleTime 0.
const pendingPrefetches = new WeakMap<QueryClient, Map<string, number>>()
const PREFETCH_HANDOFF_MS = 10_000

const markPrefetch = (client: QueryClient, id: string): void => {
  let map = pendingPrefetches.get(client)

  if (!map) {
    map = new Map()
    pendingPrefetches.set(client, map)
  }

  map.set(id, Date.now())
}

const takePrefetch = (client: QueryClient, id: string): boolean => {
  const map = pendingPrefetches.get(client)
  const at = map?.get(id)

  if (at === undefined) {
    return false
  }

  map!.delete(id)

  return Date.now() - at < PREFETCH_HANDOFF_MS
}

export function fetchModelSettingsPart<T>(
  client: QueryClient,
  slot: string,
  part: 'auxiliary' | 'info' | 'moa' | 'options',
  force: boolean,
  queryFn: () => Promise<T>
): Promise<T> {
  const useHandoff = !force && takePrefetch(client, `${slot}:${part}`)

  return client.fetchQuery({
    queryFn,
    queryKey: modelSettingsPartKey(slot, part),
    retry: false,
    staleTime: useHandoff ? PREFETCH_HANDOFF_MS : 0
  })
}

export async function fetchAuxiliaryFallback(
  client: QueryClient,
  slot: string,
  scopeProfile: ProfileScope | undefined,
  force: boolean,
  modelInfo: unknown,
  showAuxiliary: boolean,
  current: AuxiliaryModelsResponse | null
): Promise<AuxiliaryModelsResponse | null> {
  if (modelInfo || showAuxiliary || current !== null) {
    return current
  }

  try {
    return await fetchModelSettingsPart(client, slot, 'auxiliary', force, () => getAuxiliaryModels(scopeProfile))
  } catch {
    return null
  }
}

export function fetchAllModelSettingsParts(
  client: QueryClient,
  slot: string,
  scopeProfile: ProfileScope | undefined,
  force: boolean,
  showAuxiliary: boolean,
  showMoa: boolean
) {
  return Promise.allSettled([
    fetchModelSettingsPart(client, slot, 'info', force, () => getGlobalModelInfo(scopeProfile)),
    fetchModelSettingsPart(client, slot, 'options', force, () => getGlobalModelOptions(undefined, scopeProfile)),
    showAuxiliary
      ? fetchModelSettingsPart(client, slot, 'auxiliary', force, () => getAuxiliaryModels(scopeProfile))
      : Promise.resolve<AuxiliaryModelsResponse | null>(null),
    showMoa
      ? fetchModelSettingsPart(client, slot, 'moa', force, () => getMoaModels(scopeProfile))
      : Promise.resolve<MoaConfigResponse | null>(null)
  ])
}

/** Kick off ModelSettings' independent reads alongside ConfigSettings' initial
 *  config/schema fetch so opening Models cold does not serialize them into two
 *  waves. Returns a cleanup that drops unconsumed handoff markers on unmount. */
export function prefetchModelSettings(
  client: QueryClient,
  scopeProfile: ProfileScope | undefined,
  subpage: string | undefined,
  connectionId: null | string | undefined,
  includeSummaries = false
): () => void {
  const slot = modelSettingsSlot(connectionId, scopeProfile)
  const needsSummaries = includeSummaries && subpage === 'main'
  const showAuxiliary = subpage === undefined || subpage === 'auxiliary' || needsSummaries
  const showMoa = subpage === undefined || subpage === 'moa' || needsSummaries
  const marked: string[] = []

  const kick = (part: 'auxiliary' | 'info' | 'moa' | 'options', queryFn: () => Promise<unknown>) => {
    const id = `${slot}:${part}`
    marked.push(id)
    markPrefetch(client, id)
    void client.prefetchQuery({ queryFn, queryKey: modelSettingsPartKey(slot, part), retry: false, staleTime: 0 })
  }

  kick('info', () => getGlobalModelInfo(scopeProfile))
  kick('options', () => getGlobalModelOptions(undefined, scopeProfile))

  if (showAuxiliary) {
    kick('auxiliary', () => getAuxiliaryModels(scopeProfile))
  }

  if (showMoa) {
    kick('moa', () => getMoaModels(scopeProfile))
  }

  return () => {
    const map = pendingPrefetches.get(client)

    if (!map) {
      return
    }

    for (const id of marked) {
      map.delete(id)
    }
  }
}

export function useModelSettingsHydration(
  slot: string,
  seed: HydratedModelState,
  profileEpoch: MutableRefObject<number>,
  setters: {
    setAuxiliary: (v: AuxiliaryModelsResponse | null) => void
    setCatalogProviders: (v: ModelOptionProvider[]) => void
    setLoading: (v: boolean) => void
    setMainModel: (v: { model: string; provider: string } | null) => void
    setMoa: (v: MoaConfigResponse | null) => void
    setSelectedMoaPreset: (v: string) => void
    setSelectedModel: (v: string) => void
    setSelectedProvider: (v: string) => void
  }
): void {
  const [prevSlot, setPrevSlot] = useState(slot)

  if (prevSlot !== slot) {
    setPrevSlot(slot)
    setters.setMainModel(seed.mainModel)
    setters.setCatalogProviders(seed.catalogProviders)
    setters.setAuxiliary(seed.auxiliary)
    setters.setMoa(seed.moa)
    setters.setSelectedProvider(seed.selectedProvider)
    setters.setSelectedModel(seed.selectedModel)
    setters.setSelectedMoaPreset(seed.selectedMoaPreset)
    setters.setLoading(seed.loading)
  }

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- monotonic request-fence counter, not an atom mirror
  useEffect(() => {
    profileEpoch.current += 1
  }, [profileEpoch, slot])
}
