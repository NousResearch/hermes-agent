import { type ModelOptionProvider, randomUuid } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type RefObject, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { compareCatalogProviders, sortCustomSlugProviders } from '@/lib/model-options'
import type { DeferredModelPick } from '@/store/composer-queued-pick'
import { withCustomModels } from '@/store/custom-models'
import type { ModelFamily } from '@/store/model-visibility'

import type { ModelMenuController } from '../model-catalog-menu'

import { modelPickerCopy, type ModelPickerCopy } from './copy'
import {
  $recentModels,
  appliedFilterState,
  applyModelPickerFilters,
  DEFAULT_MODEL_PICKER_FILTER_STATE,
  initialModelPickerFilterState,
  type ModelPickerFilterChange,
  type ModelPickerFilterState,
  recordRecentModel,
  rememberModelPickerFilters
} from './filter-state'
import {
  cancelModelPickerSearchCompleted,
  type PickerInputMethod,
  resultCountBucket,
  scheduleModelPickerSearchCompleted,
  searchLengthBucket,
  type SelectionPhase,
  setWebTelemetryProviderCount,
  trackModelPickerClosed,
  trackModelPickerFilterChanged,
  trackModelPickerModelSelection,
  trackModelPickerOpened
} from './telemetry'

export const LOCAL_PROVIDER_SLUG = 'llamacpp'

export interface ModelPickerFilterController {
  changeFilterState: (change: ModelPickerFilterChange, inputMethod?: PickerInputMethod) => void
  filterState: ModelPickerFilterState
  pickerCopy: ModelPickerCopy
  pickerOpenId: string
  searchRef: RefObject<HTMLInputElement | null>
  trackSelection: (phase: SelectionPhase, inputMethod?: PickerInputMethod) => void
}

/**
 * Portal picker filter state + its telemetry lifecycle. The picker's main
 * component stays a renderer: state, recents and events live here.
 */
export function useModelPickerFilterState(
  portal: boolean,
  search: string,
  providers: readonly ModelOptionProvider[],
  ready: boolean,
  favoriteKeys: readonly string[],
  hasRows: (providers: readonly ModelOptionProvider[], search: string, favoritesOnly: boolean) => boolean
): ModelPickerFilterController {
  const { locale } = useI18n()
  const [pickerOpenId] = useState(() => `model-picker-${randomUuid()}`)
  const searchRef = useRef<HTMLInputElement>(null)
  const hadSearchRef = useRef(false)
  const connectedProviderCount = providers.length
  const [chosen, setChosen] = useState<ModelPickerFilterState>(initialModelPickerFilterState)
  // The fields the person changed in this opening.
  const [set, setSet] = useState<ModelPickerFilterChange>({})

  const filterState = useMemo(() => {
    // Classic has no filter controls, so nothing may be filtered there.
    if (!portal) {
      return DEFAULT_MODEL_PICKER_FILTER_STATE
    }

    const paints = (state: ModelPickerFilterState, query: string) =>
      hasRows(applyModelPickerFilters({ favoriteKeys, providers, state }), query, state.favoritesOnly)

    return ready ? appliedFilterState(chosen, set, paints, search) : chosen
  }, [chosen, favoriteKeys, hasRows, portal, providers, ready, search, set])

  const filterStateRef = useRef(filterState)
  const pickerOpenedAt = useRef(0)
  filterStateRef.current = filterState
  if (search.trim().length > 0) {
    hadSearchRef.current = true
  }

  const changeFilterState = useCallback(
    (change: ModelPickerFilterChange, inputMethod: PickerInputMethod = 'unknown') => {
      const previous = filterStateRef.current
      const next = { ...previous, ...change }
      const nextChosen = { ...chosen, ...change }

      filterStateRef.current = next
      setChosen(nextChosen)
      setSet(current => ({ ...current, ...change }))
      rememberModelPickerFilters(nextChosen)
      trackModelPickerFilterChanged({ inputMethod, next, pickerOpenId, previous })
    },
    [chosen, pickerOpenId]
  )

  const trackSelection = useCallback(
    (phase: SelectionPhase, inputMethod: PickerInputMethod = 'unknown') => {
      if (!portal) {
        return
      }

      trackModelPickerModelSelection({ inputMethod, phase, pickerOpenId })
    },
    [pickerOpenId, portal]
  )

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- the close event reports the filter state the user last chose; the cleanup cannot read render-time state
  useEffect(() => {
    if (!portal) {
      return
    }

    pickerOpenedAt.current = Date.now()

    return () => {
      cancelModelPickerSearchCompleted()
      trackModelPickerClosed({
        durationMs: Date.now() - pickerOpenedAt.current,
        filterState: filterStateRef.current,
        hadSearch: hadSearchRef.current,
        pickerOpenId,
        via: 'programmatic'
      })
    }
  }, [pickerOpenId, portal])

  useEffect(() => {
    if (!portal || !ready) {
      return
    }

    setWebTelemetryProviderCount(connectedProviderCount)
    trackModelPickerOpened({ filterState: filterStateRef.current, pickerOpenId })
  }, [connectedProviderCount, pickerOpenId, portal, ready])

  return {
    changeFilterState,
    filterState,
    pickerCopy: modelPickerCopy(locale),
    pickerOpenId,
    searchRef,
    trackSelection
  }
}

/** The catalog view the filter row describes: provider scope, favorites, sort. */
export function useFilteredPickerProviders({
  favoriteKeys,
  portal,
  providers,
  state
}: {
  favoriteKeys: readonly string[]
  portal: boolean
  providers: readonly ModelOptionProvider[]
  state: ModelPickerFilterState
}): readonly ModelOptionProvider[] {
  const recentModels = useStore($recentModels)

  return useMemo(
    () =>
      portal
        ? applyModelPickerFilters({
            favoriteKeys,
            providers,
            recentUses: recentModels,
            state
          })
        : providers,
    [portal, providers, favoriteKeys, recentModels, state]
  )
}

/** 500ms-debounced search completion, keyed by buckets only. */
export function useModelPickerSearchTelemetry({
  pickerOpenId,
  portal,
  resultCount,
  search
}: {
  pickerOpenId: string
  portal: boolean
  resultCount: number
  search: string
}): void {
  useEffect(() => {
    if (!portal || search.trim().length === 0) {
      cancelModelPickerSearchCompleted()

      return
    }

    scheduleModelPickerSearchCompleted({
      inputMethod: 'keyboard',
      lengthBucket: searchLengthBucket(search.length),
      matchType: resultCount > 0 ? 'contains' : 'none',
      pickerOpenId,
      resultCountBucket: resultCountBucket(resultCount)
    })

    return cancelModelPickerSearchCompleted
  }, [pickerOpenId, portal, resultCount, search])
}


type ModelSelectController = Pick<
  ModelMenuController,
  'allowSpeed' | 'applyPreset' | 'beginSelect' | 'presetFor' | 'select'
>

function rememberRecentSelection(provider: string, model: string, deferred?: DeferredModelPick): void {
  if (deferred?.committed) {
    void deferred.committed.then(route => {
      if (route) {
        recordRecentModel(route.provider, route.model)
      }
    })
  } else {
    recordRecentModel(provider, model)
  }
}

function resolvePresetTier(
  preset: ReturnType<ModelSelectController['presetFor']>,
  caps: NonNullable<ModelOptionProvider['capabilities']>[string] | undefined
): 'normal' | 'priority' | 'ultrafast' {
  const rememberedTier = preset.serviceTier ?? (preset.fast ? 'priority' : 'normal')

  if (rememberedTier === 'ultrafast') {
    return caps?.ultrafast ? 'ultrafast' : 'normal'
  }

  return rememberedTier === 'priority' && caps?.fast ? 'priority' : 'normal'
}

/** One row's commit: variant-fast expansion, remembered presets, telemetry. */
export function useSelectModelFamily({
  controller,
  defaultEffort,
  recordRecent,
  trackSelection
}: {
  controller: ModelSelectController
  defaultEffort: string
  recordRecent: boolean
  trackSelection: (phase: SelectionPhase, inputMethod?: PickerInputMethod) => void
}): (family: ModelFamily, provider: ModelOptionProvider) => Promise<boolean | DeferredModelPick> {
  return useCallback(
    async (family, provider) => {
      const caps = provider.capabilities?.[family.id]
      const preset = controller.presetFor(provider.slug, family.id)

      // Variant-fast models (no speed param) express "fast" as a separate `-fast`
      // id, so honor the remembered preset by selecting that sibling. Param-fast
      // is applied through setOptions below instead.
      const variantFast = !(caps?.fast ?? false) && !!family.fastId
      const targetId = variantFast && preset.fast === true ? family.fastId! : family.id
      const configuredEffort = (provider.capabilities?.[targetId] ?? caps)?.configured_effort
      const pickToken = controller.beginSelect?.()

      trackSelection('attempt')

      const result = await controller.select(targetId, provider.slug, pickToken)
      const deferred = typeof result === 'object' ? result : undefined

      if (result === false || deferred?.accepted === false) {
        trackSelection('failed')

        return false
      }

      const tier = resolvePresetTier(preset, caps)

      controller.applyPreset(
        {
          effort: (caps?.reasoning ?? true) ? (preset.effort ?? configuredEffort ?? defaultEffort) : undefined,
          ...(controller.allowSpeed !== false ? { serviceTier: tier, fast: tier !== 'normal' } : {})
        },
        { model: family.id, provider: provider.slug },
        pickToken,
        {
          inheritEffort: preset.effort === undefined,
          inheritSpeed: (preset.serviceTier ?? preset.fast) === undefined,
          speedInModelId: variantFast
        }
      )

      if (recordRecent) {
        rememberRecentSelection(provider.slug, targetId, deferred)
      }

      trackSelection('accepted')

      return deferred ?? true
    },
    [controller, defaultEffort, recordRecent, trackSelection]
  )
}


/** The catalog's provider rows, custom models merged in, resolved once. */
export function usePickerProviders({
  customModels,
  includeMoa,
  localModelsShown,
  providers
}: {
  customModels: Parameters<typeof withCustomModels>[1]
  includeMoa: boolean
  localModelsShown: boolean
  providers: readonly ModelOptionProvider[] | undefined
}): readonly ModelOptionProvider[] {
  const resolved = useMemo(
    () =>
      // Nous first, then alphabetical: the provider filter list and every group below follow it.
      [...withCustomModels(
        providers?.filter(
          provider =>
            (includeMoa || provider.slug.toLowerCase() !== 'moa') &&
            // Strict --local gate on native Desktop: staged local models exist
            // on disk, but without the flag the GUI doesn't offer them. The
            // Webapp has no flag and offers what the backend advertises.
            (localModelsShown || provider.slug !== LOCAL_PROVIDER_SLUG)
        ) ?? [],
        customModels
      )].sort(compareCatalogProviders),
    [providers, includeMoa, localModelsShown, customModels]
  )

  useEffect(() => setWebTelemetryProviderCount(resolved.length), [resolved.length])

  return resolved
}

/** Custom-slug targets, current provider first; empty until a slug is typed. */
export function useCustomSlugProviders({
  currentProvider,
  customSlug,
  providers
}: {
  currentProvider: string
  customSlug: null | string
  providers: readonly ModelOptionProvider[]
}): ModelOptionProvider[] {
  return useMemo(
    () =>
      customSlug
        ? sortCustomSlugProviders(
            // A MoA preset name is not a model id: no custom slug goes there.
            providers.filter(provider => (provider.models ?? []).length > 0 && provider.slug.toLowerCase() !== 'moa'),
            currentProvider,
            customSlug
          )
        : [],
    [customSlug, providers, currentProvider]
  )
}
