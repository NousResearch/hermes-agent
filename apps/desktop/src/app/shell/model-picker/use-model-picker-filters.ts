import { type ModelOptionProvider, randomUuid } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type RefObject, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { catalogProviderMatches } from '@/lib/model-options'
import { withCustomModels } from '@/store/custom-models'
import {
  $visibleModels,
  effectiveVisibleKeys,
  type ModelFamily,
  seedKnownModels,
  switchedOffProviders
} from '@/store/model-visibility'

import type { ModelMenuController } from '../model-catalog-menu'

import { modelPickerCopy, type ModelPickerCopy } from './copy'
import {
  $recentModels,
  applyModelPickerFilters,
  DEFAULT_MODEL_PICKER_FILTER_STATE,
  type ModelPickerFilterState,
  recordRecentModel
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
  changeFilterState: (next: ModelPickerFilterState, inputMethod?: PickerInputMethod) => void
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
  connectedProviderCount = 0,
  ready = true
): ModelPickerFilterController {
  const { locale } = useI18n()
  const [pickerOpenId] = useState(() => `model-picker-${randomUuid()}`)
  const searchRef = useRef<HTMLInputElement>(null)
  const hadSearchRef = useRef(false)
  const [filterState, setFilterState] = useState<ModelPickerFilterState>(DEFAULT_MODEL_PICKER_FILTER_STATE)
  const filterStateRef = useRef(filterState)
  const pickerOpenedAt = useRef(0)
  filterStateRef.current = filterState
  if (search.trim().length > 0) {
    hadSearchRef.current = true
  }

  const changeFilterState = useCallback(
    (next: ModelPickerFilterState, inputMethod: PickerInputMethod = 'unknown') => {
      const previous = filterStateRef.current

      if (previous === next) {
        return
      }

      filterStateRef.current = next
      setFilterState(next)
      trackModelPickerFilterChanged({ inputMethod, next, pickerOpenId, previous })
    },
    [pickerOpenId]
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
}): (family: ModelFamily, provider: ModelOptionProvider) => Promise<boolean> {
  return useCallback(
    async (family, provider) => {
      const caps = provider.capabilities?.[family.id]
      const preset = controller.presetFor(provider.slug, family.id)

      // Variant-fast models (no speed param) express "fast" as a separate `-fast`
      // id, so honor the remembered preset by selecting that sibling. Param-fast
      // is applied through setOptions below instead.
      const variantFast = !(caps?.fast ?? false) && !!family.fastId
      const targetId = variantFast && preset.fast === true ? family.fastId! : family.id
      const pickToken = controller.beginSelect?.()

      trackSelection('attempt')

      if ((await controller.select(targetId, provider.slug, pickToken)) === false) {
        trackSelection('failed')

        return false
      }

      const rememberedTier = preset.serviceTier ?? (preset.fast ? 'priority' : 'normal')

      const tier =
        rememberedTier === 'ultrafast'
          ? caps?.ultrafast
            ? 'ultrafast'
            : 'normal'
          : rememberedTier === 'priority' && caps?.fast
            ? 'priority'
            : 'normal'

      controller.applyPreset(
        {
          effort: (caps?.reasoning ?? true) ? (preset.effort ?? defaultEffort) : undefined,
          ...(controller.allowSpeed !== false ? { serviceTier: tier, fast: tier !== 'normal' } : {})
        },
        { model: family.id, provider: provider.slug },
        pickToken
      )

      if (recordRecent) {
        recordRecentModel(provider.slug, targetId)
      }

      trackSelection('accepted')

      return true
    },
    [controller, defaultEffort, recordRecent, trackSelection]
  )
}


/** The catalog's provider rows, custom models merged in, resolved once. */
export function usePickerProviders({
  customModels,
  localModelsShown,
  providers
}: {
  customModels: Parameters<typeof withCustomModels>[1]
  localModelsShown: boolean
  providers: readonly ModelOptionProvider[] | undefined
}): readonly ModelOptionProvider[] {
  const resolved = useMemo(
    () =>
      withCustomModels(
        providers?.filter(
          provider =>
            provider.slug.toLowerCase() !== 'moa' &&
            // Strict --local gate on native Desktop: staged local models exist
            // on disk, but without the flag the GUI doesn't offer them. The
            // Webapp has no flag and offers what the backend advertises.
            (localModelsShown || provider.slug !== LOCAL_PROVIDER_SLUG)
        ) ?? [],
        customModels
      ),
    [providers, localModelsShown, customModels]
  )

  useEffect(() => setWebTelemetryProviderCount(resolved.length), [resolved.length])

  return resolved
}

/** Custom-slug targets, current provider first; empty until a slug is typed. */
export function useCustomSlugProviders({
  currentProvider,
  customSlug,
  explicit,
  providers,
  switchedOff
}: {
  currentProvider: string
  customSlug: null | string
  /** Add custom model was picked: offer every provider, including ones switched off in Edit models. */
  explicit: boolean
  providers: readonly ModelOptionProvider[]
  switchedOff: ReadonlySet<string>
}): ModelOptionProvider[] {
  return useMemo(
    () =>
      customSlug
        ? providers
            .filter(provider => (provider.models ?? []).length > 0 && (explicit || !switchedOff.has(provider.slug)))
            .sort(
              (a, b) =>
                Number(catalogProviderMatches(b, currentProvider)) -
                Number(catalogProviderMatches(a, currentProvider))
            )
        : [],
    [customSlug, providers, currentProvider, explicit, switchedOff]
  )
}

/** The Edit models shortlist and the providers switched off there, seeded from the fetched catalog. */
export function useModelShortlist(providers: readonly ModelOptionProvider[]) {
  // Which models the user curated in Edit Models. Read HERE rather than taken
  // as a prop: it's one global preference, so every surface that shows a
  // catalog must show the same shortlist. A per-caller opt-in is how the board
  // and the composer would end up disagreeing about what "my models" means.
  const visibleModels = useStore($visibleModels)

  // Resolve visibility HERE, against the catalog we actually fetched: an empty
  // provider list would otherwise resolve to an empty key set that reads as
  // "user hid everything" and blanks the menu on first open.
  useEffect(() => seedKnownModels(providers), [providers])

  const shownKeys = useMemo(() => effectiveVisibleKeys(visibleModels, providers), [visibleModels, providers])
  const switchedOff = useMemo(() => switchedOffProviders(visibleModels), [visibleModels])

  return { shownKeys, switchedOff }
}
