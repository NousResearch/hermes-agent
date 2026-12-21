import type { ModelOptionProvider } from '@hermes/shared'
import { beforeEach, describe, expect, it } from 'vitest'

import { modelPickerCopy } from '../copy'
import {
  $recentModels,
  applyModelPickerFilters,
  connectedProviderCountBucket,
  DEFAULT_MODEL_PICKER_FILTER_STATE,
  describeProviderFilter,
  describeTaskFilter,
  isProviderFilterApplied,
  isTaskFilterApplied,
  modelPickerKey,
  providerDisplayName,
  recordRecentModel,
  resetRecentModels
} from '../filter-state'

const providers: ModelOptionProvider[] = [
  { models: ['zeta', 'alpha', 'alpha-fast', 'beta'], name: 'Google', slug: 'google' },
  { models: ['delta', 'gamma'], name: 'OpenRouter', slug: 'openrouter' }
]

const copy = modelPickerCopy('en')

beforeEach(() => {
  resetRecentModels()
})

describe('model picker filter state', () => {
  it('treats provider and task filters as independent applied states', () => {
    expect(isProviderFilterApplied(DEFAULT_MODEL_PICKER_FILTER_STATE)).toBe(false)
    expect(isTaskFilterApplied(DEFAULT_MODEL_PICKER_FILTER_STATE)).toBe(false)
    expect(isProviderFilterApplied({ ...DEFAULT_MODEL_PICKER_FILTER_STATE, providerId: 'google' })).toBe(true)
    expect(isTaskFilterApplied({ ...DEFAULT_MODEL_PICKER_FILTER_STATE, favoritesOnly: true })).toBe(true)
    expect(isTaskFilterApplied({ ...DEFAULT_MODEL_PICKER_FILTER_STATE, sort: 'coding' })).toBe(true)
  })

  it('narrows to one provider without touching the catalog order', () => {
    const result = applyModelPickerFilters({
      favoriteKeys: [],
      providers,
      state: { ...DEFAULT_MODEL_PICKER_FILTER_STATE, providerId: 'openrouter' }
    })

    expect(result.map(provider => provider.slug)).toEqual(['openrouter'])
    expect(result[0].models).toEqual(['delta', 'gamma'])
    // The source provider object is never mutated.
    expect(providers[1].models).toEqual(['delta', 'gamma'])
  })

  it('keeps only favorites, including a fast sibling of a favorited base', () => {
    const result = applyModelPickerFilters({
      favoriteKeys: [modelPickerKey('google', 'alpha'), modelPickerKey('google', 'beta')],
      providers,
      state: { ...DEFAULT_MODEL_PICKER_FILTER_STATE, favoritesOnly: true }
    })

    expect(result[0].models).toEqual(['alpha', 'alpha-fast', 'beta'])
    expect(result[1].models).toEqual([])
  })

  it('orders recent picks first with an alphabetical tiebreak', () => {
    recordRecentModel('google', 'zeta', 1000)
    recordRecentModel('google', 'beta', 2000)

    const result = applyModelPickerFilters({
      favoriteKeys: [],
      providers,
      recentUses: $recentModels.get(),
      state: { ...DEFAULT_MODEL_PICKER_FILTER_STATE, sort: 'recent' }
    })

    expect(result[0].models).toEqual(['beta', 'zeta', 'alpha', 'alpha-fast'])
  })

  it('sorts benchmark ranks ascending and keeps unranked models in curated order', () => {
    const ranked: ModelOptionProvider[] = [
      {
        models: ['zeta', 'alpha', 'beta'],
        name: 'Google',
        slug: 'google',
        taskRanks: {
          alpha: { coding: 2 },
          beta: { coding: 1 },
          zeta: { coding: 9 }
        }
      }
    ]
    const result = applyModelPickerFilters({
      favoriteKeys: [],
      providers: ranked,
      state: { ...DEFAULT_MODEL_PICKER_FILTER_STATE, sort: 'coding' }
    })

    expect(result[0].models).toEqual(['beta', 'alpha', 'zeta'])
  })

  it('never invents ranks: unranked providers keep their curated order', () => {
    const result = applyModelPickerFilters({
      favoriteKeys: [],
      providers,
      state: { ...DEFAULT_MODEL_PICKER_FILTER_STATE, sort: 'everyday' }
    })

    expect(result[0].models).toEqual(['zeta', 'alpha', 'alpha-fast', 'beta'])
    expect(result[1].models).toEqual(['delta', 'gamma'])
  })

  it('buckets connected providers and describes the active filters for assistive tech', () => {
    expect(connectedProviderCountBucket(0)).toBe('0')
    expect(connectedProviderCountBucket(1)).toBe('1')
    expect(connectedProviderCountBucket(3)).toBe('2-3')
    expect(connectedProviderCountBucket(4)).toBe('4+')

    expect(describeProviderFilter(DEFAULT_MODEL_PICKER_FILTER_STATE, providers, copy)).toBe(
      'Provider filter: all providers'
    )
    expect(
      describeProviderFilter({ ...DEFAULT_MODEL_PICKER_FILTER_STATE, providerId: 'google' }, providers, copy)
    ).toBe('Provider filter: Google')
    expect(describeTaskFilter(DEFAULT_MODEL_PICKER_FILTER_STATE, copy)).toBe('Task filter: none')
    expect(describeTaskFilter({ ...DEFAULT_MODEL_PICKER_FILTER_STATE, favoritesOnly: true }, copy)).toBe(
      'Task filter: favorites only'
    )
    expect(describeTaskFilter({ ...DEFAULT_MODEL_PICKER_FILTER_STATE, sort: 'coding' }, copy)).toBe(
      'Task filter: sorted by Coding tasks'
    )
    expect(
      describeTaskFilter({ ...DEFAULT_MODEL_PICKER_FILTER_STATE, favoritesOnly: true, sort: 'everyday' }, copy)
    ).toBe('Task filter: favorites only, sorted by Everyday tasks')
  })

  it('ships Arabic and Russian tables for every key alongside the other bundled locales', () => {
    const ar = modelPickerCopy('ar')
    const ru = modelPickerCopy('ru')

    expect(Object.keys(ar).sort()).toEqual(Object.keys(copy).sort())
    expect(Object.keys(ru).sort()).toEqual(Object.keys(copy).sort())
    expect(ar.filter).not.toBe(copy.filter)
    expect(ru.aboutTaskRankings).not.toBe(copy.aboutTaskRankings)
    expect(modelPickerCopy('ar-SA').filter).toBe(ar.filter)
    expect(modelPickerCopy('ru-RU').filter).toBe(ru.filter)
  })

  it('promotes a re-used model to the front without duplicating it', () => {
    recordRecentModel('google', 'alpha', 1000)
    recordRecentModel('google', 'beta', 2000)
    recordRecentModel('google', 'alpha', 3000)

    expect($recentModels.get().map(entry => entry.key)).toEqual([
      modelPickerKey('google', 'alpha'),
      modelPickerKey('google', 'beta')
    ])
  })

  it('capitalizes bare lowercase custom provider names without changing other labels', () => {
    expect(providerDisplayName('custom')).toBe('Custom')
    expect(providerDisplayName('Anthropic')).toBe('Anthropic')
    expect(providerDisplayName('Custom endpoint')).toBe('Custom endpoint')
    expect(providerDisplayName('xAI')).toBe('xAI')
    expect(
      describeProviderFilter(
        { ...DEFAULT_MODEL_PICKER_FILTER_STATE, providerId: 'custom' },
        [{ name: 'custom', slug: 'custom' }],
        copy
      )
    ).toContain('Custom')
  })
})
