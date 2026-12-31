import { describe, expect, it } from 'vitest'

import type { DelegationModelMap } from '@/hermes'

import {
  draftFromRoute,
  removeRoute,
  routeFromDraft,
  toggleProfileRoute,
  upsertRoute,
  validateRouteDraft
} from './routes'

const route = (name: string, extra: Record<string, unknown> = {}) => ({
  name,
  description: `${name} route`,
  provider: 'openrouter',
  model: `m-${name}`,
  ...extra
})

describe('route editing keeps a default while routes exist', () => {
  it('names a default on the first route, follows a rename, and moves it off a deleted default', () => {
    let map: DelegationModelMap = { options: [], default: null }

    map = upsertRoute(map, null, route('fast'))
    map = upsertRoute(map, null, route('deep'))
    expect(map.default).toBe('fast')

    map = upsertRoute(map, 'fast', route('quick'))
    expect(map).toEqual({ options: [route('quick'), route('deep')], default: 'quick' })

    expect(removeRoute(map, 'quick')).toEqual({ options: [route('deep')], default: 'deep' })
    expect(removeRoute(removeRoute(map, 'quick'), 'deep')).toEqual({ options: [], default: null })

    let profiles = toggleProfileRoute({ profiles: [], default: null }, 'coder', true)
    profiles = toggleProfileRoute(profiles, 'researcher', true)
    expect(profiles.default).toBe('coder')
    expect(toggleProfileRoute(profiles, 'coder', false)).toEqual({
      profiles: [{ name: 'researcher' }],
      default: 'researcher'
    })
  })

  it('refuses incomplete or clashing drafts; an edit keeps keys the dialog does not edit and names its source', () => {
    const draft = {
      name: 'deep',
      description: '',
      provider: '',
      model: '',
      reasoning_effort: '',
      service_tier: '',
      daybreak: false
    }

    expect(validateRouteDraft(draft, ['deep'])).toEqual({
      name: 'duplicate',
      description: 'required',
      provider: 'required',
      model: 'required'
    })
    expect(validateRouteDraft({ ...draft, name: 'a b' }, []).name).toBe('spaces')
    // A hand-written endpoint route has no provider and stays valid.
    expect(validateRouteDraft({ ...draft, description: 'd', model: 'm' }, [], true)).toEqual({})

    const stored = route('local', {
      base_url: 'http://127.0.0.1:8080/v1',
      api_key: '«redacted:sk-…1234»',
      service_tier: 'fast'
    })

    // A rename sends the preview key back with the old name, so the server keeps the stored key.
    const saved = routeFromDraft({ ...draft, name: 'lan', description: 'Private', model: 'qwen' }, stored)

    expect(saved).toEqual({
      name: 'lan',
      original_name: 'local',
      description: 'Private',
      model: 'qwen',
      base_url: 'http://127.0.0.1:8080/v1',
      api_key: '«redacted:sk-…1234»'
    })
  })

  it('keeps a stored model alias until the draft picks a provider or model of its own', () => {
    const stored = { name: 'coder', description: 'Code', model_alias: 'lab' }
    const draft = { ...draftFromRoute(stored), reasoning_effort: 'high' }

    expect(validateRouteDraft(draft, [], false, true)).toEqual({})
    expect(routeFromDraft(draft, stored)).toEqual({
      name: 'coder',
      original_name: 'coder',
      description: 'Code',
      model_alias: 'lab',
      reasoning_effort: 'high'
    })
    expect(routeFromDraft({ ...draft, provider: 'anthropic', model: 'm' }, stored)).not.toHaveProperty('model_alias')
  })

  it('stores Daybreak only as true, and turning it off drops the key', () => {
    const stored = route('daybreak', { provider: 'openai-codex', model: 'gpt-6-sol', daybreak: true })
    const draft = draftFromRoute(stored)

    expect(draft.daybreak).toBe(true)
    expect(routeFromDraft(draft, stored).daybreak).toBe(true)
    expect('daybreak' in routeFromDraft({ ...draft, daybreak: false }, stored)).toBe(false)
    expect(draftFromRoute(route('plain', { daybreak: 'yes' })).daybreak).toBe(false)
  })
})
