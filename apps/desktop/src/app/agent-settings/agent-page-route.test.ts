import { describe, expect, it } from 'vitest'

import { agentPageHref, type AgentPageRoute, agentPluginSettingsHref, agentSettingsPage } from './agent-page-route'
import { agentSettingsFullHref } from './settings-routes'

const owner = { connectionId: 'local', profile: 'default' }

const page = (search: string) => agentSettingsPage(new URLSearchParams(search))

describe('agent page routing (HADESK-380)', () => {
  it('opens the Overview with no parameters', () => {
    expect(page('')).toEqual({ choice: null, kind: 'overview' })
  })

  it('keeps a deep link to the full section when the escape hatch asks for it', () => {
    expect(page('panel=settings&tab=config:model&full=1')).toEqual({ kind: 'legacy', section: 'model' })
    expect(page('panel=settings&tab=config:voice&full=1')).toEqual({ kind: 'legacy', section: 'voice' })
    expect(page('panel=settings&tab=config:chat&full=1')).toEqual({ kind: 'legacy', section: 'chat' })
    expect(page('panel=settings&tab=config:safety&full=1')).toEqual({ kind: 'legacy', section: 'safety' })
    expect(page('panel=settings&tab=config:memory&full=1')).toEqual({ kind: 'legacy', section: 'memory' })
    expect(page('panel=settings&tab=config:browser&full=1')).toEqual({ kind: 'legacy', section: 'browser' })
  })

  it('accepts view=full as the same escape hatch', () => {
    expect(page('panel=settings&tab=config:model&view=full')).toEqual({ kind: 'legacy', section: 'model' })
  })

  it('writes the full settings escape link pinned to the agent', () => {
    const href = agentSettingsFullHref(owner, 'voice')
    const params = new URLSearchParams(href.split('?')[1])

    expect(href.startsWith('/settings?')).toBe(true)
    expect(params.get('tab')).toBe('config:voice')
    expect(params.get('full')).toBe('1')
    expect(params.get('agentProfile')).toBe('default')
    expect(params.get('connection')).toBe('local')
  })

  it('keeps every old settings link working', () => {
    expect(page('panel=history')).toEqual({ choice: null, kind: 'overview' })
    expect(page('panel=settings&tab=agent:instructions')).toEqual({ kind: 'instructions' })
    expect(page('panel=settings&tab=agent:general')).toEqual({ kind: 'legacy', section: 'general' })
    expect(page('panel=messaging')).toEqual({ kind: 'legacy', section: 'messaging' })
    expect(page('panel=settings&tab=agent:providers')).toEqual({ kind: 'legacy', section: 'providers' })
    expect(page('panel=settings&tab=agent:workspace')).toEqual({ kind: 'legacy', section: 'workspace' })
    expect(page('panel=settings&tab=agent:limits')).toEqual({ kind: 'legacy', section: 'limits' })
    expect(page('tab=keys')).toEqual({ kind: 'legacy', section: 'tools-advanced' })
  })

  it('opens the matching choice sheet for a choice section link', () => {
    expect(page('panel=settings&tab=config:model')).toEqual({ choice: 'model', kind: 'overview' })
    expect(page('panel=settings&tab=config:chat')).toEqual({ choice: 'style', kind: 'overview' })
    expect(page('panel=settings&tab=config:voice')).toEqual({ kind: 'legacy', section: 'voice' })
    expect(page('panel=settings&tab=config:safety')).toEqual({
      choice: 'approvals',
      kind: 'overview',
    })
    expect(page('panel=settings&tab=agent:name')).toEqual({ choice: 'name', kind: 'overview' })
  })

  it('opens collection pages for every collection link', () => {
    expect(page('panel=capabilities&tab=skills')).toEqual({ collection: 'skills', kind: 'collection' })
    expect(page('panel=capabilities&tab=toolsets')).toEqual({ collection: 'actions', kind: 'collection' })
    expect(page('panel=capabilities&tab=plugins')).toEqual({ collection: 'plugins', kind: 'collection' })
    expect(page('panel=settings&tab=config:memory')).toEqual({ collection: 'memory', kind: 'collection' })
    expect(page('panel=settings&tab=config:browser')).toEqual({ collection: 'browser', kind: 'collection' })
  })

  it('keeps a deep link to a config field on the editor page', () => {
    expect(page('panel=settings&tab=config:model&page=delegation')).toEqual({ kind: 'legacy', section: 'model' })
    expect(page('panel=settings&tab=agent:chat')).toEqual({ kind: 'legacy', section: 'chat' })
    expect(page('panel=settings&tab=agent:tools-advanced')).toEqual({ kind: 'legacy', section: 'tools-advanced' })
  })

  it('sends the old routines section link to the Routines page', () => {
    expect(page('panel=settings&tab=agent:schedules')).toEqual({ kind: 'routines' })
    expect(agentPageHref(owner, { kind: 'routines' })).toBe('/cron')
  })

  it('sends the old Connected apps link to the Connections page for that agent', () => {
    expect(page('panel=settings&tab=agent:apps')).toEqual({ kind: 'connections' })
    expect(agentPageHref(owner, { kind: 'connections' })).toBe('/connections?agentProfile=default&connection=local')
  })

  it('writes links that resolve back to the page they name', () => {
    const routes: AgentPageRoute[] = [
      { choice: null, kind: 'overview' },
      { choice: 'name', kind: 'overview' },
      { choice: 'style', kind: 'overview' },
      { choice: 'model', kind: 'overview' },
      { choice: 'approvals', kind: 'overview' },
      { kind: 'instructions' },
      { collection: 'skills', kind: 'collection' },
      { collection: 'actions', kind: 'collection' },
      { collection: 'plugins', kind: 'collection' },
      { collection: 'memory', kind: 'collection' },
      { collection: 'browser', kind: 'collection' }
    ]

    for (const route of routes) {
      const href = agentPageHref(owner, route)
      const params = new URLSearchParams(href.split('?')[1])

      expect(agentSettingsPage(params)).toEqual(route)
      expect(params.get('agentProfile')).toBe('default')
      expect(params.get('connection')).toBe('local')
    }
  })

  it('writes an agent plugin settings link with agent=<key> (never desktop plugin=) that resolves to legacy plugins', () => {
    const href = agentPluginSettingsHref(owner, 'review-notes')
    const params = new URLSearchParams(href.split('?')[1])

    expect(params.get('agent')).toBe('review-notes')
    expect(params.get('plugin')).toBeNull()
    expect(params.get('tab')).toBe('plugins')
    expect(params.get('agentProfile')).toBe('default')
    expect(params.get('connection')).toBe('local')
    expect(agentSettingsPage(params)).toEqual({ kind: 'legacy', section: 'plugins' })
  })
})
