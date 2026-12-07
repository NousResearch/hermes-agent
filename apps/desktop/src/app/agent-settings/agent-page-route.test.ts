import { describe, expect, it } from 'vitest'

import { agentPageHref, type AgentPageRoute, agentSettingsPage } from './agent-page-route'
import { agentSettingsFullHref } from './settings-routes'

const owner = { connectionId: 'local', profile: 'default' }

const page = (search: string) => agentSettingsPage(new URLSearchParams(search))

describe('agent page routing (HADESK-380)', () => {
  it('opens the Overview with no parameters', () => {
    expect(page('')).toEqual({ choice: null, kind: 'overview', routineSheet: false })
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
    expect(page('panel=history')).toEqual({ kind: 'chats' })
    expect(page('panel=settings&tab=agent:instructions')).toEqual({ kind: 'instructions' })
    expect(page('panel=settings&tab=agent:general')).toEqual({ kind: 'legacy', section: 'general' })
    expect(page('panel=messaging')).toEqual({ kind: 'legacy', section: 'messaging' })
    expect(page('panel=settings&tab=agent:providers')).toEqual({ kind: 'legacy', section: 'providers' })
    expect(page('panel=settings&tab=agent:workspace')).toEqual({ kind: 'legacy', section: 'workspace' })
    expect(page('panel=settings&tab=agent:limits')).toEqual({ kind: 'legacy', section: 'limits' })
    expect(page('tab=keys')).toEqual({ kind: 'legacy', section: 'tools-advanced' })
  })

  it('opens the matching choice sheet for a choice section link', () => {
    expect(page('panel=settings&tab=config:model')).toEqual({ choice: 'model', kind: 'overview', routineSheet: false })
    expect(page('panel=settings&tab=config:chat')).toEqual({ choice: 'style', kind: 'overview', routineSheet: false })
    expect(page('panel=settings&tab=config:voice')).toEqual({ choice: 'voice', kind: 'overview', routineSheet: false })
    expect(page('panel=settings&tab=config:safety')).toEqual({
      choice: 'approvals',
      kind: 'overview',
      routineSheet: false
    })
    expect(page('panel=settings&tab=agent:name')).toEqual({ choice: 'name', kind: 'overview', routineSheet: false })
  })

  it('opens collection pages for every collection link', () => {
    expect(page('panel=capabilities&tab=skills')).toEqual({ collection: 'skills', kind: 'collection' })
    expect(page('panel=capabilities&tab=toolsets')).toEqual({ collection: 'actions', kind: 'collection' })
    expect(page('panel=capabilities&tab=plugins')).toEqual({ collection: 'addons', kind: 'collection' })
    expect(page('panel=settings&tab=config:memory')).toEqual({ collection: 'memory', kind: 'collection' })
    expect(page('panel=settings&tab=config:browser')).toEqual({ collection: 'browser', kind: 'collection' })
    expect(page('panel=settings&tab=agent:apps')).toEqual({ collection: 'apps', kind: 'collection' })
  })

  it('keeps a deep link to a config field on the editor page', () => {
    expect(page('panel=settings&tab=config:model&page=delegation')).toEqual({ kind: 'legacy', section: 'model' })
    expect(page('panel=settings&tab=agent:chat')).toEqual({ kind: 'legacy', section: 'chat' })
    expect(page('panel=settings&tab=agent:tools-advanced')).toEqual({ kind: 'legacy', section: 'tools-advanced' })
  })

  it('opens the routines summary sheet for its old section link', () => {
    expect(page('panel=settings&tab=agent:schedules')).toEqual({
      choice: null,
      kind: 'overview',
      routineSheet: true
    })
  })

  it('writes links that resolve back to the page they name', () => {
    const routes: AgentPageRoute[] = [
      { choice: null, kind: 'overview', routineSheet: false },
      { choice: 'name', kind: 'overview', routineSheet: false },
      { choice: 'style', kind: 'overview', routineSheet: false },
      { choice: 'voice', kind: 'overview', routineSheet: false },
      { choice: 'model', kind: 'overview', routineSheet: false },
      { choice: 'approvals', kind: 'overview', routineSheet: false },
      { choice: null, kind: 'overview', routineSheet: true },
      { kind: 'chats' },
      { kind: 'instructions' },
      { collection: 'skills', kind: 'collection' },
      { collection: 'actions', kind: 'collection' },
      { collection: 'addons', kind: 'collection' },
      { collection: 'memory', kind: 'collection' },
      { collection: 'browser', kind: 'collection' },
      { collection: 'apps', kind: 'collection' }
    ]

    for (const route of routes) {
      const href = agentPageHref(owner, route)
      const params = new URLSearchParams(href.split('?')[1])

      expect(agentSettingsPage(params)).toEqual(route)
      expect(params.get('agentProfile')).toBe('default')
      expect(params.get('connection')).toBe('local')
    }
  })
})
