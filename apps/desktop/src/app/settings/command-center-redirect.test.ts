import { expect, it } from 'vitest'

import { commandCenterRedirectTarget } from './command-center-redirect'

it('sends the retired Sessions panel to Chats', () => {
  expect(commandCenterRedirectTarget('?section=sessions')).toBe('/')
})

it('sends usage to Settings ▸ Usage', () => {
  expect(commandCenterRedirectTarget('?section=usage')).toBe('/settings?tab=usage')
})

it.each(['?section=system', '?section=maintenance', '', '?foo=bar'])(
  'sends %s to Settings ▸ System',
  search => {
    expect(commandCenterRedirectTarget(search)).toBe('/settings?tab=system')
  }
)
