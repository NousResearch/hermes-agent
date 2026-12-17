import { expect, it, vi } from 'vitest'

import type { OverlayNavGroup, OverlayNavLink } from '../overlays/overlay-split-layout'

import { redesignSettingsNavigation, settingsNavigationPresentation } from './redesign-navigation'

const group = (id: string, children?: OverlayNavLink[], active = false): OverlayNavGroup => ({
  id,
  label: id,
  active,
  icon: () => null,
  onSelect: vi.fn(),
  children
})

const flatten = (groups: OverlayNavLink[]): OverlayNavLink[] =>
  groups.flatMap(group => [group, ...flatten(group.children ?? [])])

it('retains every destination, including conditional and unknown future settings', () => {
  const account = group('pview:accounts')
  const key = group('pview:keys')

  const source = [
    group('providers', [account, key]),
    group('keys', [group('kview:tools')]),
    group('config:appearance'),
    group('notifications', [group('sounds')]),
    group('gateway'),
    group('web-access'),
    group('config:safety'),
    group('vault'),
    group('config:advanced'),
    group('config:workspace'),
    group('future-setting')
  ]

  const rearranged = flatten(redesignSettingsNavigation(source))
  expect(rearranged.map(link => link.id).sort()).toEqual(
    flatten(source)
      .map(link => link.id)
      .sort()
  )

  for (const link of rearranged) {
    link.onSelect()
    const original = flatten(source).find(item => item.id === link.id)!
    expect(original.onSelect).toHaveBeenCalled()
  }

  expect(source[0].children).toEqual([account, key])
})

it('highlights exactly the category containing the active child', () => {
  const result = redesignSettingsNavigation([
    group('config:appearance'),
    group('notifications', [group('sounds', undefined, true)], true),
    group('providers', [group('pview:accounts', undefined, true), group('pview:keys')], true)
  ])

  expect(result.find(link => link.id === 'notifications')?.active).toBe(true)
  expect(result.find(link => link.id === 'config:appearance')?.active).toBe(false)
  // Provider accounts are per-agent; they stay under their own group instead of leading the rail.
  expect(result.find(link => link.id === 'pview:accounts')).toBeUndefined()
  expect(result.find(link => link.id === 'providers')?.active).toBe(true)
})

it('keeps primary settings compact and exposes every advanced route within the three-level rail', () => {
  const result = redesignSettingsNavigation([
    group('providers', [group('pview:accounts'), group('pview:keys')]),
    group('billing', [group('billing:plans')]),
    group('usage'),
    group('config:model'),
    group('config:appearance'),
    group('notifications'),
    group('keybinds'),
    group('gateway'),
    group('sessions'),
    group('system'),
    group('about'),
    group('config:advanced', [group('advanced:runtime')]),
    group('config:voice', [group('voice:speaking')], true),
    group('plugins', [group('plugin:example', [group('plugin:example:details')])])
  ])

  expect(result.map(item => item.id)).toEqual([
    'billing',
    'usage',
    'config:model',
    'config:appearance',
    'notifications',
    'keybinds',
    'gateway',
    'sessions',
    'system',
    'about',
    'config:advanced'
  ])
  const advanced = result.find(item => item.id === 'config:advanced')!
  expect(advanced.active).toBe(true)
  expect(advanced.children?.find(item => item.id === 'plugins')?.children?.map(item => item.id)).toEqual([
    'plugin:example',
    'plugin:example:details'
  ])
  expect(advanced.children?.every(item => (item.children ?? []).every(child => !child.children))).toBe(true)
})

it('preserves classic navigation and subpage headings while simplifying redesigned landings', () => {
  const shortcuts = group('shortcuts', undefined, true)
  const keyboard = group('keybinds', [shortcuts], true)
  const source = [keyboard]
  const classic = settingsNavigationPresentation(source, false, 'keybinds', 'shortcuts')
  expect(classic.groups).toBe(source)
  expect(classic.headerGroup).toBe(keyboard)
  expect(classic.headerChild).toBe(shortcuts)

  const redesigned = settingsNavigationPresentation(source, true, 'keybinds', 'shortcuts')
  expect(redesigned.headerGroup?.id).toBe('keybinds')
  expect(redesigned.headerChild).toBeUndefined()
})

it('names destinations per the redesign while keeping advanced subpage headings', () => {
  const billing = group('billing', undefined, true)

  const presentation = settingsNavigationPresentation([billing], true, 'billing', undefined, {
    billing: 'Account & Plan'
  })

  expect(presentation.groups[0].label).toBe('Account & Plan')
  expect(presentation.headerGroup?.label).toBe('Account & Plan')
  expect(settingsNavigationPresentation([billing], false, 'billing', undefined, { billing: 'x' }).headerGroup).toBe(
    billing
  )

  const speaking = group('speaking', undefined, true)
  const voice = group('config:voice', [speaking], true)
  const source = [voice, group('config:advanced')]
  const presentation2 = settingsNavigationPresentation(source, true, 'config:voice', 'speaking')
  expect(presentation2.headerGroup).toBe(voice)
  expect(presentation2.headerChild).toBe(speaking)
  expect(presentation2.groups.find(item => item.id === 'config:advanced')?.active).toBe(true)
})

it('lands Account & Plan on the billing overview without a lone sub-page row or breadcrumb', () => {
  const overview = group('bview:overview', undefined, true)
  const billing = group('billing', [overview], true)
  const presentation = settingsNavigationPresentation([billing], true, 'billing', undefined)
  expect(presentation.groups[0].children).toBeUndefined()
  expect(presentation.headerChild).toBeUndefined()
})

it('draws one-page destinations without their own subpage rows but keeps related pages filed under them', () => {
  const connection = group('gateway:connection', undefined, true)
  const webAccess = group('web-access')
  const gateway = group('gateway', [connection], true)
  const about = group('about', [group('about:updates', undefined, true), group('about:uninstall')], true)

  const redesigned = settingsNavigationPresentation([gateway, webAccess, about], true, 'gateway', 'connection')
  const gatewayRow = redesigned.groups.find(item => item.id === 'gateway')
  expect(gatewayRow?.children?.map(child => child.id)).toEqual(['web-access'])
  expect(redesigned.groups.find(item => item.id === 'about')?.children).toBeUndefined()
  expect(redesigned.headerChild).toBeUndefined()

  const classic = settingsNavigationPresentation([gateway, webAccess, about], false, 'gateway', 'connection')
  expect(classic.groups.find(item => item.id === 'about')?.children).toHaveLength(2)
})

it('draws Safety as one page under Advanced, whichever subpage a link names', () => {
  const approvals = group('config:safety:approvals')
  const checkpoints = group('config:safety:checkpoints', undefined, true)
  const safety = group('config:safety', [approvals, checkpoints], true)
  const source = [safety, group('vault'), group('config:advanced')]

  const redesigned = settingsNavigationPresentation(source, true, 'config:safety', 'checkpoints')
  const advanced = redesigned.groups.find(item => item.id === 'config:advanced')
  const row = advanced?.children?.find(item => item.id === 'config:safety')
  expect(row?.active).toBe(true)
  expect(row?.children).toBeUndefined()
  expect(advanced?.children?.map(item => item.id)).toEqual(['config:safety', 'vault'])
  expect(redesigned.headerGroup).toBe(safety)
  expect(redesigned.headerChild).toBeUndefined()

  const classic = settingsNavigationPresentation(source, false, 'config:safety', 'checkpoints')
  expect(classic.groups[0].children).toEqual([approvals, checkpoints])
  expect(classic.headerChild).toBe(checkpoints)
})

it('keeps Providers and Tools & Keys as top-level pages, with no breadcrumb', () => {
  const accounts = group('pview:accounts', undefined, true)
  const tools = group('kview:tools', undefined, true)
  const providers = group('providers', [accounts], true)
  const keys = group('keys', [tools], true)
  const source = [providers, keys, group('config:advanced')]

  const providerPage = settingsNavigationPresentation(source, true, 'providers', 'accounts')
  expect(providerPage.headerGroup?.label).toBe('providers')
  expect(providerPage.headerChild).toBeUndefined()

  const keysPage = settingsNavigationPresentation(
    [group('providers'), group('keys', [tools], true), group('config:advanced')],
    true,
    'keys',
    'tools'
  )
  expect(keysPage.headerGroup?.label).toBe('keys')
  expect(keysPage.headerChild).toBeUndefined()

  // A Settings subpage keeps its trail: Settings › Section › Page, while the Models landing drops Main.
  const main = group('config:model:main', undefined, true)
  const delegation = group('config:model:delegation', undefined, true)
  const modelLanding = settingsNavigationPresentation(
    [group('config:model', [main], true), group('config:advanced')],
    true,
    'config:model',
    'main'
  )
  expect(modelLanding.headerGroup?.label).toBe('config:model')
  expect(modelLanding.headerChild).toBeUndefined()

  const modelSubpage = settingsNavigationPresentation(
    [group('config:model', [delegation], true), group('config:advanced')],
    true,
    'config:model',
    'delegation'
  )
  expect(modelSubpage.headerGroup?.label).toBe('config:model')
  expect(modelSubpage.headerChild?.label).toBe('config:model:delegation')
})

it('draws Advanced as one page under Advanced, with no breadcrumb on any of its tabs', () => {
  const runtime = group('config:advanced:runtime', undefined, true)
  const advanced = group('config:advanced', [runtime], true)

  const page = settingsNavigationPresentation([advanced], true, 'config:advanced', 'runtime')
  expect(page.headerGroup?.label).toBe('config:advanced')
  expect(page.headerChild).toBeUndefined()
  expect(page.headerGroupNavigable).toBe(false)
})

it('marks the middle crumb navigable only when clicking it reaches a different page', () => {
  const main = group('config:model:main', undefined, true)
  const fallbacks = group('config:model:fallbacks')
  const modelAtDefault = group('config:model', [main, fallbacks], true)

  // On the first/default child with no overview, group.onSelect re-selects the same page.
  expect(
    settingsNavigationPresentation([modelAtDefault, group('config:advanced')], true, 'config:model', 'main')
      .headerGroupNavigable
  ).toBe(false)
  expect(
    settingsNavigationPresentation([modelAtDefault, group('config:advanced')], false, 'config:model', 'main')
      .headerGroupNavigable
  ).toBe(false)

  // On a non-default child, group.onSelect navigates back to the first child.
  const modelAtSecond = group(
    'config:model',
    [group('config:model:main'), group('config:model:fallbacks', undefined, true)],
    true
  )
  expect(
    settingsNavigationPresentation([modelAtSecond, group('config:advanced')], true, 'config:model', 'fallbacks')
      .headerGroupNavigable
  ).toBe(true)

  // Single-page destinations still navigate back to their landing when a deep-linked subpage is open.
  const notifications = group(
    'notifications',
    [group('notifications:alerts'), group('notifications:sounds', undefined, true)],
    true
  )
  expect(settingsNavigationPresentation([notifications], true, 'notifications', 'sounds').headerGroupNavigable).toBe(
    true
  )

  // A group with its own overview (Plugins) keeps its crumb and stays navigable even on child[0].
  const pluginEntry = group('plugins:desktop:weather:main', undefined, true)
  const plugins: OverlayNavGroup = { ...group('plugins', [pluginEntry], true), hasOverview: true }
  const pluginPresentation = settingsNavigationPresentation(
    [plugins, group('config:advanced')],
    true,
    'plugins',
    undefined
  )
  expect(pluginPresentation.headerChild).toBe(pluginEntry)
  expect(pluginPresentation.headerGroupNavigable).toBe(true)
})
