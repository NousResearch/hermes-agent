import { afterEach, describe, expect, it } from 'vitest'

import type { Contribution } from '@/contrib/types'
import { setTabStripDefault } from '@/store/tabstrip-prefs'

import { rememberActivePane } from '../../workspace-scope'

import {
  resolveDisplayedGroupPanes,
  resolveTabStripVisible,
  type StripPane,
  tabStripVisibleForZone
} from './strip-visibility'

const tile = (): StripPane => ({ collapsePane: false, placement: 'main' })
const workspace = (): StripPane => ({ collapsePane: false, placement: 'main', uncloseable: true })
const toolPanel = (): StripPane => ({ collapsePane: true, placement: 'bottom' })
const sideChrome = (): StripPane => ({ collapsePane: false, placement: 'right' })

describe('auto (no stored choice)', () => {
  it('gives a lone workspace its strip so the tab and + stay on screen', () => {
    expect(resolveTabStripVisible({ shown: [workspace()] })).toBe(true)
    expect(resolveTabStripVisible({ shown: [workspace(), sideChrome()] })).toBe(true)
  })

  it('leaves standing side chrome alone in its own zone', () => {
    expect(resolveTabStripVisible({ shown: [sideChrome()] })).toBe(false)
  })

  it('has nothing to draw for an empty zone', () => {
    expect(resolveTabStripVisible({ shown: [] })).toBe(false)
  })
})

describe('the stored choice', () => {
  it('overrides auto in both directions', () => {
    expect(resolveTabStripVisible({ mode: 'always', shown: [workspace()] })).toBe(true)
    expect(resolveTabStripVisible({ mode: 'never', shown: [workspace(), sideChrome()] })).toBe(false)
  })
})

// THE invariant the old boolean could not hold. `never` used to sit above the
// force-visible rule, so hiding a zone that held only a closeable tile left a
// surface with no tab, no ✕ and no menu — the "how do I get it back" reports.
describe('no dead zone', () => {
  it('keeps the strip for a lone closeable tile even when the zone says never', () => {
    expect(resolveTabStripVisible({ mode: 'never', shown: [tile()] })).toBe(true)
  })

  it('keeps the strip for a lone tool panel even when the zone says never', () => {
    expect(resolveTabStripVisible({ mode: 'never', shown: [toolPanel()] })).toBe(true)
  })

  it('keeps the strip for a lone workspace even when the zone says never', () => {
    // Workspace cannot leave the tree, but Close still empties it to a draft
    // and + still opens a tab. Chromeless is a dead zone for those handles.
    expect(resolveTabStripVisible({ mode: 'never', shown: [workspace()] })).toBe(true)
  })

  it('still hides a zone that cannot strand anything', () => {
    // A stack is reachable by tab cycling, and hide-only chrome (sessions /
    // Bots) keeps its panes + ⌘⌥T — the invariant protects handles, it does
    // not veto hiding as such.
    expect(resolveTabStripVisible({ mode: 'never', shown: [toolPanel(), toolPanel()] })).toBe(false)
    expect(resolveTabStripVisible({ mode: 'never', shown: [sideChrome()] })).toBe(false)
    expect(resolveTabStripVisible({ mode: 'never', shown: [sideChrome(), sideChrome()] })).toBe(false)
  })
})

// The regression the rung above caused on its way to holding that invariant.
// The stranding check ran over the whole stack, so ONE closeable tile anywhere
// in a zone pinned the strip on at any tab count — and main is where tabs
// accumulate. Hide tabs (menu row AND ⌘⌥T) silently did nothing there, which
// reads as "hide tabs is broken", not as a stranding bug.
describe('hiding a stack that has other handles', () => {
  it('honors never once a closeable tile has a neighbor to cycle to', () => {
    expect(resolveTabStripVisible({ mode: 'never', shown: [workspace(), tile()] })).toBe(false)
    expect(resolveTabStripVisible({ mode: 'never', shown: [tile(), tile()] })).toBe(false)
    expect(resolveTabStripVisible({ mode: 'never', shown: [workspace(), tile(), tile()] })).toBe(false)
  })

  it('leaves those same stacks alone on auto', () => {
    // The stranding rung is resolved before `mode`, so a stack it no longer
    // claims must still reach the auto rule and keep its strip.
    expect(resolveTabStripVisible({ shown: [workspace(), tile()] })).toBe(true)
    expect(resolveTabStripVisible({ shown: [tile(), tile()] })).toBe(true)
  })
})

// A full-page view is not a tab-able surface, and it lifts itself the moment
// the chat comes back — so it outranks even the stranding rule and, unlike
// `mode`, is never written to the tree.
describe('a full-page view', () => {
  it('suppresses the strip regardless of what the zone holds or says', () => {
    expect(resolveTabStripVisible({ headerVeto: true, mode: 'always', shown: [tile()] })).toBe(false)
    expect(resolveTabStripVisible({ headerVeto: true, shown: [workspace(), tile()] })).toBe(false)
  })

  it('keeps the strip when a tab the user opened is in the zone', () => {
    const opened = (): StripPane => ({ collapsePane: false, placement: 'main', tabPeer: true })

    expect(resolveTabStripVisible({ headerVeto: true, shown: [workspace(), opened()] })).toBe(true)
    expect(resolveTabStripVisible({ headerVeto: true, mode: 'never', shown: [workspace(), opened()] })).toBe(false)
  })
})

// Every launch and client update lands on a lone workspace. Chromeless, that
// layout had no session switcher, no Close and no "+" (#89350).
describe('a lone workspace', () => {
  it('keeps its strip whatever the zone says', () => {
    expect(resolveTabStripVisible({ shown: [workspace()] })).toBe(true)
    expect(resolveTabStripVisible({ mode: 'never', shown: [workspace()] })).toBe(true)
    // Standing side chrome never joins the tabbed workflow.
    expect(resolveTabStripVisible({ shown: [sideChrome()] })).toBe(false)
  })
})

// The adapter both TreeGroup and the store call. Its job is to read the same
// chrome flags and fold in the app-wide default on both paths, so the strip on
// screen and the toggle command can never disagree.
describe('tabStripVisibleForZone', () => {
  const contributions: Record<string, Contribution> = {
    terminal: { area: 'panes', data: { placement: 'bottom' }, id: 'terminal', render: () => null, title: 'terminal' },
    'tile:a': { area: 'panes', data: { placement: 'main' }, id: 'tile:a', render: () => null, title: 'tile' },
    workspace: {
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'chat'
    }
  }

  const visible = (shown: string[], mode?: 'always' | 'never') =>
    tabStripVisibleForZone({
      active: shown[0],
      isCollapsePane: id => id === 'terminal',
      mode,
      paneFor: id => contributions[id],
      shown
    })

  afterEach(() => setTabStripDefault('auto'))

  it('reads placement, uncloseable and collapse off the contributions', () => {
    expect(visible(['workspace'])).toBe(true)
    expect(visible(['workspace'], 'never')).toBe(true)
    expect(visible(['tile:a'], 'never')).toBe(true)
    expect(visible(['terminal'], 'never')).toBe(true)
  })

  it('falls back to the app default when the zone has no choice', () => {
    setTabStripDefault('always')
    expect(visible(['workspace'])).toBe(true)

    setTabStripDefault('never')
    expect(visible(['workspace'])).toBe(true)
    expect(visible(['workspace', 'terminal'])).toBe(false)
  })

  it("lets a zone's own choice beat the app default", () => {
    setTabStripDefault('never')
    expect(visible(['workspace', 'terminal'], 'always')).toBe(true)

    setTabStripDefault('always')
    expect(visible(['workspace', 'terminal'], 'never')).toBe(false)
  })
})

describe('resolveDisplayedGroupPanes', () => {
  const contributions: Record<string, Contribution> = {
    files: {
      area: 'panes',
      data: { collapsible: true, placement: 'right' },
      id: 'files',
      render: () => null,
      title: 'Files'
    },
    plugin: { area: 'panes', data: { placement: 'main' }, id: 'plugin', render: () => null, title: 'Plugin' },
    workspace: {
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'Chat'
    }
  }
  const paneFor = (id: string) => contributions[id]

  it('filters unregistered, hidden, route-collapsed, and narrow-collapsible panes with explicit inputs', () => {
    const group = { active: 'files', panes: ['workspace', 'files', 'plugin', 'missing'] }
    const base = { hiddenPanes: new Set(['files']), narrow: false, paneFor }

    // Outside edit mode: toggle-hidden `files` and unregistered `missing` drop out, falling back to `workspace`.
    expect(resolveDisplayedGroupPanes(group, base)).toEqual({
      activeId: 'workspace',
      shown: ['workspace', 'plugin']
    })

    // Inside Advanced edit mode (`revealsHidden: true`): `files` stays displayed and remains active.
    expect(resolveDisplayedGroupPanes(group, { ...base, revealsHidden: true })).toEqual({
      activeId: 'files',
      shown: ['workspace', 'files', 'plugin']
    })

    // Narrow viewport drops collapsible panes even when revealed.
    expect(resolveDisplayedGroupPanes(group, { ...base, narrow: true, revealsHidden: true })).toEqual({
      activeId: 'workspace',
      shown: ['workspace', 'plugin']
    })

    // Callers that omit `routeCollapsed` (TreeGroup) keep route-collapsed panes mounted; callers that pass it drop them.
    const pluginActive = { ...group, active: 'plugin' }
    expect(resolveDisplayedGroupPanes(pluginActive, { ...base, hiddenPanes: new Set() })).toEqual({
      activeId: 'plugin',
      shown: ['workspace', 'files', 'plugin']
    })
    expect(
      resolveDisplayedGroupPanes(pluginActive, {
        ...base,
        hiddenPanes: new Set(),
        routeCollapsed: new Set(['plugin'])
      })
    ).toEqual({
      activeId: 'workspace',
      shown: ['workspace', 'files']
    })
  })

  it('uses remembered active pane when stored active is not displayed', () => {
    rememberActivePane('test-scope-display', 'plugin')

    expect(
      resolveDisplayedGroupPanes(
        { active: 'missing', panes: ['workspace', 'plugin', 'missing'] },
        { hiddenPanes: new Set(), memoryKey: 'test-scope-display', narrow: false, paneFor }
      )
    ).toEqual({
      activeId: 'plugin',
      shown: ['workspace', 'plugin']
    })
  })
})
