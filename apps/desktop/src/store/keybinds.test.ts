// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const STORAGE_KEY = 'hermes.desktop.keybinds'

function storedDiff(): Record<string, string[]> {
  return JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? '{}')
}

const DEMO_CONTRIBUTION = {
  data: { id: 'demo.late', label: 'Demo', run: () => undefined },
  id: 'demo:late',
  plugin: 'demo'
}

async function loadWithLateShortcut() {
  const store = await import('./keybinds')
  const { registry } = await import('@/contrib/registry')
  const { KEYBINDS_AREA } = await import('@/lib/keybinds/actions')
  registry.register({
    area: KEYBINDS_AREA,
    ...DEMO_CONTRIBUTION,
    data: { ...DEMO_CONTRIBUTION.data, defaults: ['mod+alt+j'] }
  })

  return store
}

// #116331: the writer (`persistBindings`) diffs over the action universe at
// call time, while the reader keeps unknown ids verbatim for plugins that
// register late. A persist that runs while a contributed action is not (yet /
// any more) registered must not wipe its stored override.
describe('keybinds store persist vs late-registered contributed actions', () => {
  beforeEach(() => {
    window.localStorage.clear()
    vi.resetModules()
  })

  it.each([
    { choice: 'untouched', saved: undefined },
    { choice: 'explicitly cleared', saved: [] },
    { choice: 'rebound', saved: ['mod+alt+l'] }
  ])('preserves the $choice plugin shortcut across an unrelated rebind and reload', async ({ saved }) => {
    if (saved !== undefined) {
      const previous = await loadWithLateShortcut()
      previous.setBinding('demo.late', saved)
      vi.resetModules()
    }

    const expected = saved ?? ['mod+alt+j']
    const store = await loadWithLateShortcut()
    expect(store.bindingsFor('demo.late')).toEqual(expected)
    store.setBinding('session.new', ['mod+alt+k'])
    const persisted = storedDiff()

    vi.resetModules()
    const reloaded = await loadWithLateShortcut()
    expect(reloaded.bindingsFor('session.new')).toEqual(['mod+alt+k'])
    expect(reloaded.bindingsFor('demo.late')).toEqual(expected)
    expect(persisted['demo.late']).toEqual(saved)
  })

  it('keeps a plugin shortcut another window cleared when this window saves something else', async () => {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ 'demo.late': ['alt+y'] }))
    const store = await loadWithLateShortcut()
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ 'demo.late': [] }))
    store.setBinding('session.new', ['mod+alt+k'])

    expect(storedDiff()).toEqual({ 'demo.late': [], 'session.new': ['mod+alt+k'] })
  })

  it('keeps stored overrides for plugin actions that register after boot', async () => {
    // A plugin-action rebind saved by an earlier session. The plugin has not
    // registered yet at boot, so the id is unknown to `keybindActionCatalog()`.
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ 'demo.late': ['mod+alt+l'] }))

    const { bindingsFor } = await import('./keybinds')

    // The boot-time subscribe persist must carry the unknown id forward
    // instead of overwriting storage with only the registered actions.
    expect(storedDiff()).toEqual({ 'demo.late': ['mod+alt+l'] })

    // Once the plugin registers, the saved rebind resolves for its action.
    const { registry } = await import('@/contrib/registry')
    const { KEYBINDS_AREA } = await import('@/lib/keybinds/actions')
    registry.register({ area: KEYBINDS_AREA, ...DEMO_CONTRIBUTION })
    expect(bindingsFor('demo.late')).toEqual(['mod+alt+l'])
  })

  it('keeps an override written after boot when the plugin unloads and another action is rebound', async () => {
    const { bindingsFor, setBinding } = await import('./keybinds')
    const { registry } = await import('@/contrib/registry')
    const { KEYBINDS_AREA } = await import('@/lib/keybinds/actions')

    const unload = registry.register({ area: KEYBINDS_AREA, ...DEMO_CONTRIBUTION })
    setBinding('demo.late', ['mod+alt+l'])
    expect(storedDiff()).toEqual({ 'demo.late': ['mod+alt+l'] })

    unload()
    setBinding('session.new', ['mod+shift+n'])

    expect(storedDiff()).toEqual({
      'demo.late': ['mod+alt+l'],
      'session.new': ['mod+shift+n']
    })
    expect(bindingsFor('demo.late')).toEqual(['mod+alt+l'])
  })

  it('keeps an explicitly cleared sidebar binding empty so mod+b can be unbound', async () => {
    const { $comboIndex, bindingsFor, setBinding } = await import('./keybinds')

    setBinding('view.toggleSidebar', [])

    expect(bindingsFor('view.toggleSidebar')).toEqual([])
    expect($comboIndex.get().get('mod+b')).toBeUndefined()
    expect(storedDiff()['view.toggleSidebar']).toEqual([])

    vi.resetModules()
    const reloaded = await import('./keybinds')

    expect(reloaded.bindingsFor('view.toggleSidebar')).toEqual([])
    expect(reloaded.$comboIndex.get().get('mod+b')).toBeUndefined()
  })

  it('indexes every action on a shared chord in order, tab slot ahead of profile switch', async () => {
    const { $comboIndex, conflictsFor, setBinding } = await import('./keybinds')

    const chord = (combo: string) => $comboIndex.get().get(combo) ?? []

    // Off macOS `ctrl+2` (session.slot.2) folds onto the same canonical chord;
    // the contract is the tab slot leads and the profile switch follows it.
    expect(chord('mod+2').slice(0, 2)).toEqual(['view.tabSlot.2', 'profile.switch.2'])

    // The layered pair is by design — neither side reports the other.
    expect(conflictsFor('view.tabSlot.2', 'mod+2')).not.toContain('profile.switch.2')
    expect(conflictsFor('profile.switch.2', 'mod+2')).not.toContain('view.tabSlot.2')

    // Rebinding either one changes only that one.
    setBinding('view.tabSlot.2', ['mod+alt+2'])
    expect(chord('mod+2')[0]).toBe('profile.switch.2')
    expect(chord('mod+alt+2').slice(0, 2)).toEqual(['view.tabSlot.2', 'profile.switch.11'])

    // A non-passthrough action landing on someone else's chord still conflicts.
    setBinding('session.new', ['mod+2'])
    expect(conflictsFor('session.new', 'mod+2')).toContain('profile.switch.2')
    expect(conflictsFor('profile.switch.2', 'mod+2')).toContain('session.new')
  })

  it('runs an action the user put on a chord before any shipped default there', async () => {
    const { $comboIndex, conflictsFor, resetBinding, setBinding } = await import('./keybinds')
    const { useKeybindHint } = await import('@/lib/keybinds/use-keybind-hint')

    const { result } = renderHook(() => useKeybindHint('view.editPreview'))
    expect(result.current).toMatch(/E$/)

    act(() => setBinding('keybinds.openPanel', ['mod+e']))
    expect($comboIndex.get().get('mod+e')).toEqual(['keybinds.openPanel', 'view.editPreview'])
    // The Edit button stops naming a chord that no longer edits, and both rows report the clash.
    expect(result.current).toBeNull()
    expect(conflictsFor('keybinds.openPanel', 'mod+e')).toEqual(['view.editPreview'])
    expect(conflictsFor('view.editPreview', 'mod+e')).toEqual(['keybinds.openPanel'])

    // Two shipped defaults keep their order.
    expect($comboIndex.get().get('mod+n')).toEqual(['agents.new', 'session.new'])

    act(() => resetBinding('keybinds.openPanel'))
    expect(result.current).toMatch(/E$/)
  })

  it('keeps the shipped order for a saved binding that still lists the default', async () => {
    const { $comboIndex, conflictsFor, setBinding } = await import('./keybinds')

    setBinding('session.new', ['mod+n', 'mod+alt+y'])
    setBinding('profile.switch.1', ['ctrl+1', 'mod+alt+u'])

    // New agent answers first on the Agents page, and tab numbers before profiles.
    expect($comboIndex.get().get('mod+n')).toEqual(['agents.new', 'session.new'])
    expect($comboIndex.get().get('mod+1')?.slice(0, 2)).toEqual(['view.tabSlot.1', 'profile.switch.1'])
    expect(conflictsFor('session.new', 'mod+n')).toEqual([])

    // The chord it was really moved to is the user's.
    setBinding('session.new', ['mod+n', 'mod+e'])
    expect($comboIndex.get().get('mod+e')).toEqual(['session.new', 'view.editPreview'])
  })

  it('clears bare Backspace and Delete but records modified chords', async () => {
    const keybinds = await import('./keybinds')

    expect(keybinds.captureStep('Backspace', null)).toEqual({ type: 'set', combos: [] })
    expect(keybinds.captureStep('Backspace', 'backspace')).toEqual({ type: 'set', combos: [] })
    expect(keybinds.captureStep('Backspace', 'mod+shift+backspace')).toEqual({
      type: 'set',
      combos: ['mod+shift+backspace']
    })
    expect(keybinds.captureStep('Delete', 'alt+delete')).toEqual({ type: 'set', combos: ['alt+delete'] })
    expect(keybinds.captureStep('Delete', 'delete')).toEqual({ type: 'set', combos: [] })
    expect(keybinds.captureStep('Escape', null)).toEqual({ type: 'cancel' })
    expect(keybinds.captureStep('b', null)).toEqual({ type: 'wait' })
    expect(keybinds.captureStep('b', 'mod+b')).toEqual({ type: 'set', combos: ['mod+b'] })
  })
})
