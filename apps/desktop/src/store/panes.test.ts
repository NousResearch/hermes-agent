// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import {
  $paneHeightOverride,
  $paneOpen,
  $paneState,
  $paneStates,
  $paneWidthOverride,
  clearPaneWidthOverride,
  ensurePaneRegistered,
  getPaneStateSnapshot,
  setPaneOpen,
  setPaneWidthOverride,
  togglePane
} from './panes'
import { $shellChoice } from './shell-variant'

// These contracts pin the classic shell's layout keys; the redesign keeps its own (`.portal`).
$shellChoice.set(false)

const STORAGE_KEY = 'hermes.desktop.paneStates.v1'

describe('panes store', () => {
  beforeEach(() => {
    $paneStates.set({})
    window.localStorage.clear()
  })

  afterEach(() => {
    $paneStates.set({})
    window.localStorage.clear()
  })

  describe('ensurePaneRegistered', () => {
    it('is a no-op when the pane already exists', () => {
      ensurePaneRegistered('files', { open: false })
      ensurePaneRegistered('files', { open: true })

      expect(getPaneStateSnapshot('files')?.open).toBe(false)
    })

    it('preserves an existing widthOverride when re-registering', () => {
      ensurePaneRegistered('files', { open: true })
      setPaneWidthOverride('files', 360)
      ensurePaneRegistered('files', { open: false })

      expect(getPaneStateSnapshot('files')?.widthOverride).toBe(360)
    })
  })

  describe('setPaneOpen / togglePane', () => {
    it('togglePane flips the current value', () => {
      ensurePaneRegistered('files', { open: false })
      togglePane('files')
      togglePane('files')
      togglePane('files')

      expect(getPaneStateSnapshot('files')?.open).toBe(true)
    })

    it('togglePane on an unregistered id starts from false', () => {
      togglePane('ephemeral')

      expect(getPaneStateSnapshot('ephemeral')?.open).toBe(true)
    })

    it('preserves widthOverride across open/close changes', () => {
      ensurePaneRegistered('files', { open: true })
      setPaneWidthOverride('files', 280)
      setPaneOpen('files', false)
      setPaneOpen('files', true)

      expect(getPaneStateSnapshot('files')?.widthOverride).toBe(280)
    })
  })

  describe('width overrides', () => {
    it('clearPaneWidthOverride removes the override', () => {
      ensurePaneRegistered('files', { open: true })
      setPaneWidthOverride('files', 300)
      clearPaneWidthOverride('files')

      expect(getPaneStateSnapshot('files')?.widthOverride).toBeUndefined()
    })

    it('width override is NOT in-memory only, and is persisted across reloads', () => {
      ensurePaneRegistered('files', { open: true })
      setPaneWidthOverride('files', 300)

      const persisted = window.localStorage.getItem(STORAGE_KEY)

      expect(persisted).not.toBeNull()
      expect(JSON.parse(persisted ?? '{}')).toEqual({ files: { open: true, widthOverride: 300 } })
    })

    it('open flag is persisted across changes', () => {
      ensurePaneRegistered('files', { open: false })
      setPaneOpen('files', true)

      const persisted = window.localStorage.getItem(STORAGE_KEY)

      expect(persisted).not.toBeNull()
      expect(JSON.parse(persisted ?? '{}')).toEqual({ files: { open: true } })
    })
  })

  describe('derived atoms', () => {
    it('$paneOpen reflects the pane state', () => {
      const open$ = $paneOpen('files')
      expect(open$.get()).toBe(false)

      ensurePaneRegistered('files', { open: true })
      expect(open$.get()).toBe(true)

      setPaneOpen('files', false)
      expect(open$.get()).toBe(false)
    })

    it('$paneWidthOverride reflects the width', () => {
      const width$ = $paneWidthOverride('files')
      expect(width$.get()).toBeUndefined()

      ensurePaneRegistered('files', { open: true })
      setPaneWidthOverride('files', 240)
      expect(width$.get()).toBe(240)
    })
  })
})

describe('per-pane atom caches', () => {
  it('release each pane id once nothing subscribes', () => {
    const ids = Array.from({ length: 50 }, (_, index) => `session-tile:${index}`)
    const factories = [$paneOpen, $paneState, $paneWidthOverride, $paneHeightOverride]
    const mounted = factories.flatMap(factory => ids.map(id => ({ atom: factory(id), factory, id })))

    mounted.forEach(entry => entry.atom.subscribe(() => undefined)())

    // Closed session tiles used to keep four atoms each for the window's lifetime.
    expect(mounted.filter(entry => entry.factory(entry.id) === entry.atom)).toHaveLength(0)
  })
})
