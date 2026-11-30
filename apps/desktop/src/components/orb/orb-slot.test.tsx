// @vitest-environment jsdom
import { act, cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import {
  $activeOrbId,
  DEFAULT_ORB_ID,
  ORB_RENDERER_AREA,
  type OrbMountInit,
  type OrbRenderer,
  type OrbRendererContribution
} from '@/lib/orb-renderers'

import { OrbSlot } from './orb-slot'

const fallback = <span data-testid="builtin">built-in</span>

function fakeOrb() {
  const renderer: OrbRenderer = { destroy: vi.fn(), setLevel: vi.fn(), setState: vi.fn() }

  const mount = vi.fn((el: HTMLElement, _init: OrbMountInit) => {
    el.innerHTML = '<i data-testid="orb-drawn"></i>'

    return renderer
  })

  return { mount, renderer }
}

function register(id: string, data: OrbRendererContribution) {
  return registry.register({ area: ORB_RENDERER_AREA, data, id, source: 'plugin:test' })
}

describe('OrbSlot', () => {
  afterEach(() => {
    cleanup()
    $activeOrbId.set(null)
  })

  it('draws the built-in indicator when no orb is registered', () => {
    render(<OrbSlot fallback={fallback} state="thinking" />)

    expect(screen.getByTestId('builtin')).toBeTruthy()
    expect(globalThis.document.querySelector('[data-slot="orb-slot"]')).toBeNull()
  })

  it('mounts a registered orb at the requested size and state, and hides the built-in one', () => {
    const { mount } = fakeOrb()
    const dispose = register('t:orb', { mount })

    try {
      render(<OrbSlot fallback={fallback} size={24} state="listening" />)

      expect(screen.queryByTestId('builtin')).toBeNull()
      expect(screen.getByTestId('orb-drawn')).toBeTruthy()
      expect(mount).toHaveBeenCalledTimes(1)
      expect(mount.mock.calls[0]?.[1]).toEqual({ level: 0, size: 24, state: 'listening' })

      const host = globalThis.document.querySelector<HTMLElement>('[data-slot="orb-slot"]')

      expect(host?.style.width).toBe('24px')
      expect(host?.dataset.orb).toBe('t:orb')
    } finally {
      act(() => dispose())
    }
  })

  it('forwards state changes once each and level changes without re-mounting', () => {
    const { mount, renderer } = fakeOrb()
    const dispose = register('t:orb', { mount })
    const level = atom(0)

    try {
      const view = render(<OrbSlot fallback={fallback} levelStore={level} state="listening" />)

      expect(renderer.setState).not.toHaveBeenCalled()

      view.rerender(<OrbSlot fallback={fallback} levelStore={level} state="thinking" />)
      expect(renderer.setState).toHaveBeenCalledTimes(1)
      expect(renderer.setState).toHaveBeenCalledWith('thinking')

      act(() => level.set(0.6))
      expect(renderer.setLevel).toHaveBeenLastCalledWith(0.6)
      expect(mount).toHaveBeenCalledTimes(1)
    } finally {
      act(() => dispose())
    }
  })

  it('destroys the orb on unmount and when the plugin goes away, restoring the built-in indicator', () => {
    const { mount, renderer } = fakeOrb()
    const dispose = register('t:orb', { mount })

    const view = render(<OrbSlot fallback={fallback} state="idle" />)

    act(() => dispose())

    expect(renderer.destroy).toHaveBeenCalledTimes(1)
    expect(screen.getByTestId('builtin')).toBeTruthy()

    view.unmount()
  })

  it('falls back to the built-in indicator when the orb throws on mount', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)

    const dispose = register('t:broken', {
      mount: () => {
        throw new Error('no webgl')
      }
    })

    try {
      render(<OrbSlot fallback={fallback} state="thinking" />)

      expect(screen.getByTestId('builtin')).toBeTruthy()
      expect(warn).toHaveBeenCalled()
    } finally {
      act(() => dispose())
      warn.mockRestore()
    }
  })

  it("the 'default' choice keeps the built-in indicator even with an orb registered", () => {
    const { mount } = fakeOrb()
    const dispose = register('t:orb', { mount })

    try {
      $activeOrbId.set(DEFAULT_ORB_ID)
      render(<OrbSlot fallback={fallback} state="thinking" />)

      expect(screen.getByTestId('builtin')).toBeTruthy()
      expect(mount).not.toHaveBeenCalled()
    } finally {
      act(() => dispose())
    }
  })
})
