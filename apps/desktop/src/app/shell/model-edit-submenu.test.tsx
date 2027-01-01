import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuSub,
  DropdownMenuSubTrigger
} from '@/components/ui/dropdown-menu'

import { type DaybreakControl, type FastControl, ModelEditSubmenu } from './model-edit-submenu'

// Radix calls these on open; jsdom doesn't implement them.
beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

// Render the submenu inside an open menu/sub so its content (switches) mounts.
function renderSubmenu(opts: {
  daybreak?: DaybreakControl
  defaultEffort?: string
  effort?: string
  effortLevels?: readonly string[]
  effortWire?: string
  fastControl: FastControl
  isActive?: boolean
  onSelectModel?: (model: string) => Promise<boolean> | void
  onSetOptions: (patch: { effort?: string; fast?: boolean }) => void
  persistentSupported?: boolean
  profileEffort?: string
  reasoning: boolean
  serviceTier?: string
  ultrafastSupported?: boolean
}) {
  return render(
    <DropdownMenu open>
      <DropdownMenuContent>
        <DropdownMenuSub open>
          <DropdownMenuSubTrigger>edit</DropdownMenuSubTrigger>
          <ModelEditSubmenu
            daybreak={opts.daybreak}
            defaultEffort={opts.defaultEffort ?? 'medium'}
            effort={opts.effort ?? 'medium'}
            effortLevels={opts.effortLevels}
            effortWire={opts.effortWire}
            fastControl={opts.fastControl}
            isActive={opts.isActive ?? true}
            model="m1"
            onSelectModel={opts.onSelectModel ?? vi.fn()}
            onSetOptions={opts.onSetOptions}
            persistentSupported={opts.persistentSupported}
            profileEffort={opts.profileEffort ?? 'medium'}
            provider="p1"
            reasoning={opts.reasoning}
            serviceTier={opts.serviceTier}
            ultrafastSupported={opts.ultrafastSupported}
          />
        </DropdownMenuSub>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

// The submenu is PURE: it reports edits and never writes to a session, a
// preset store, or the gateway. That's the invariant that lets the same
// component drive a live chat session AND a detached per-task override — if it
// ever writes directly again, picking an effort for a kanban card would reach
// over and change the user's live chat.
describe('ModelEditSubmenu reports edits without performing them', () => {
  it('param fast: reports the toggle', () => {
    const onSetOptions = vi.fn()
    renderSubmenu({ fastControl: { kind: 'param', on: true }, onSetOptions, reasoning: false })

    fireEvent.click(screen.getByRole('switch'))

    expect(onSetOptions).toHaveBeenCalledWith({ fast: false })
  })

  it('thinking: toggling off reports the none level', () => {
    const onSetOptions = vi.fn()
    renderSubmenu({ fastControl: { kind: 'none' }, onSetOptions, reasoning: true })

    // Thinking starts on (medium); toggling it off reports 'none'.
    fireEvent.click(screen.getByRole('switch'))

    expect(onSetOptions).toHaveBeenCalledWith({ effort: 'none' })
  })

  it('thinking: toggling back on restores the row level, not the hardcoded default', () => {
    const onSetOptions = vi.fn()
    renderSubmenu({
      defaultEffort: 'high',
      effort: 'none',
      fastControl: { kind: 'none' },
      onSetOptions,
      reasoning: true
    })

    fireEvent.click(screen.getByRole('switch'))

    expect(onSetOptions).toHaveBeenCalledWith({ effort: 'high' })
  })

  // The model's `agent.reasoning_overrides` entry is Off, or the profile default is: Off is no level to turn on to.
  it.each([
    { effort: '', expected: 'high', profileEffort: 'high' },
    { effort: 'none', expected: 'high', profileEffort: 'high' },
    { effort: '', expected: 'medium', profileEffort: 'none' }
  ])(
    'thinking: turns on although the row defaults to Off ($effort, $profileEffort)',
    ({ effort, expected, profileEffort }) => {
      const onSetOptions = vi.fn()
      renderSubmenu({
        defaultEffort: 'none',
        effort,
        fastControl: { kind: 'none' },
        onSetOptions,
        profileEffort,
        reasoning: true
      })

      fireEvent.click(screen.getByRole('switch'))

      expect(onSetOptions).toHaveBeenCalledWith({ effort: expected })
    }
  )

  it('variant fast: swaps the model only when the row is active', () => {
    const onSelectModel = vi.fn()
    const onSetOptions = vi.fn()

    renderSubmenu({
      fastControl: { baseId: 'm1', fastId: 'm1-fast', kind: 'variant', on: false },
      isActive: false,
      onSelectModel,
      onSetOptions,
      reasoning: false
    })

    fireEvent.click(screen.getByRole('switch'))

    // Inactive rows stay preference-only — no model switch.
    expect(onSetOptions).toHaveBeenCalledWith({ fast: true }, true)
    expect(onSelectModel).not.toHaveBeenCalled()
  })

  it('variant fast: active row swaps to the -fast sibling', () => {
    const onSelectModel = vi.fn()
    const onSetOptions = vi.fn()

    renderSubmenu({
      fastControl: { baseId: 'm1', fastId: 'm1-fast', kind: 'variant', on: false },
      onSelectModel,
      onSetOptions,
      reasoning: false
    })

    fireEvent.click(screen.getByRole('switch'))

    expect(onSelectModel).toHaveBeenCalledWith('m1-fast', true)
  })

  // #173934: these routes refuse a speed setting, so the chat only ever gets the other model id.
  it.each([
    { applied: true, on: false, remembered: [[{ fast: true }, true]] },
    { applied: true, on: true, remembered: [[{ fast: false }, true]] },
    { applied: false, on: false, remembered: [] }
  ])('variant fast: remembers only a swap that happened (on: $on, applied: $applied)', async row => {
    const onSelectModel = vi.fn(async () => row.applied)
    const onSetOptions = vi.fn()

    renderSubmenu({
      fastControl: { baseId: 'm1', fastId: 'm1-fast', kind: 'variant', on: row.on },
      onSelectModel,
      onSetOptions,
      reasoning: false
    })

    await act(async () => fireEvent.click(screen.getByRole('switch')))

    expect(onSelectModel).toHaveBeenCalledWith(row.on ? 'm1' : 'm1-fast', true)
    expect(onSetOptions.mock.calls).toEqual(row.remembered)
  })
})

describe('the Daybreak switch', () => {
  it('appears only when the row is offered it, and reports the flip to its owner', () => {
    const set = vi.fn()
    renderSubmenu({
      daybreak: { on: true, set },
      fastControl: { kind: 'none' },
      onSetOptions: vi.fn(),
      reasoning: false
    })

    fireEvent.click(screen.getByRole('switch', { name: 'Daybreak' }))

    expect(set).toHaveBeenCalledWith(false)
  })

  it('is absent without an offer', () => {
    renderSubmenu({ fastControl: { kind: 'param', on: false }, onSetOptions: vi.fn(), reasoning: false })

    expect(screen.queryByRole('switch', { name: 'Daybreak' })).toBeNull()
  })
})

describe('inherited ultrafast tier on models without ultrafast support', () => {
  it('keeps the Fast switch checked on an active -fast variant model', () => {
    renderSubmenu({
      fastControl: { baseId: 'm1', fastId: 'm1-fast', kind: 'variant', on: true },
      onSetOptions: vi.fn(),
      reasoning: false,
      serviceTier: 'ultrafast',
      ultrafastSupported: false
    })

    expect(screen.getByRole('switch', { name: 'Fast' }).getAttribute('aria-checked')).toBe('true')
    expect(screen.queryByRole('switch', { name: 'Ultrafast' })).toBeNull()
  })

  it('keeps the Fast switch off on a param fast-only model when serviceTier is ultrafast', () => {
    renderSubmenu({
      fastControl: { kind: 'param', on: true },
      onSetOptions: vi.fn(),
      reasoning: false,
      serviceTier: 'ultrafast',
      ultrafastSupported: false
    })

    expect(screen.getByRole('switch', { name: 'Fast' }).getAttribute('aria-checked')).toBe('false')
    expect(screen.queryByRole('switch', { name: 'Ultrafast' })).toBeNull()
  })
})

// #164122: a model whose chat template accepts only some levels declares them
// (`capabilities.reasoning_efforts`); the effort radio offers exactly those, and
// an undeclared model keeps the whole ladder.
describe('the effort radio', () => {
  const offered = () => screen.getAllByRole('menuitemradio').map(row => row.textContent)

  it("offers only the model's declared levels, and every level when none are declared", () => {
    renderSubmenu({
      effortLevels: ['none', 'low', 'high', 'xhigh'],
      fastControl: { kind: 'none' },
      onSetOptions: vi.fn(),
      reasoning: true
    })
    expect(offered()).toEqual(['Low', 'High', 'Extra High'])
    cleanup()

    renderSubmenu({ fastControl: { kind: 'none' }, onSetOptions: vi.fn(), reasoning: true })
    expect(offered()).toHaveLength(7)
    expect(offered()).not.toContain('Persistent')
    cleanup()

    const onSetOptions = vi.fn()
    renderSubmenu({ fastControl: { kind: 'none' }, onSetOptions, persistentSupported: true, reasoning: true })
    expect(offered()).toHaveLength(8)
    expect(offered()).toContain('Persistent')
    fireEvent.click(screen.getByRole('menuitemradio', { name: 'Persistent' }))
    expect(onSetOptions).toHaveBeenCalledWith({ effort: 'persistent' })
  })

  it('marks the level the route sends when the effort is one the model does not offer', () => {
    renderSubmenu({
      effort: '',
      effortLevels: ['none', 'low', 'high'],
      effortWire: 'low',
      fastControl: { kind: 'none' },
      onSetOptions: vi.fn(),
      reasoning: true
    })
    const checked = screen.getAllByRole('menuitemradio').filter(row => row.getAttribute('aria-checked') === 'true')
    expect(checked.map(row => row.textContent)).toEqual(['Low'])
  })
})
