import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { BenchmarkHelpPopover } from '../benchmark-help-popover'
import { modelPickerCopy } from '../copy'
import {
  resetWebTelemetry,
  setWebTelemetryConsent,
  setWebTelemetrySink,
  type WebTelemetryEvent
} from '../telemetry'

vi.mock('@/lib/platform', () => ({ isBrowserHostedDesktop: () => true }))

const copy = modelPickerCopy('en')
let events: WebTelemetryEvent[]

function renderHelp() {
  const onOuterKeyDown = vi.fn()

  render(
    <div onKeyDown={onOuterKeyDown}>
      <BenchmarkHelpPopover copy={copy} pickerOpenId="picker-1" />
    </div>
  )

  return { onOuterKeyDown, trigger: screen.getByRole('button', { name: 'About task rankings' }) }
}

function rect(width: number, height: number, right: number, bottom: number) {
  return {
    bottom,
    height,
    left: right - width,
    right,
    top: bottom - height,
    width,
    x: right - width,
    y: bottom - height
  } as DOMRect
}

beforeEach(() => {
  resetWebTelemetry()
  events = []
  setWebTelemetrySink(event => events.push(event))
  setWebTelemetryConsent(true)
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  Object.defineProperty(window, 'innerWidth', { configurable: true, value: 1024 })
  Object.defineProperty(window, 'innerHeight', { configurable: true, value: 768 })
})

describe('the About task rankings help popover', () => {
  it('reveals the full copy on hover without stealing focus, and never opens the Filter menu', () => {
    const { trigger } = renderHelp()

    fireEvent.pointerEnter(trigger)

    const panel = screen.getByRole('dialog', { name: 'About task rankings' })

    expect(screen.getByText('Sorted by benchmark scores. Results may vary by task.')).toBeTruthy()
    expect(trigger.ownerDocument.activeElement).not.toBe(trigger)
    expect(panel.closest('[data-model-picker-portal="true"]')).toBeTruthy()
    expect(panel.getAttribute('aria-modal')).toBe('false')
    expect(trigger.getAttribute('aria-expanded')).toBe('true')
    expect(trigger.getAttribute('aria-controls')).toBe(panel.id)
  })

  it('stays open across the 8px hover bridge and closes only when pointer and focus leave together', () => {
    const { trigger } = renderHelp()
    const wrapper = trigger.parentElement!

    fireEvent.pointerEnter(trigger)
    const panel = screen.getByRole('dialog', { name: 'About task rankings' })

    expect(panel.querySelector('.mp-help-bridge')).toBeTruthy()

    // Crossing from the trigger into the panel (or its invisible bridge) is
    // still the same help region.
    fireEvent.pointerEnter(panel)
    expect(screen.getByRole('dialog', { name: 'About task rankings' })).toBeTruthy()

    fireEvent.pointerLeave(wrapper)
    expect(screen.queryByRole('dialog', { name: 'About task rankings' })).toBeNull()
  })

  it('pins open on click, Enter, and Space until dismissed', () => {
    const { trigger } = renderHelp()
    const wrapper = trigger.parentElement!

    fireEvent.click(trigger)
    fireEvent.pointerLeave(wrapper)
    expect(screen.getByRole('dialog', { name: 'About task rankings' })).toBeTruthy()

    fireEvent.keyDown(trigger, { key: 'Escape' })
    expect(screen.queryByRole('dialog', { name: 'About task rankings' })).toBeNull()

    fireEvent.keyDown(trigger, { key: 'Enter' })
    expect(screen.getByRole('dialog', { name: 'About task rankings' })).toBeTruthy()

    fireEvent.keyDown(trigger, { key: 'Escape' })
    fireEvent.keyDown(trigger, { key: ' ' })
    expect(screen.getByRole('dialog', { name: 'About task rankings' })).toBeTruthy()
  })

  it('pins open on a touch activation until dismissed', () => {
    const { trigger } = renderHelp()
    const wrapper = trigger.parentElement!

    fireEvent.pointerDown(trigger, { pointerType: 'touch' })
    fireEvent.click(trigger)
    fireEvent.pointerLeave(wrapper)

    expect(screen.getByRole('dialog', { name: 'About task rankings' })).toBeTruthy()

    fireEvent.pointerDown(trigger.ownerDocument.body)
    expect(screen.queryByRole('dialog', { name: 'About task rankings' })).toBeNull()
  })

  it('opens on keyboard focus and lets Tab move from ⓘ into View Hermes Bench', () => {
    const { trigger } = renderHelp()

    fireEvent.focus(trigger)
    const link = screen.getByRole('link', { name: 'View Hermes Bench (opens in a new tab)' })

    expect(link.getAttribute('href')).toBe('https://portal.nousresearch.com/bench')
    expect(link.getAttribute('target')).toBe('_blank')
    expect(link.getAttribute('rel')).toBe('noopener noreferrer')
    expect(link.querySelector('svg')).toBeTruthy()

    link.focus()

    expect(trigger.ownerDocument.activeElement).toBe(link)
    expect(screen.getByRole('dialog', { name: 'About task rankings' })).toBeTruthy()
  })

  it('Escape closes ONLY help, restores focus to ⓘ, and suppresses an immediate reopen', () => {
    const { onOuterKeyDown, trigger } = renderHelp()

    fireEvent.focus(trigger)
    expect(screen.getByRole('dialog', { name: 'About task rankings' })).toBeTruthy()

    fireEvent.keyDown(screen.getByRole('link', { name: 'View Hermes Bench (opens in a new tab)' }), { key: 'Escape' })

    expect(screen.queryByRole('dialog', { name: 'About task rankings' })).toBeNull()
    expect(trigger.ownerDocument.activeElement).toBe(trigger)
    expect(onOuterKeyDown).not.toHaveBeenCalled()

    // Focus returning to ⓘ (the restore itself) must not reopen help.
    fireEvent.focus(trigger)
    expect(screen.queryByRole('dialog', { name: 'About task rankings' })).toBeNull()

    // Re-entering with the pointer is a fresh, explicit reveal.
    fireEvent.pointerEnter(trigger)
    expect(screen.getByRole('dialog', { name: 'About task rankings' })).toBeTruthy()
  })

  it('dismisses on an outside click without mutating anything or trapping focus', () => {
    const { trigger } = renderHelp()

    fireEvent.click(trigger)
    expect(screen.getByRole('dialog', { name: 'About task rankings' })).toBeTruthy()

    fireEvent.pointerDown(trigger.ownerDocument.body)

    expect(screen.queryByRole('dialog', { name: 'About task rankings' })).toBeNull()
    expect(trigger.ownerDocument.activeElement).not.toBe(trigger)
  })

  it('emits a fresh help_open_id on each reopen but dedupes hover -> focus -> click', () => {
    const { trigger } = renderHelp()

    fireEvent.focus(trigger)
    fireEvent.pointerEnter(trigger)
    fireEvent.click(trigger)

    const promotions = events.filter(event => event.name === 'model_picker_help_shown')

    expect(promotions).toHaveLength(1)

    const firstId = promotions[0].name === 'model_picker_help_shown' ? promotions[0].help_open_id : ''

    fireEvent.keyDown(screen.getByRole('dialog', { name: 'About task rankings' }), { key: 'Escape' })
    fireEvent.pointerEnter(trigger)

    const reopened = events.filter(event => event.name === 'model_picker_help_shown')

    expect(reopened).toHaveLength(2)
    expect(reopened[0].name === 'model_picker_help_shown' ? reopened[0].help_open_id : '').toBe(firstId)
    expect(reopened[1].name === 'model_picker_help_shown' ? reopened[1].help_open_id : '').not.toBe(firstId)
  })

  it('ignores touch pointer enter and reports a touch activation as touch', () => {
    const { trigger } = renderHelp()

    fireEvent.pointerEnter(trigger, { pointerType: 'touch' })

    expect(screen.queryByRole('dialog', { name: 'About task rankings' })).toBeNull()

    fireEvent.pointerDown(trigger, { pointerType: 'touch' })
    fireEvent.click(trigger)

    const helped = events.find(event => event.name === 'model_picker_help_shown')

    expect(helped?.name).toBe('model_picker_help_shown')
    expect(helped?.name === 'model_picker_help_shown' ? helped.trigger : null).toBe('touch')
    expect(helped?.name === 'model_picker_help_shown' ? helped.input_method : null).toBe('touch')
  })

  it('derives the bench link input method from its own activation, not the trigger', () => {
    const { trigger } = renderHelp()

    fireEvent.pointerDown(trigger, { pointerType: 'touch' })
    fireEvent.click(trigger)

    const link = screen.getByRole('link', { name: 'View Hermes Bench (opens in a new tab)' })

    fireEvent.click(link, { detail: 0 })

    const keyboard = events.find(event => event.name === 'model_picker_control_activated')

    expect(keyboard?.name).toBe('model_picker_control_activated')
    expect(keyboard?.name === 'model_picker_control_activated' ? keyboard.input_method : null).toBe('keyboard')

    fireEvent.pointerDown(link, { pointerType: 'pointer' })
    fireEvent.click(link, { detail: 1 })

    const pointer = events.filter(event => event.name === 'model_picker_control_activated').at(-1)

    expect(pointer?.name).toBe('model_picker_control_activated')
    expect(pointer?.name === 'model_picker_control_activated' ? pointer.input_method : null).toBe('pointer')
  })

  it('preserves help_open_id while crossing the hover bridge into the panel', () => {
    const { trigger } = renderHelp()

    fireEvent.pointerEnter(trigger)
    const panel = screen.getByRole('dialog', { name: 'About task rankings' })
    const shown = events.find(event => event.name === 'model_picker_help_shown')

    expect(shown?.name).toBe('model_picker_help_shown')
    const helpId = shown?.name === 'model_picker_help_shown' ? shown.help_open_id : ''

    fireEvent.pointerLeave(trigger, { relatedTarget: panel })
    fireEvent.pointerEnter(panel)

    expect(screen.getByRole('dialog', { name: 'About task rankings' })).toBeTruthy()

    const link = screen.getByRole('link', { name: 'View Hermes Bench (opens in a new tab)' })

    fireEvent.pointerDown(link)
    fireEvent.click(link)

    const control = events.find(event => event.name === 'model_picker_control_activated')

    expect(control?.name).toBe('model_picker_control_activated')
    expect(control?.name === 'model_picker_control_activated' ? control.help_open_id : null).toBe(helpId)
    expect(events.filter(event => event.name === 'model_picker_help_shown')).toHaveLength(1)
  })

  it('flips left and above when the viewport would clip it', async () => {
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 400 })
    Object.defineProperty(window, 'innerHeight', { configurable: true, value: 300 })
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      return this.classList.contains('mp-help-panel')
        ? rect(300, 120, 350, 250)
        : rect(16, 16, 394, 294)
    })

    const { trigger } = renderHelp()

    fireEvent.click(trigger)

    const panel = screen.getByRole('dialog', { name: 'About task rankings' })

    await waitFor(() => expect(panel.getAttribute('data-placement')).toBe('left-above'))
  })
})
