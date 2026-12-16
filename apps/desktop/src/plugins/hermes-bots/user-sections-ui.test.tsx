/**
 * `SectionNameDialog`'s Enter-to-submit handling must go through the shared
 * IME-aware predicate (`isSubmitEnter`), not a hand-rolled `isComposing`-only
 * check — a bare check misses the legacy `keyCode === 229` commit-Enter some
 * IMEs (macOS Chinese) still fire after `compositionend`, letting a CJK user's
 * in-flight composition submit/rename with truncated text. See group-chat-parts'
 * identical guard (#93528) for the same class in a sibling hermes-bots surface.
 */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { translateBots } from './i18n-test-helper'

// Radix (Dialog) calls these on open; jsdom doesn't implement them.
beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return {
    ...sdk,
    // The plugin bundle normally lands via `ctx.i18n.register` at load, so
    // without this every localized label renders empty.
    useI18n: () => ({ t: { common: { cancel: 'Cancel', save: 'Save' } } }),
    usePluginI18n: () => translateBots
  }
})

const { SectionNameDialog } = await import('./user-sections-ui')

afterEach(() => {
  cleanup()
})

describe('SectionNameDialog Agents directory copy', () => {
  const copy = {
    title: 'Add section',
    name: 'Section name',
    create: 'Create section',
    helper: "Organize agents under a heading, like Clients. After you create it, use an agent's menu to move it here."
  }

  function mount() {
    const onOpenChange = vi.fn()
    const onSubmit = vi.fn()
    render(
      <SectionNameDialog
        copy={copy}
        initialName=""
        mode="create"
        onOpenChange={onOpenChange}
        onSubmit={onSubmit}
        open
      />
    )

    return { input: screen.getByLabelText(copy.name), onOpenChange, onSubmit }
  }

  it('shows the directory’s title, visible field label, helper text and confirm label', () => {
    const { input } = mount()
    const label = screen.getByText(copy.name, { selector: 'label' })

    expect(screen.getByRole('dialog', { name: copy.title })).toBeTruthy()
    expect(label.getAttribute('for')).toBe(input.id)
    expect(screen.getByText(copy.helper)).toBeTruthy()
    expect(screen.getByRole('button', { name: copy.create })).toBeTruthy()
  })

  it('keeps the plugin’s aria-label when no directory copy is given', () => {
    render(<SectionNameDialog initialName="" mode="create" onOpenChange={() => undefined} onSubmit={vi.fn()} open />)

    expect(screen.getByLabelText(translateBots('sections.nameLabel'))).toBeTruthy()
    expect(screen.queryByText(copy.name, { selector: 'label' })).toBeNull()
  })

  it('creates nothing when cancelled', () => {
    const { input, onOpenChange, onSubmit } = mount()

    fireEvent.change(input, { target: { value: 'Cancelled section' } })
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))

    expect(onOpenChange).toHaveBeenCalledWith(false)
    expect(onSubmit).not.toHaveBeenCalled()
  })
})

describe('SectionNameDialog Enter handling', () => {
  function mount() {
    const onSubmit = vi.fn()
    render(<SectionNameDialog initialName="" mode="create" onOpenChange={() => undefined} onSubmit={onSubmit} open />)

    return { input: screen.getByRole('textbox'), onSubmit }
  }

  it('submits on a real Enter', () => {
    const { input, onSubmit } = mount()

    fireEvent.change(input, { target: { value: 'Work' } })
    fireEvent.keyDown(input, { key: 'Enter' })

    expect(onSubmit).toHaveBeenCalledWith('Work')
  })

  it('does not submit on an in-flight IME composition Enter', () => {
    const { input, onSubmit } = mount()

    fireEvent.change(input, { target: { value: '中文' } })
    fireEvent.keyDown(input, { isComposing: true, key: 'Enter' })

    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('does not submit on the legacy IME commit Enter (keyCode 229)', () => {
    const { input, onSubmit } = mount()

    fireEvent.change(input, { target: { value: '中文' } })
    fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 })

    expect(onSubmit).not.toHaveBeenCalled()
  })
})
