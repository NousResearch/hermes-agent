// @vitest-environment jsdom
/**
 * The quote tray is the collection UI: one row per quoted fragment, each with
 * its OWN comment field and a remove button. These tests pin the two things
 * the feature promise rests on — comments stay per-quote (never shared), and
 * dropping a row drops only that quote. The tray never writes the composer
 * draft, so nothing here can disturb an unsent message.
 */
import { cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'

import { $quoteStack, addQuote, clearQuoteStack, setQuoteComment } from './quote-stack'
import { QuoteTray } from './quote-tray'

function renderTray() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <QuoteTray />
    </I18nProvider>
  )
}

function trayRows(): NodeListOf<HTMLElement> {
  return document.querySelectorAll('[data-quote-entry]')
}

afterEach(() => {
  cleanup()
  clearQuoteStack()
})

describe('QuoteTray', () => {
  it('renders nothing while the stack is empty', () => {
    const { container } = renderTray()

    expect(container.querySelector('[data-slot="quote-tray"]')).toBeNull()
  })

  it('renders one row per quote, each showing the fragment and its comment field', () => {
    const first = addQuote('m1', 'first fragment')
    addQuote('m2', 'second fragment')
    setQuoteComment(first.id, 'comment about first')

    renderTray()

    expect(trayRows()).toHaveLength(2)
    expect(document.querySelector('[data-slot="quote-tray"]')?.textContent).toContain('first fragment')

    // The comment lives in its own row's input, pre-filled from the stack.
    const inputs = trayRows()[0]!.querySelectorAll('input')
    expect((inputs[0] as HTMLInputElement).value).toBe('comment about first')
  })

  it('typing a comment updates the stack for that quote only', () => {
    addQuote('m1', 'first fragment')
    addQuote('m2', 'second fragment')

    renderTray()

    const secondInput = trayRows()[1]!.querySelector('input') as HTMLInputElement
    fireEvent.change(secondInput, { target: { value: 'note on second' } })

    expect($quoteStack.get()[0]?.comment).toBe('')
    expect($quoteStack.get()[1]?.comment).toBe('note on second')
  })

  it('removing a row drops only that quote', () => {
    addQuote('m1', 'first fragment')
    addQuote('m2', 'second fragment')

    renderTray()

    const removeButtons = document.querySelectorAll('button[aria-label="Remove quote"]')
    expect(removeButtons).toHaveLength(2)
    fireEvent.click(removeButtons[1]!)

    expect($quoteStack.get().map(quote => quote.text)).toEqual(['first fragment'])
    expect(trayRows()).toHaveLength(1)
  })
})