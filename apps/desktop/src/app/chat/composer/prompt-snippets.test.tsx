// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { BUNDLED_LOCALES, TRANSLATIONS } from '@/i18n/catalog'

import { PromptSnippetsDialog } from './context-menu'

afterEach(cleanup)

function renderDialog(onInsertText = vi.fn(), onOpenChange = vi.fn()) {
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <PromptSnippetsDialog onInsertText={onInsertText} onOpenChange={onOpenChange} open />
    </I18nProvider>
  )

  return { onInsertText, onOpenChange }
}

it('offers a draft-first example that names a source, previews, and stops before any change', () => {
  const { onInsertText, onOpenChange } = renderDialog()
  const row = screen.getByRole('button', { name: /Draft first, then ask/ })

  // The row says the wording guides the agent and leaves permission settings alone.
  expect(row.textContent).toMatch(/permission settings/)

  // Closing the picker inserts nothing, so a draft already in the composer is untouched.
  fireEvent.keyDown(row, { key: 'Escape' })
  expect(onOpenChange).toHaveBeenCalledWith(false)
  expect(onInsertText).not.toHaveBeenCalled()

  fireEvent.click(row)
  const text: string = onInsertText.mock.calls[0][0]

  // A concrete, editable example rather than blanks: a named source and the preview to expect.
  expect(text).not.toMatch(/\[[^\]]+\]/)
  expect(text).toMatch(/meeting-notes\.md/)
  expect(text).toMatch(/three-bullet summary .* as a preview only/i)
  expect(text).toMatch(/ask me before/i)
  expect(text).not.toMatch(/full access|all (my )?files|everything on/i)
})

it.each(BUNDLED_LOCALES.filter(locale => locale !== 'en'))('%s translates the draft-first example', locale => {
  const english = TRANSLATIONS.en.composer.snippets.draftFirst
  const snippet = TRANSLATIONS[locale].composer.snippets.draftFirst

  for (const field of ['label', 'description', 'text'] as const) {
    expect(snippet[field].trim()).not.toBe('')
    expect(snippet[field]).not.toBe(english[field])
  }

  // The same named source in every language, and no fill-in-the-blank brackets.
  expect(snippet.text).toContain('meeting-notes.md')
  expect(snippet.text).not.toMatch(/\[[^\]]+\]/)
})
