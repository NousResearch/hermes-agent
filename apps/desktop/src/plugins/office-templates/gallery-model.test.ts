import { describe, expect, it } from 'vitest'

import { BUNDLED_LOCALES } from '@/i18n/catalog'

import { buildTemplateDraft, canInsertTemplate, type OfficeTemplateCard, templatesForFormat } from './gallery-model'
import { en, OFFICE_TEMPLATE_MESSAGES } from './i18n'

const copy = {
  intro: en.draftIntro,
  inputs: en.draftInputs,
  notes: en.draftNotes,
  outputs: en.outputName,
  helperMissing: en.draftHelperMissing
}

const card = (over: Partial<OfficeTemplateCard>): OfficeTemplateCard => ({
  slug: 'weekly-report',
  title: 'Weekly report',
  format: 'docx',
  output: 'Word document (.docx)',
  template: 'weekly.docx',
  fields: ['Week', 'Owner'],
  instructions: 'One page.\nNo jargon.',
  has_preview: true,
  helper: 'docx_template.py',
  available: true,
  unavailable: [],
  ...over
})

describe('office template draft', () => {
  it('turns a card into visible, editable text with one blank per required input', () => {
    expect(buildTemplateDraft(card({}), copy)).toBe(
      [
        'Create a Word document (.docx) from the approved template "Weekly report" (office-templates/weekly-report/weekly.docx).',
        '',
        'Inputs:',
        '- Week: ',
        '- Owner: ',
        '',
        'Template notes (from the template file):',
        '> One page.',
        '> No jargon.'
      ].join('\n')
    )
  })

  it('switching cards carries nothing over and flags a missing helper instead of hiding it', () => {
    const deck = card({
      slug: 'board-deck',
      title: 'Board deck',
      format: 'pptx',
      output: 'PowerPoint deck (.pptx)',
      template: 'deck.pptx',
      fields: ['Quarter'],
      instructions: '',
      helper: 'pptx_from_template.py',
      unavailable: ['helper_missing']
    })

    const draft = buildTemplateDraft(deck, copy)

    expect(draft).not.toMatch(/Week|Owner|weekly|One page/)
    expect(draft).toContain('- Quarter: ')
    expect(draft).toContain('pptx_from_template.py is not installed')
    expect(canInsertTemplate(deck)).toBe(true)
    expect(canInsertTemplate(card({ unavailable: ['template_missing'] }))).toBe(false)
    expect(templatesForFormat([card({}), deck], 'pptx')).toEqual([deck])
  })
})

describe('office template locales', () => {
  const shape = (messages: object): string[] =>
    Object.entries(messages).flatMap(([key, value]) =>
      value && typeof value === 'object' ? shape(value).map(sub => `${key}.${sub}`) : [`${key}:${typeof value}`]
    )

  it('cover every bundled Desktop locale with the full English key set and keep the draft data verbatim', () => {
    expect(Object.keys(OFFICE_TEMPLATE_MESSAGES).sort()).toEqual([...BUNDLED_LOCALES].sort())

    for (const [locale, messages] of Object.entries(OFFICE_TEMPLATE_MESSAGES)) {
      expect(shape(messages), locale).toEqual(shape(en))

      const draft = buildTemplateDraft(card({ unavailable: ['helper_missing'] }), {
        intro: messages.draftIntro,
        inputs: messages.draftInputs,
        notes: messages.draftNotes,
        outputs: messages.outputName,
        helperMissing: messages.draftHelperMissing
      })

      for (const literal of [
        'Weekly report',
        'office-templates/weekly-report/weekly.docx',
        messages.outputName.docx,
        '- Week: ',
        'docx_template.py'
      ]) {
        expect(draft, locale).toContain(literal)
      }
    }
  })
})
