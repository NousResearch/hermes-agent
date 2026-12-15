import { describe, expect, it } from 'vitest'

import { buildTemplateDraft, canInsertTemplate, type OfficeTemplateCard, templatesForFormat } from './gallery-model'
import { en } from './i18n'

const copy = {
  intro: en.draftIntro,
  inputs: en.draftInputs,
  notes: en.draftNotes,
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
