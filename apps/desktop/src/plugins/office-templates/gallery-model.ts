/**
 * Office template gallery model. Cards come from the read-only
 * `/api/plugins/office-templates/templates` router
 * (`plugins/office-templates/dashboard/plugin_api.py`), which lists the active
 * profile's approved `office-templates/<slug>/manifest.json` folders.
 *
 * Picking a card never runs anything: it becomes plain draft text the user
 * edits and sends (or not) themselves. Everything a card says came from disk,
 * so it is shown as data, never treated as an instruction to the app.
 */

export type OfficeFormat = 'docx' | 'pptx' | 'xlsx'

export const OFFICE_FORMATS: readonly OfficeFormat[] = ['docx', 'xlsx', 'pptx']

export type TemplateUnavailableReason = 'helper_missing' | 'template_missing'

export interface OfficeTemplateCard {
  slug: string
  title: string
  format: OfficeFormat
  /** English name of the output from the API, e.g. "Word document (.docx)"; the gallery shows
   *  its own localized name per `format` instead. */
  output: string
  /** Bare file name of the template inside its folder. */
  template: string
  /** Inputs the template needs, in manifest order. */
  fields: string[]
  instructions: string
  has_preview: boolean
  /** The office skill helper that fills this format. */
  helper: string
  available: boolean
  unavailable: TemplateUnavailableReason[]
}

export interface OfficeTemplatesResponse {
  templates: OfficeTemplateCard[]
}

/** Drop control characters a hostile manifest could smuggle into one line of the draft. */
const oneLine = (value: string): string =>
  value
    // eslint-disable-next-line no-control-regex
    .replace(/[\u0000-\u001f\u007f\u202a-\u202e\u2066-\u2069]+/g, ' ')
    .trim()

/** A card can be inserted unless its template file is gone; a missing helper is shown, not hidden. */
export const canInsertTemplate = (card: OfficeTemplateCard): boolean =>
  !card.unavailable.includes('template_missing')

export const templatesForFormat = (cards: OfficeTemplateCard[], format: OfficeFormat): OfficeTemplateCard[] =>
  cards.filter(card => card.format === format)

export interface TemplateDraftCopy {
  intro: (output: string, title: string, path: string) => string
  inputs: string
  notes: string
  /** Localized output name per format. */
  outputs: Record<OfficeFormat, string>
  helperMissing: (helper: string) => string
}

/**
 * The editable draft text for one card. Only what the card visibly shows goes in: the output type,
 * the template's profile-relative path, one blank line per required input and the template's notes,
 * quoted as data. Nothing is filled in from an earlier choice, so a switch carries nothing over.
 */
export function buildTemplateDraft(card: OfficeTemplateCard, copy: TemplateDraftCopy): string {
  const path = `office-templates/${oneLine(card.slug)}/${oneLine(card.template)}`
  const lines = [copy.intro(oneLine(copy.outputs[card.format]), oneLine(card.title), path)]

  if (card.fields.length) {
    lines.push('', copy.inputs, ...card.fields.map(field => `- ${oneLine(field)}: `))
  }

  const notes = card.instructions
    .split(/\r?\n/)
    .map(oneLine)
    .filter(Boolean)

  if (notes.length) {
    lines.push('', copy.notes, ...notes.map(line => `> ${line}`))
  }

  if (card.unavailable.includes('helper_missing')) {
    lines.push('', copy.helperMissing(oneLine(card.helper)))
  }

  return lines.join('\n')
}
