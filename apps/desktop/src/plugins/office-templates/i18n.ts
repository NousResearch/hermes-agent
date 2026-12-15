/** Plugin-scoped strings for the office template gallery (registered via ctx.i18n). */

import { type PluginLocaleBundles, usePluginI18n } from '@hermes/plugin-sdk'
import { useMemo } from 'react'

export const PLUGIN_ID = 'office-templates'

export const en = {
  menuLabel: 'Start from a template…',
  title: 'Start from a template',
  description: 'Pick a format, then an approved template. It goes into your draft to edit; nothing runs until you send.',
  format: { docx: 'Document', pptx: 'Presentation', xlsx: 'Spreadsheet' },
  loading: 'Loading templates…',
  loadFailed: 'Could not load templates.',
  empty: 'No approved templates for this format in this profile.',
  noPreview: 'No preview',
  output: 'Output',
  inputs: 'Required inputs',
  noInputs: 'None',
  templateMissing: 'Template file missing',
  helperMissing: 'Office helper not installed',
  cancel: 'Cancel',
  insert: 'Insert into draft',
  draftIntro: (output: string, title: string, path: string) =>
    `Create a ${output} from the approved template "${title}" (${path}).`,
  draftInputs: 'Inputs:',
  draftNotes: 'Template notes (from the template file):',
  draftHelperMissing: (helper: string) => `Note: the office helper ${helper} is not installed in this profile yet.`
}

export const OFFICE_TEMPLATE_LOCALES: PluginLocaleBundles = { en }

export function useGalleryCopy() {
  const t = usePluginI18n(PLUGIN_ID)

  return useMemo(
    () => ({
      menuLabel: t('menuLabel'),
      title: t('title'),
      description: t('description'),
      format: { docx: t('format.docx'), pptx: t('format.pptx'), xlsx: t('format.xlsx') },
      loading: t('loading'),
      loadFailed: t('loadFailed'),
      empty: t('empty'),
      noPreview: t('noPreview'),
      output: t('output'),
      inputs: t('inputs'),
      noInputs: t('noInputs'),
      templateMissing: t('templateMissing'),
      helperMissing: t('helperMissing'),
      cancel: t('cancel'),
      insert: t('insert'),
      draft: {
        intro: (output: string, title: string, path: string) => t('draftIntro', output, title, path),
        inputs: t('draftInputs'),
        notes: t('draftNotes'),
        helperMissing: (helper: string) => t('draftHelperMissing', helper)
      }
    }),
    [t]
  )
}
