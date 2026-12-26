import type { PersonalitiesTranslations } from './types_personalities'

export const enPersonalities: PersonalitiesTranslations = {
  custom: 'Custom…',
  edit: 'Edit',
  delete: 'Delete',
  createTitle: 'New personality',
  editTitle: name => `Edit ${name}`,
  dialogDescription: 'Saved to the agent these settings apply to. New chats use it while it is selected.',
  name: 'Name',
  namePlaceholder: 'e.g. poet',
  nameHint: 'One word: letters, numbers, - or _. Switch to it in any chat with /personality.',
  description: 'Description',
  descriptionPlaceholder: 'A short note shown in personality lists',
  optional: 'optional',
  systemPrompt: 'System prompt',
  systemPromptPlaceholder: 'Describe how Hermes should talk and behave.',
  errors: {
    nameRequired: 'Enter a name.',
    nameInvalid: 'Use one word: letters, numbers, - or _.',
    nameTaken: 'A personality with this name already exists.',
    promptRequired: 'Enter a system prompt.'
  },
  cancel: 'Cancel',
  create: 'Create',
  save: 'Save',
  deleteTitle: name => `Delete the ${name} personality?`,
  deleteDescription: 'If it is selected, new chats go back to no personality.',
  deleteUnsupported:
    'This agent can’t delete personalities from here: its Hermes is older, or a package manager manages its config. Remove the entry where its config is kept.',
  responseStyle: {
    title: 'Response style',
    scope: p => `Applies to ${p} · new chats only`,
    reset: 'Reset',
    resetLabel: 'Reset response style to default',
    updateRequired: 'Update Hermes to use response styles. This version saves them but does not apply them to chats.',
    levels: { less: 'Less', default: 'Default', more: 'More' },
    traits: {
      warmth: { label: 'Warmth', hint: 'How friendly and personal replies sound' },
      enthusiasm: { label: 'Enthusiasm', hint: 'How much energy and excitement replies show' },
      formatting: { label: 'Formatting', hint: 'How much replies use headings and lists' },
      emoji: { label: 'Emoji', hint: 'How often replies use emoji' }
    }
  }
}
