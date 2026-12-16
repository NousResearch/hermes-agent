// Settings > Chat (and an agent's Chat page): the personality picker's "Custom…" entry and the
// dialog that creates, edits and deletes a user-defined personality; `Translations.settings.personalities`.
export interface PersonalitiesTranslations {
  /** The picker entry that opens the create dialog. */
  custom: string
  edit: string
  delete: string
  createTitle: string
  editTitle: (name: string) => string
  dialogDescription: string
  name: string
  namePlaceholder: string
  nameHint: string
  description: string
  descriptionPlaceholder: string
  optional: string
  systemPrompt: string
  systemPromptPlaceholder: string
  errors: {
    nameRequired: string
    nameInvalid: string
    nameTaken: string
    promptRequired: string
  }
  cancel: string
  create: string
  save: string
  deleteTitle: (name: string) => string
  deleteDescription: string
  /** Shown instead of a working Delete when the agent's backend cannot remove a config entry. */
  deleteUnsupported: string
  /** The Response style controls under the picker (`display.response_style.*`). */
  responseStyle: ResponseStyleTranslations
}

export interface ResponseStyleTranslations {
  title: string
  /** Names the profile the controls write to; they reach new chats only. */
  scope: (profile: string) => string
  reset: string
  /** Accessible name of the reset button (its visible text is just `reset`). */
  resetLabel: string
  /** Shown instead of the controls when the runtime does not apply response styles. */
  updateRequired: string
  levels: { less: string; default: string; more: string }
  traits: Record<'warmth' | 'enthusiasm' | 'formatting' | 'emoji', { label: string; hint: string }>
}
