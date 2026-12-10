import type { PersonalitiesTranslations } from './types_personalities'

export const dePersonalities: PersonalitiesTranslations = {
  custom: 'Eigene…',
  edit: 'Bearbeiten',
  delete: 'Löschen',
  createTitle: 'Neue Persönlichkeit',
  editTitle: name => `${name} bearbeiten`,
  dialogDescription:
    'Wird beim Agenten gespeichert, für den diese Einstellungen gelten. Neue Chats nutzen sie, solange sie ausgewählt ist.',
  name: 'Name',
  namePlaceholder: 'z. B. poet',
  nameHint: 'Ein Wort: Buchstaben, Ziffern, - oder _. In jedem Chat mit /personality wählbar.',
  description: 'Beschreibung',
  descriptionPlaceholder: 'Kurzer Hinweis für Persönlichkeitslisten',
  optional: 'optional',
  systemPrompt: 'Systemprompt',
  systemPromptPlaceholder: 'Beschreibe, wie Hermes sprechen und sich verhalten soll.',
  errors: {
    nameRequired: 'Gib einen Namen ein.',
    nameInvalid: 'Verwende ein Wort: Buchstaben, Ziffern, - oder _.',
    nameTaken: 'Eine Persönlichkeit mit diesem Namen gibt es schon.',
    promptRequired: 'Gib einen Systemprompt ein.'
  },
  cancel: 'Abbrechen',
  create: 'Erstellen',
  save: 'Speichern',
  deleteTitle: name => `Persönlichkeit ${name} löschen?`,
  deleteDescription: 'Ist sie ausgewählt, starten neue Chats wieder ohne Persönlichkeit.',
  deleteUnsupported:
    'Dieser Agent kann Persönlichkeiten hier nicht löschen: Sein Hermes ist älter, oder ein Paketmanager verwaltet seine Konfiguration. Entferne den Eintrag dort, wo seine Konfiguration liegt.'
}
