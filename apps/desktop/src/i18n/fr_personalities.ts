import type { PersonalitiesTranslations } from './types_personalities'

export const frPersonalities: PersonalitiesTranslations = {
  custom: 'Personnalisée…',
  edit: 'Modifier',
  delete: 'Supprimer',
  createTitle: 'Nouvelle personnalité',
  editTitle: name => `Modifier ${name}`,
  dialogDescription:
    'Enregistrée pour l’agent auquel s’appliquent ces réglages. Les nouvelles discussions l’utilisent tant qu’elle est sélectionnée.',
  name: 'Nom',
  namePlaceholder: 'ex. poet',
  nameHint: 'Un seul mot : lettres, chiffres, - ou _. Activez-la dans n’importe quelle discussion avec /personality.',
  description: 'Description',
  descriptionPlaceholder: 'Une courte note affichée dans les listes de personnalités',
  optional: 'facultatif',
  systemPrompt: 'Prompt système',
  systemPromptPlaceholder: 'Décrivez comment Hermes doit parler et se comporter.',
  errors: {
    nameRequired: 'Saisissez un nom.',
    nameInvalid: 'Utilisez un seul mot : lettres, chiffres, - ou _.',
    nameTaken: 'Une personnalité porte déjà ce nom.',
    promptRequired: 'Saisissez un prompt système.'
  },
  cancel: 'Annuler',
  create: 'Créer',
  save: 'Enregistrer',
  deleteTitle: name => `Supprimer la personnalité ${name} ?`,
  deleteDescription: 'Si elle est sélectionnée, les nouvelles discussions repartent sans personnalité.',
  deleteUnsupported:
    'Cet agent ne peut pas supprimer de personnalités ici : son Hermes est plus ancien, ou un gestionnaire de paquets gère sa configuration. Retirez l’entrée là où sa configuration est conservée.',
  responseStyle: {
    title: 'Style de réponse',
    scope: p => `S’applique à ${p} · nouvelles discussions uniquement`,
    reset: 'Réinitialiser',
    resetLabel: 'Rétablir le style de réponse par défaut',
    updateRequired: 'Mettez à jour Hermes pour utiliser les styles de réponse. Cette version les enregistre sans les appliquer aux discussions.',
    levels: { less: 'Moins', default: 'Par défaut', more: 'Plus' },
    traits: {
      warmth: { label: 'Chaleur', hint: 'Le ton amical et personnel des réponses' },
      enthusiasm: { label: 'Enthousiasme', hint: 'L’énergie et l’enthousiasme des réponses' },
      formatting: { label: 'Mise en forme', hint: 'L’usage des titres et des listes dans les réponses' },
      emoji: { label: 'Emoji', hint: 'La fréquence des emoji dans les réponses' }
    }
  }
}
