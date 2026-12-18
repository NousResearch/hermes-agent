import type { WebhookFiltersCopy } from './types_webhook_filters'

export const frWebhookFilters: WebhookFiltersCopy = {
  title: 'Filtres',
  hint: 'Seuls les événements qui passent tous les filtres lancent une exécution. Laissez vide pour tout accepter.',
  slackStarter: 'Messages Slack racine d’un auteur',
  add: 'Ajouter un filtre',
  remove: 'Retirer le filtre',
  field: 'Champ',
  check: 'Condition',
  value: 'Valeur',
  sample: 'Événement exemple',
  preview: 'Tester sur l’exemple',
  previewHint: 'Exécute le comparateur du gateway sur un exemple caviardé. Aucun script, agent ni outil ne s’exécute, et rien n’est enregistré.',
  previewFailed: 'Impossible de prévisualiser les filtres',
  previewTimeout: 'Ce test a pris trop de temps. Essayez une expression régulière plus simple.',
  previewBusy: 'D’autres aperçus sont en cours. Réessayez dans un instant.',
  updateRequired: 'Mettez à jour Hermes sur ce backend pour enregistrer des filtres. L’abonnement n’a pas été créé.',
  wouldRun: 'Correspond aux filtres',
  wouldIgnore: 'Ne correspond pas aux filtres',
  count: (n: number) => `${n} filtre${n === 1 ? '' : 's'}`,
  fields: {
    author: 'Auteur (ID utilisateur)',
    channel: 'Canal',
    thread: 'Fil parent',
    type: 'Type d’événement'
  },
  ops: {
    contains: 'contient',
    equals: 'est',
    exists: 'est présent',
    missing: 'est absent',
    not_equals: 'n’est pas',
    regex: 'correspond à la regex'
  },
  samples: {
    noAuthor: 'Message sans auteur',
    reply: 'Réponse dans un fil',
    root: 'Message racine'
  },
  reasons: {
    field_present: 'Pas de correspondance : l’exemple contient ce champ, qui doit être absent',
    group_failed: 'Pas de correspondance : le groupe n’est pas satisfait',
    invalid: 'Pas de correspondance : filtre incomplet',
    matched: 'Correspond',
    missing_field: 'Pas de correspondance : l’exemple n’a pas de valeur pour ce champ',
    not_previewable: 'Non prévisualisé : lit un fichier sur le gateway',
    value_mismatch: 'Pas de correspondance : la valeur diffère'
  }
}
