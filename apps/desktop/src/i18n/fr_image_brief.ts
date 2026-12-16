import type { ImageBriefCopy } from './types_image_brief'

export const frImageBrief: ImageBriefCopy = {
  menuItem: 'Brief d’image…',
  title: 'Brief d’image',
  description:
    'Un brouillon de l’apparence de la prochaine image. Rien n’est généré ici : demandez l’image dans le chat quand vous êtes prêt.',
  shapeLabel: 'Format',
  shapeNames: { landscape: 'Paysage', square: 'Carré', portrait: 'Portrait' },
  shapeUnset: 'Non défini',
  textLabel: 'Texte à conserver tel quel',
  textPlaceholder: 'ex. SOLDES D’ÉTÉ',
  textHint: 'Conservé uniquement dans ce brouillon : mentionnez-le dans le chat si l’image en a besoin.',
  referenceLabel: 'Image de référence',
  referencePlaceholder: 'Chemin ou URL',
  optional: '(facultatif)',
  starterLabel: 'Modèle de départ',
  starterNone: 'Aucun',
  starterNames: {
    poster: 'Affiche',
    'social-post': 'Publication sociale',
    infographic: 'Infographie',
    'product-shot': 'Photo produit',
    banner: 'Bannière'
  },
  backendLabel: 'Backend d’images actif',
  backendValue: (provider, model) => (model ? `${provider} · ${model}` : provider),
  backendNone: 'Aucun backend d’images configuré',
  backendShapes: shapes => `Formats : ${shapes}`,
  providerSize: 'taille du fournisseur',
  converted: (intent, shape, size) =>
    `Ce backend ne peut pas produire le format « ${intent} » : il utilisera ${shape} (${size}).`,
  statusDraft: 'Brouillon non confirmé',
  statusConfirmed: 'Confirmé pour ce backend',
  statusNeedsReconfirm: 'Le backend a changé depuis la confirmation',
  statusEdited: 'Modifié depuis la confirmation : confirmez à nouveau avant la prochaine image',
  changedTarget: (pinned, active) =>
    `Confirmé pour ${pinned}. Le backend actif est maintenant ${active}. La génération d’images est suspendue jusqu’à ce que vous confirmiez la nouvelle cible ou effaciez le brief.`,
  unsavedHint: 'Enregistrez vos modifications avant de confirmer.',
  save: 'Enregistrer le brouillon',
  confirm: 'Confirmer la cible',
  confirmChanged: 'Confirmer la nouvelle cible',
  clear: 'Effacer le brief',
  working: 'En cours…',
  loadFailed: 'Impossible de charger le brief d’image depuis ce backend.',
  draftOnly:
    'Le texte, la référence et le modèle de départ sont de simples notes de brouillon : ils ne sont envoyés ni au modèle ni au backend d’images. La confirmation ne fixe que le backend, le format et la taille ci-dessous.',
  resolved: (shape, size) => `Rendu prévu : ${shape} (${size})`,
  resolvedUnset: (shape, size) => `Format non défini : rendu prévu en ${shape} (${size})`,
  resolvedDefault: 'Rendu au format et à la taille par défaut du backend',
  staleWarning:
    'Le brief ou le backend d’images a changé avant l’arrivée de votre confirmation. Rien n’a été confirmé : vérifiez les informations mises à jour, puis confirmez à nouveau.',
  unreadable: 'Le brief d’image enregistré est endommagé et illisible. Effacez-le pour en commencer un nouveau.',
  clearConfirm: 'Effacer le brief d’image enregistré ? Cette action est irréversible.',
  clearUnreadableConfirm:
    'Effacer le brief d’image endommagé ? Son contenu est irrécupérable et cette action est irréversible.'
}
