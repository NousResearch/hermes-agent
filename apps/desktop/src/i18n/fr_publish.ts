import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The rendered HTML preview's Publish dialog (`preview.publish`).
export const frPublish: TranslationOverride<Translations['preview']['publish']> = {
  button: 'Publier',
  tip: 'Publier cette app pour un public choisi',
  title: 'Publier cette app',
  description:
    "Choisissez qui peut l'ouvrir. Seuls les publics qu'un hébergeur installé fait respecter sont proposés ; sinon elle reste un aperçu privé sur cet ordinateur.",
  loading: 'Vérification des hébergeurs de publication installés…',
  loadFailed: r => `Impossible de vérifier la publication : ${r}`,
  noHost:
    "Aucun hébergeur de publication n'est installé : rien ne quitte cet ordinateur. Elle reste un aperçu privé ici.",
  audienceLegend: "Qui peut l'ouvrir",
  audiences: {
    only_me: 'Moi seulement',
    named_people: 'Personnes nommées',
    organization: 'Mon organisation',
    public: 'Toute personne ayant le lien'
  },
  enforcedBy: h => `Appliqué par ${h}`,
  notEnforced: "Aucun hébergeur installé n'applique ce public",
  hostLegend: 'Hébergeur',
  viewersLabel: 'Personnes autorisées',
  viewersPlaceholder: 'nom@example.com, autre@example.com',
  disclosure: (f, s, d, h) => `Envoie ${f} fichier(s), ${s}, depuis ${d} vers ${h}.`,
  publish: 'Publier',
  releaseUpdate: 'Publier la mise à jour sur le même lien',
  working: 'En cours…',
  checkStatus: "Vérifier l'état",
  withdraw: 'Retirer',
  liveBadge: 'En ligne',
  draftBadge: 'Modifications en brouillon',
  withdrawnBadge: 'Retirée',
  recordLine: (h, r, a) => `${h} · révision ${r} · ${a}`,
  viewersLine: v => `Partagée avec ${v}`,
  draftNote: r => `Modifiée depuis la publication : le lien sert encore la révision ${r}.`,
  withdrawnNote: "L'hébergeur a confirmé qu'elle n'est plus servie. Vos fichiers sont inchangés.",
  lastError: m => `La dernière tentative a échoué : ${m}`
}
