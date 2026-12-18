import type { Translations } from './types'

// Settings → Sessions → Shared links: chats published with a sharing plugin.
export const frSharedLinks: Translations['settings']['sessions']['sharedLinks'] = {
  title: 'Liens partagés',
  intro:
    'Discussions publiées par cet agent avec un plugin de partage. Révoquer supprime la copie publique ; Oublier retire seulement l’entrée de cette liste et le lien continue de fonctionner.',
  emptyTitle: 'Aucun lien partagé',
  emptyDesc: 'Les discussions partagées avec /share (plugin Session Share) apparaissent ici.',
  unsupported: 'Ce Hermes ne peut pas encore lister les liens partagés. Mettez-le à jour pour les gérer ici.',
  failedLoad: 'Impossible de charger les liens partagés',
  selectAll: 'Sélectionner tous les liens actifs',
  revoke: 'Révoquer',
  retry: 'Réessayer',
  retryFailed: 'Réessayer les échecs',
  check: 'Vérifier',
  checkFailed: 'Impossible de vérifier le lien',
  forget: 'Oublier',
  forgetTitle: 'Oublier cette entrée ?',
  forgetBody: 'Seule cette liste l’oublie. Le lien reste public pour quiconque l’a.',
  forgetFailed: 'Impossible d’oublier l’entrée',
  revokeFailed: 'Impossible de révoquer les liens',
  recipientCopies:
    'Toute personne ayant déjà ouvert un lien peut en avoir gardé une copie ; la révocation ne peut pas la supprimer.',
  statusShared: 'Partagé',
  statusRevoked: 'Révoqué',
  verifiedLive: 'Le lien s’ouvre',
  verifiedGone: 'Le lien ne s’ouvre plus',
  audienceLink: 'Toute personne ayant le lien',
  revokeConfirmTitle: n => `Révoquer ${n} lien${n === 1 ? '' : 's'} partagé${n === 1 ? '' : 's'} ?`,
  revokeSelected: n => `Révoquer ${n}`,
  revokedCount: n => `${n} lien${n === 1 ? ' révoqué' : 's révoqués'}.`,
  partialFailure: (failed, total) =>
    `${failed} sur ${total} n’ont pas pu être révoqués. Ils restent partagés ; réessayez quand le fournisseur est joignable.`,
  lastError: message => `Dernière tentative échouée : ${message}`,
  chats: n => `${n} discussion${n === 1 ? '' : 's'}`,
  select: id => `Sélectionner ${id}`
}
