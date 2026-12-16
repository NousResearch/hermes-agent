import type { SpendWindowCopy } from './types_spend_window'

export const frSpendWindow: SpendWindowCopy = {
  custom: 'Personnalisé',
  from: 'Du',
  to: 'Au',
  provider: 'Fournisseur',
  source: 'Source',
  allProviders: 'Tous les fournisseurs',
  allSources: 'Toutes les sources',
  export: 'Exporter',
  exported: 'Période d’utilisation exportée',
  loading: 'Chargement des requêtes…',
  retry: 'Réessayer',
  empty: 'Aucune requête enregistrée sur cette période.',
  invalidRange: 'Choisissez une fin après le début, au plus 366 jours plus tard.',
  unsupported:
    'Cette version d’Hermes n’enregistre pas encore les requêtes une par une. Mettez Hermes à jour pour utiliser des périodes personnalisées.',
  kind: 'Travail',
  requests: 'Requêtes',
  input: 'Entrée',
  cacheRead: 'Cache lu',
  cacheWrite: 'Cache écrit',
  output: 'Sortie',
  observed: 'Facturé',
  estimated: 'Estimé',
  kinds: { main: 'Discussions', child: 'Sous-agents', auxiliary: 'Tâches en arrière-plan', total: 'Total' },
  observedHint:
    'Facturé est ce que le fournisseur a indiqué ; Estimé utilise la grille tarifaire d’Hermes. Chaque requête compte une fois.',
  attributionOff:
    'Les résultats d’outils transportés par chaque requête ne sont pas enregistrés (désactivé par défaut ; cela resterait sur cet ordinateur). Pour les enregistrer, lancez `hermes config set privacy.local_request_attribution true` dans un terminal, puis consultez `hermes insights`.',
  unrecorded: (replies, chats) =>
    `${replies} ${replies === 1 ? 'réponse' : 'réponses'} dans ${chats} ${chats === 1 ? 'discussion' : 'discussions'} sur cette période n’ont pas de requête enregistrée (activité antérieure à l’enregistrement des requêtes) et ne sont pas comptées ci-dessus.`,
  unpriced: requests =>
    `${requests} ${requests === 1 ? 'requête n’a' : 'requêtes n’ont'} pas de prix pour leur modèle.`,
  partial: message => `Certains agents n’ont pas pu répondre : ${message}`
}
