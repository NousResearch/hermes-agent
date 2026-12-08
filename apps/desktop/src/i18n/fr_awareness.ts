import type { AwarenessCopy } from './types_awareness'

export const frAwareness: AwarenessCopy = {
  watch: {
    title: 'Laisser Hermes surveiller ceci',
    body: 'Hermes lit ici les nouveaux e-mails, événements et messages pour vous dire ce qui demande votre attention. Il n’envoie jamais rien.',
    learnMore: 'Fonctionnement de la surveillance',
    switchLabel: (name: string) => `Laisser Hermes surveiller ${name}`,
    failed: 'Impossible de modifier la surveillance',
    statusOff: 'Désactivé',
    statusWatching: (detail: string) => `Surveillé · ${detail}`,
    lastChecked: (when: string) => `vérifié ${when}`,
    couldntCheck: (when: string) => `vérification impossible ${when}`,
    lastWorked: (when: string) => `dernier succès ${when}`,
    notCheckedYet: 'pas encore vérifié',
    paused: 'en pause',
    broken: (name: string) => `Hermes n’a pas pu vérifier ${name}. Il réessaiera ; si cela se répète, reconnectez-le.`,
    details: 'Détails',
    inUseForWatching: 'Utilisé pour la surveillance'
  },
  panel: {
    title: 'Vigilance',
    subtitle: 'Ce que Hermes a remarqué dans les comptes qu’il surveille.',
    empty: 'Hermes ne surveille aucun compte. Ouvrez une app connectée et activez « Laisser Hermes surveiller ceci ».',
    loadFailed: 'Chargement impossible.',
    retry: 'Réessayer',
    today: 'Aujourd’hui',
    settings: 'Réglages',
    steppedIn: 'Fois où Hermes est intervenu',
    steppedInValue: (used: number, cap: number) => `${used} sur ${cap} aujourd’hui`,
    itemsSorted: 'Éléments triés',
    costToday: 'Coût aujourd’hui',
    costUnderCent: 'moins de 0,01 $',
    savedForDigest: 'Gardé pour votre résumé',
    items: (count: number) => (count === 1 ? '1 élément' : `${count} éléments`),
    quietHours: 'Heures calmes',
    quietFrom: 'De',
    quietTo: 'À',
    quietHint: 'Hermes n’intervient que pour les expéditeurs importants',
    quietNow: 'Heures calmes en cours',
    dailyCap: 'Au plus par jour',
    dailyCapHint: 'Au-delà, Hermes garde tout pour votre résumé',
    digestAt: 'Résumé quotidien',
    nextDigest: (when: string) => `Prochain ${when}`,
    accounts: 'Comptes surveillés',
    saved: 'Enregistré',
    saveFailed: 'Échec de l’enregistrement'
  }
}
