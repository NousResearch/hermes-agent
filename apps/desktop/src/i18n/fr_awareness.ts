import type { AwarenessCopy } from './types_awareness'

export const frAwareness: AwarenessCopy = {
  watch: {
    title: 'Laisser Hermes surveiller ceci',
    body: 'Hermes lit ici les nouveaux e-mails, événements et messages pour vous dire ce qui requiert votre attention. Il n’envoie jamais rien.',
    learnMore: 'Fonctionnement de la surveillance',
    switchLabel: (name: string) => `Laisser Hermes surveiller ${name}`,
    turnedOn: (name: string) => `Hermes surveille ${name}`,
    turnedOff: (name: string) => `Hermes ne surveille plus ${name}`,
    failed: 'Impossible de modifier la surveillance',
    broken: (error: string) => `Hermes n’a pas pu vérifier ce compte : ${error}`,
    lastChecked: (when: string) => `Dernière vérification ${when}`,
    notCheckedYet: 'Pas encore vérifié',
    paused: 'En pause'
  },
  panel: {
    title: 'Vigilance',
    subtitle: 'Ce que la surveillance de vos comptes a fait ces dernières 24 heures.',
    empty: 'Hermes ne surveille aucun compte. Ouvrez une app connectée et activez « Laisser Hermes surveiller ceci ».',
    loadFailed: 'Impossible de charger l’état.',
    retry: 'Réessayer',
    wakes: 'Réveils aujourd’hui',
    wakesValue: (used: number, cap: number) => `${used} sur ${cap}`,
    triage: 'Appels de tri',
    cost: 'Coût',
    waiting: 'En attente du résumé',
    quietHours: 'Heures calmes',
    quietFrom: 'De',
    quietTo: 'À',
    quietNow: 'Heures calmes en cours',
    dailyCap: 'Réveils par jour',
    digestAt: 'Résumé quotidien',
    nextDigest: (when: string) => `Prochain ${when}`,
    accounts: 'Comptes surveillés',
    saved: 'Enregistré',
    saveFailed: 'Échec de l’enregistrement'
  }
}
