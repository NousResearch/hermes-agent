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
    settings: 'Quand Hermes intervient',
    steppedIn: 'Fois où Hermes est intervenu',
    steppedInValue: (used: number, cap: number) => `${used} sur ${cap} aujourd’hui`,
    itemsSorted: 'Éléments triés',
    costToday: 'Coût aujourd’hui',
    costUnderCent: 'moins de 0,01 $',
    savedForDigest: 'Gardé pour votre résumé',
    items: (count: number) => (count === 1 ? '1 élément' : `${count} éléments`),
    quietHours: 'Heures calmes',
    quietWindow: (from: string, to: string, source: string) => `${from}–${to} (${source})`,
    quietSource: {
      activity: 'd’après vos heures d’activité habituelles',
      config: 'tel que défini dans votre configuration',
      default: 'les heures de nuit habituelles'
    },
    quietHint: 'Hermes n’intervient que pour les expéditeurs importants',
    quietNow: 'Heures calmes en cours',
    dailyCap: 'Au plus par jour',
    digestAt: 'Résumé quotidien',
    nextDigest: (when: string) => `Prochain ${when}`,
    accounts: 'Comptes surveillés',
    sortedBy: (model: string) => `trié par ${model}`,
    importantPeople: 'Hermes considère ces personnes comme importantes',
    importantPeopleEmpty:
      'Personne pour l’instant. Hermes l’apprend à partir des personnes à qui vous écrivez et répondez.',
    reasons: {
      acted: (_sent: number) => 'vous avez vite réagi aux alertes de Hermes à leur sujet',
      always: (_sent: number) => 'vous avez demandé à Hermes de toujours les laisser passer',
      emailed: (_sent: number) => 'vous leur avez écrit',
      emailed_often: (sent: number) => `vous leur avez écrit ${sent} fois en 90 jours`,
      never: (_sent: number) => 'vous avez demandé à Hermes de ne pas vous déranger pour eux',
      one_on_ones: (_sent: number) => 'vous avez des tête-à-tête avec eux',
      recurring: (_sent: number) => 'vous partagez des réunions récurrentes',
      reply_hour: (_sent: number) => 'vous répondez en moins d’une heure',
      reply_hours: (_sent: number) => 'vous répondez en quelques heures',
      slack: (_sent: number) => 'vous répondez à leurs messages Slack',
      starred: (_sent: number) => 'vous suivez leurs e-mails'
    },
    joinReasons: (first: string, second?: string) => (second ? `${first} et ${second}` : first),
    wakeCap: (n: number) => `Jusqu’à ${n} fois par jour`,
    digestWindow: (at: string, source: string) => `${at} (${source})`,
    digestSource: {
      activity: 'peu après le début habituel de votre journée',
      config: 'tel que défini dans votre configuration',
      default: 'jusqu’à ce que Hermes sache quand commence votre journée'
    }
  }
}
