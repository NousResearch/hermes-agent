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
    inUseForWatching: 'Utilisé pour la surveillance',
    checkedEvery: (minutes: number) => `toutes les ${minutes} min`,
    checkedFewTimesADay: 'quelques fois par jour, quand vous êtes d’habitude actif',
    inactive: 'ne tourne pas : son veilleur est arrêté ou absent',
    unmatchedGrant: (app: string, label: string) =>
      `Hermes a une surveillance enregistrée « ${label} » qui ne désigne aucun compte ${app} précis ici, donc il n’en lit aucun. Arrêtez-la, puis activez la surveillance sur le compte voulu.`,
    stopThisWatch: 'Arrêter cette surveillance',
    lastNeededYou: (reason: string) => `Dernier élément qui vous concernait : ${reason}`,
    lastForDigest: (reason: string) => `Dernier élément gardé pour votre résumé : ${reason}`,
    nameFirst: (app: string) =>
      `Nommez d’abord ce compte (Renommer, dans son menu) pour que Hermes le distingue de vos autres comptes ${app}.`,
    pushArrived: (when: string) => `mise à jour envoyée reçue ${when}`,
    noLongerConnected: 'n’est plus connecté',
    staleSignIn: (name: string) =>
      `Hermes surveillait une ancienne connexion ${name} qui n’est plus connectée, il ne peut donc plus la vérifier. Activez la surveillance du compte reconnecté pour qu’il reste surveillé.`,
    stopOld: 'Ne plus surveiller l’ancienne connexion',
    stoppingUnconfirmed:
      'Arrêté. Nous Portal ne l’a pas encore confirmé ; Hermes continue de le demander et ignore ce qui arrive encore.',
    stoppingVendorCleanup: (app: string) =>
      `Arrêté. Nous Portal a mis fin à la surveillance ; le nettoyage côté ${app} est encore en cours et réessayé toutes les heures. Hermes ignore ce qui arrive encore.`
  },
  panel: {
    title: 'Vigilance',
    subtitle: 'Ce que Hermes a remarqué dans les comptes qu’il surveille.',
    empty: 'Hermes ne surveille aucun compte. Ouvrez une app connectée et activez « Laisser Hermes surveiller ceci ».',
    loadFailed: 'Chargement impossible.',
    retry: 'Réessayer',
    today: 'Aujourd’hui',
    settings: 'Quand Hermes intervient',
    steppedIn: (n: number) => `Hermes est intervenu ${n} fois aujourd’hui`,
    dailyLimitReached: (n: number) => `Limite quotidienne atteinte : Hermes en a gardé ${n} de plus pour votre résumé`,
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
    digestWindow: (at: string, source: string) => `${at} (${source})`,
    digestSource: {
      activity: 'peu après le début habituel de votre journée',
      config: 'tel que défini dans votre configuration',
      default: 'jusqu’à ce que Hermes sache quand commence votre journée'
    }
  }
}
