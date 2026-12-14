import type { ApprovalCopy } from './types_approval'

export const frApproval: Partial<ApprovalCopy> = {
  gatewayDisconnected: "La Gateway Hermes n'est pas connectée",
  sendFailed: "Impossible d'envoyer la réponse d'approbation",
  reconnect: 'Se reconnecter',
  timedOutSystemLine:
    "Le délai d'approbation a expiré — la commande n'a pas été exécutée. Demandez à Hermes de réessayer ou augmentez la limite dans Paramètres → Sécurité → Délai d'approbation.",
  openSafetySettings: 'Ouvrir les paramètres de sécurité',
  run: 'Exécuter',
  command: 'Commande',
  moreOptions: "Plus d'options d'approbation",
  allowSession: 'Autoriser cette session',
  alwaysAllowMenu: 'Toujours autoriser…',
  jumpToApproval: 'Approbation requise',
  reject: 'Rejeter',
  alwaysTitle: 'Toujours autoriser cette commande ?',
  alwaysDescription: pattern =>
    `Cela ajoute le motif « ${pattern} » à votre liste d'autorisation permanente (~/.hermes/config.yaml). Hermes ne redemandera plus pour ce type de commande — que ce soit dans cette session ou dans une session future.`,
  alwaysAllow: 'Toujours autoriser',
  deny: 'Refuser',
  allow: 'Autoriser',
  allowHint: 'Jusqu’à la désactivation du bac à sable',
  denyReason: 'Motif du refus',
  denyReasonPlaceholder: 'Dites à Hermes pourquoi (facultatif)',
  access: {
    title: 'Accès au dossier',
    readOnly: 'Lecture seule',
    readWrite: 'Lecture et écriture',
    timedOut: folder =>
      `Le délai de la demande a expiré — l'accès au dossier ${folder} n'a pas été accordé. Demandez à Hermes de réessayer.`,
    alwaysTitle: 'Toujours autoriser ce dossier ?',
    alwaysDescription: 'Le dossier est ajouté au bac à sable de ce profil. Hermes ne le redemandera dans aucun chat.'
  },
  network: {
    title: 'Accès au site',
    timedOut: site =>
      `Le délai de la demande a expiré — l'accès à ${site} n'a pas été accordé. Demandez à Hermes de réessayer.`,
    alwaysTitle: 'Toujours autoriser ce site ?',
    alwaysDescription: 'Le site est ajouté aux sites autorisés de ce profil. Hermes ne le redemandera dans aucun chat.'
  },
  spoken: {
    asksCommand: who => `${who} demande à exécuter une commande`,
    asksAccess: who => `${who} demande l’accès à un dossier`,
    asksNetwork: who => `${who} demande l’accès à un site web`,
    position: (index, total) => `${index} sur ${total}`,
    needed: card => `Approbation requise : ${card}`,
    runLasts: run => `${run} l’autorise cette fois seulement.`,
    allowLasts: (allow, until) => `${allow} : ${until}.`,
    approvedOnce: target => `Approuvé une fois : ${target}`,
    allowed: target => `Autorisé : ${target}`,
    allowedSession: target => `Autorisé pour cette session : ${target}`,
    alwaysAllowed: target => `Toujours autorisé : ${target}`,
    rejected: target => `Rejeté : ${target}`,
    denied: target => `Refusé : ${target}`
  },
  device: {
    badge: 'Votre ordinateur',
    badgeHint: 'Exécuté sur votre ordinateur, pas sur la machine de l’agent.'
  }
}
