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
  device: {
    badge: 'Votre ordinateur',
    badgeHint: 'Exécuté sur votre ordinateur, pas sur la machine de l’agent.',
    askTitle: (agent, machine) => `Laisser ${agent} sur ${machine} utiliser cet ordinateur ?`,
    askBody:
      'Il pourra exécuter des commandes, modifier des fichiers et utiliser des apps ici, avec vos approbations de commandes habituelles. « Ne pas autoriser » le désactive pour cet agent ; vous pourrez le réactiver depuis sa page.',
    allow: 'Autoriser',
    deny: 'Ne pas autoriser',
    askFailed: 'Impossible d’enregistrer votre réponse'
  },
  fileEdit: {
    title: 'Autoriser cette modification du fichier ?',
    partial: 'Cette modification est trop longue pour être affichée en entier : la partie centrale est omise.'
  },
  schedule: {
    title: 'Planifier cette tâche ?',
    allowSession: 'Autoriser pour cette discussion',
    alwaysAllowMenu: 'Toujours autoriser les nouvelles tâches…',
    alwaysTitle: 'Toujours autoriser les nouvelles tâches planifiées ?',
    alwaysDescription:
      'Hermes créera des tâches planifiées sans demander. Vous pouvez réactiver la demande en retirant cron_create de command_allowlist dans config.yaml.',
    timedOutSystemLine:
      'Délai d’approbation dépassé — la tâche n’a pas été créée. Demandez à Hermes de réessayer, ou augmentez la limite dans Réglages → Sécurité → Délai d’approbation.',
    editTitle: 'Modifier cette tâche ?',
    editBefore: 'Avant',
    editAfter: 'Après',
    editSchedule: 'Planification',
    editTimeZone: 'Fuseau horaire',
    editNextRun: 'Prochaine exécution',
    editRequest: 'Votre message',
    editSuggested: 'Hermes a proposé cette modification. Vous n’avez pas demandé de tâche dans ce message.',
    editFullRequest: 'Demande complète',
    editTimedOutSystemLine:
      'Délai d’approbation dépassé — la tâche n’a pas été modifiée. Demandez à Hermes de réessayer, ou augmentez la limite dans Réglages → Sécurité → Délai d’approbation.',
    batchTitle: 'Planifier ces tâches ?',
    batchSelected: (kept: number, total: number) => `${kept} sur ${total} sélectionnée(s)`,
    batchNone: 'Sélectionnez au moins une tâche à autoriser',
    savedJob: (name: string) => `« ${name} » enregistrée`,
    undo: 'Annuler',
    undone: 'Supprimée',
    undoFailed: 'Suppression impossible'
  },
  runsOn: {
    device: 'S’exécute sur votre ordinateur',
    deviceHint: 'Via cette app, hors de la machine ou du bac à sable de l’agent. N’approuvez que ce que vous voulez voir fait sur cet ordinateur.',
    ssh: 'S’exécute sur l’hôte SSH de l’agent',
    docker: 'S’exécute dans le conteneur Docker de l’agent',
    sandbox: 'S’exécute dans le bac à sable cloud de l’agent',
    other: name => `S’exécute dans l’environnement ${name} de l’agent`,
    agentHint: 'Les fichiers montés peuvent être modifiés.'
  },
  boundary: {
    hostLabel: 'Où',
    toolHost: 'L’hôte d’outils de l’agent',
    device: 'Votre ordinateur',
    availabilityLabel: 'Disponible',
    availability: { verified: 'Vérifié maintenant', configured: 'Configuré, pas encore vérifié', unavailable: 'Indisponible', unknown: 'Inconnu' },
    unavailableNotice: 'Indisponible pour le moment. Cette commande ne s’exécutera pas, et Hermes ne l’exécutera pas ailleurs à la place.',
    filesLabel: 'Fichiers',
    files: { host: 'Toute cette machine', device: 'Tout votre ordinateur', unknown: 'Non indiqué' },
    filesNone: 'Aucun dossier monté',
    filesMore: count => `+${count} autres`,
    hostAccess: 'accès à l’hôte activé',
    networkLabel: 'Réseau',
    network: { unrestricted: 'Aucune limite de sandbox', on: 'Activé', off: 'Désactivé', unknown: 'Non indiqué' },
    source: { verified: 'vérifié', configured: 'configuré', unknown: 'inconnu' }
  }
}
