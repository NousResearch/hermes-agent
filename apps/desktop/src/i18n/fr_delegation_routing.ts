import type { DelegationRoutingTranslations } from './types_delegation_routing'

export const frDelegationRouting: DelegationRoutingTranslations = {
  devices: {
    title: 'Appareils liés',
    intro:
      'Envoyez des tâches à une machine de confiance dans les nouvelles discussions. Chaque sens exige une autorisation distincte. L’accès aux fichiers n’est pas isolé.',
    chooseMachine: 'Machine enregistrée',
    noConnections:
      'Aucune machine éligible. Enregistrez une connexion dans le profil par défaut pour demander une liaison.',
    request: 'Demander une liaison',
    gitHint: 'Utilisez le même commit Git sur les deux machines, sans modification locale.',
    incoming: peer => `${peer} veut exécuter des tâches ici. N’acceptez que si vous faites confiance à cette machine.`,
    expiresAt: time => `Expire à ${time}`,
    removedOffline: 'Lien supprimé ici. L’autre machine était hors ligne. Vérifiez ses liens avant de réessayer.',
    approve: 'Approuver',
    decline: 'Refuser',
    pending: 'En attente d’approbation dans Paramètres → Machines sur l’autre machine',
    linked: 'Liaison établie',
    denied: 'Demande refusée',
    requestExpired: 'Demande expirée. Envoyez une nouvelle demande.',
    requestMismatch: 'Les commits Git diffèrent. Sélectionnez le même commit sur les deux machines.',
    requestConflict: 'Vérifiez si une liaison ou une demande existe déjà pour cette machine et ce projet.',
    requestOffline: 'Machine indisponible. Vérifiez la connexion enregistrée et réessayez.',
    balance: 'Répartir les tâches automatiquement',
    balanceHint: 'Répartissez les tâches sans machine désignée. Sinon, elles s’exécutent ici.',
    manual: 'Appairage manuel',
    manualHint: 'L’échange de codes accorde un accès dans les deux sens. N’appairez que des machines de confiance.',
    add: 'Créer une invitation',
    join: 'Rejoindre avec un code',
    setup:
      'Activez les deux serveurs API. Vérifiez la racine Git locale et saisissez vous-même l’adresse du serveur distant.',
    name: 'Cet appareil',
    peer: 'Autre appareil',
    project: 'Nom du projet',
    root: 'Racine Git locale',
    url: 'URL de l’autre serveur API',
    files: 'Lire et écrire des fichiers',
    terminal: 'Autoriser les commandes du terminal',
    create: 'Créer un code',
    invitation: 'Code d’invitation',
    copyInvitation: 'Copier l’invitation',
    accept: 'Rejoindre et créer une réponse',
    copyReply: 'Copier la réponse',
    exchange: 'Sur l’autre appareil, choisissez « Rejoindre avec un code » et collez cette invitation. Expiration à',
    sendReply: 'Collez cette réponse sur l’appareil d’origine et choisissez « Terminer la liaison ». Expiration à',
    mine: 'Code de cet appareil',
    other: 'Code de réponse',
    confirm: 'Terminer la liaison',
    saved: 'Liaison enregistrée ici. Testez la connexion à l’autre appareil.',
    checking: 'Vérification de la liaison…',
    check: 'Tester la liaison',
    unlink: 'Dissocier',
    ready: 'Liaison vérifiée',
    busy: 'Connecté mais occupé',
    offline: 'Vérification impossible. Vérifiez les deux liaisons et l’URL de l’API.',
    incompatible: 'Vérifiez la révision Git, les outils, le système et l’architecture.',
    blocked: 'Les réglages manuels ou administrés priment.',
    names: 'Utilisez des noms distincts commençant par une minuscule, avec seulement a–z, chiffres et tirets.',
    address: 'Saisissez l’URL HTTPS de l’autre serveur API ou un tunnel local, sans identifiants.',
    checkout: 'Saisissez le chemin absolu d’une racine Git locale propre avec un commit.',
    conflict: 'Vérifiez les doublons. Le nom local, le projet, la racine et les droits doivent être identiques.',
    mismatch: 'Code incorrect. Copiez le code complet directement depuis l’autre appareil.',
    expired: 'Code expiré. Annulez l’invitation et créez-en une autre.',
    failed: 'Échec de la mise à jour. Vérifiez la connexion et réessayez.'
  },
  title: 'Routage',
  settingsTitle: 'Paramètres par défaut des sous-agents',
  intro: 'Comment chaque sous-agent obtient son modèle.',
  modes: {
    default: { label: 'Par défaut', description: 'Chaque sous-agent utilise le modèle sous-agent ci-dessous.' },
    model_map: {
      label: 'Routes de modèle',
      description: "Nommez quelques modèles. L'agent en choisit un pour chaque sous-agent."
    },
    profile_routes: {
      label: 'Routes de profil',
      description:
        "Les sous-agents s'exécutent sous l'un de vos profils, avec son propre modèle, ses skills et ses clés."
    }
  },
  inUse: 'Utilisé',
  plugin: 'Plugin',
  pluginMissing: 'Routes de modèle et Routes de profil proviennent du plugin Advanced Delegation.',
  pluginDisabled: 'Advanced Delegation est installé mais désactivé pour ce profil.',
  pluginNotLoaded:
    "Advanced Delegation est activé, mais Hermes ne l'a pas encore chargé. Redémarrez Hermes pour terminer.",
  installPlugin: 'Installer le plugin',
  installUnavailable:
    "Advanced Delegation n'est pas encore dans le catalogue de plugins. Installez-le depuis Capacités › Plugins.",
  enablePlugin: 'Activer',
  enableFailed: "Impossible d'activer Advanced Delegation",
  modeFailed: 'Impossible de modifier le routage des sous-agents',
  loadFailed: 'Impossible de charger le routage des sous-agents',
  blockedPill: 'Inactif',
  blockedDetail:
    'Ce mode est enregistré : Hermes refuse donc chaque sous-agent au lieu de passer discrètement à Par défaut.',
  blockedMissing: 'Les sous-agents ne démarreront pas tant qu’Advanced Delegation n’est pas installé.',
  blockedDisabled: 'Les sous-agents ne démarreront pas tant qu’Advanced Delegation n’est pas activé pour ce profil.',
  blockedNotLoaded:
    'Les sous-agents ne démarreront pas tant que Hermes n’a pas chargé Advanced Delegation. Redémarrez Hermes pour terminer.',
  blockedUnavailable: label =>
    `Les sous-agents ne démarreront pas tant que ${label} ne peut pas fonctionner ici. Son plugin indique qu’il ne le peut pas.`,
  blockedUnregistered: name =>
    `Les sous-agents ne démarreront pas tant qu’un plugin fournissant « ${name} » n’est pas installé et activé.`,
  thirdPartyDescription: 'Fourni par un plugin. Ses réglages se trouvent dans ce plugin.',

  modelRoutesTitle: 'Routes de modèle',
  modelRoutesEmpty:
    'Aucune route pour l’instant. Tant que vous n’en ajoutez pas, les sous-agents utilisent le modèle de l’agent principal.',
  addRoute: 'Ajouter une route',
  editRoute: 'Modifier',
  makeDefault: 'Définir par défaut',
  deleteRoute: 'Supprimer',
  defaultBadge: 'Par défaut',
  routeActions: name => `Actions pour ${name}`,
  deleteConfirmTitle: name => `Supprimer la route « ${name} » ?`,
  deleteConfirmBody: 'Les sous-agents ne pourront plus la choisir.',
  deleteConfirmNextDefault: name => `C'est la route par défaut : « ${name} » devient donc la route par défaut.`,
  deleteConfirmAction: 'Supprimer la route',
  saveFailed: "Impossible d'enregistrer les routes",
  baseUrlRoute: url => `point de terminaison ${url}`,

  dialogNew: 'Nouvelle route de modèle',
  dialogEdit: 'Modifier la route de modèle',
  dialogDesc: "L'agent lit le nom et la description pour décider quelle route prend un sous-agent.",
  nameLabel: 'Nom',
  namePlaceholder: 'ex. fast',
  nameHint: "Court, sans espaces. L'agent choisit les routes par ce nom.",
  descriptionLabel: "Quand l'utiliser",
  descriptionPlaceholder: 'ex. Économique et rapide : recherches, résumés, modifications simples.',
  descriptionHint: "Une ligne que l'agent lit avant de choisir.",
  providerLabel: 'Fournisseur',
  providerPlaceholder: 'Choisir un fournisseur',
  modelLabel: 'Modèle',
  effortLabel: 'Intensité du raisonnement',
  effortInherit: 'Valeur par défaut des sous-agents',
  tierLabel: 'Vitesse',
  tierNormal: 'Normale',
  tierFast: 'Rapide',
  tierUltrafast: 'Ultra-rapide',
  tierHint: 'Uniquement sur les modèles qui la proposent.',
  daybreakLabel: 'Daybreak',
  daybreakOff: 'Désactivé',
  daybreakOn: 'Activé',
  daybreakHint: 'Accès de confiance OpenAI avec moins de garde-fous, pour cette route uniquement.',
  daybreakUnlisted:
    'Ce modèle n’est pas listé pour Daybreak sur votre compte. Désactivez-le ou choisissez un autre modèle.',
  daybreakNeedsPlugin:
    'Votre plugin Advanced Delegation ne gère pas encore les routes Daybreak. Mettez-le à jour ou désactivez ceci.',
  contextLabel: 'Contexte',
  contextStandard: 'Standard',
  contextExtended: (size: string) => `Étendu (${size})`,
  contextHint:
    'Une fenêtre de contexte plus grande pour cette route uniquement ; consomme davantage votre forfait à chaque tour.',
  optional: 'facultatif',
  errors: { required: 'Obligatoire', spaces: "Pas d'espaces", duplicate: 'Une autre route utilise déjà ce nom' },
  saveRoute: 'Enregistrer la route',
  createRoute: 'Ajouter une route',

  profileRoutesTitle: 'Profils sous lesquels les sous-agents peuvent tourner',
  profileRoutesHint: 'Chaque profil coché apporte son propre modèle, ses skills, sa persona et ses clés.',
  profileDescriptionPlaceholder: "Quand l'utiliser (facultatif)",
  profileDefault: 'Par défaut',
  profileEmpty: "Aucun autre profil pour l'instant. Créez-en un depuis la barre des profils.",
  profileMissing: name => `${name} (le profil n'existe plus)`,

  inactiveTitle: 'Inutilisé dans ce mode',
  inactiveModelMap: route =>
    `Les routes de modèle choisissent le modèle de chaque sous-agent. Les sous-agents qui ne choisissent aucune route utilisent « ${route} ».`,
  inactiveProfiles: profile =>
    `Les routes de profil choisissent le profil de chaque sous-agent. Les sous-agents qui ne choisissent aucun profil tournent sous « ${profile} ».`,
  inactiveModelMapNoDefault:
    'Les routes de modèle choisissent le modèle de chaque sous-agent. Les sous-agents sans route utilisent le modèle de l’agent principal.',
  inactiveProfilesNoDefault:
    'Les routes de profil choisissent le profil de chaque sous-agent. Les sous-agents sans profil utilisent le modèle de l’agent principal.',
  inactivePlugin: label => `${label} choisit le modèle de chaque sous-agent, ce réglage ne s’applique donc pas.`,
  useDefault: 'Passer à Par défaut'
}
