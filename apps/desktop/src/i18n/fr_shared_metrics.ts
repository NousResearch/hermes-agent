export const frSharedMetrics = {
  consentTitle: 'Partager les statistiques d’utilisation ?',
  dialogTitle: 'Statistiques d’utilisation',
  consentBody:
    'Hermes peut compter la façon dont vous l’utilisez : durée des sessions, modèles et outils utilisés, et moments où quelque chose échoue. Il n’enregistre jamais vos messages, fichiers, chemins ni textes d’erreur.',
  whatIsCollected: 'Ce qui est compté',
  collectedActivity: 'Sessions : durée, résultat, type d’erreur, temps actif par jour',
  collectedModels: 'Modèles, totaux de tokens, routage Welcome ou Portal, nouvelles tentatives et bascules. Aussi : origine des installations, tâches interrompues et état de transmission des métriques',
  collectedNames: 'Fonctionnalités : outils intégrés, commandes et zones de l’app utilisés, réglages modifiés ou désactivés',
  collectedMilestones:
    'Configuration : étapes terminées, connexions aux fournisseurs, nombre de skills, plugins et tâches',
  collectedReliability:
    'Santé de l’app : plantages, vitesse de démarrage et de réponse, mises à jour, connexions de messagerie, combien de passerelles de chaque type vous connectez, comment elles se connectent et démarrent, et si la connexion réussit',
  collectedUsage:
    'Qualité de l’agent : modifications manquées, appels d’outils défaillants, boucles bloquées, coût par tâche',
  collectedMachine:
    'Machine : système d’exploitation, plage de RAM, type de GPU, version de Hermes, utilisation de modèles locaux',
  sending:
    'Si vous partagez, Hermes envoie les statistiques à Nous une fois par jour avec un identifiant aléatoire propre à ce profil. Hormis une note unique indiquant que Hermes a été installé, les statistiques d’avant votre accord ne sont jamais envoyées. Modifiez ce choix à tout moment dans les Paramètres.',
  readDocs: 'Lire tous les détails',
  share: 'Partager avec Nous',
  off: 'Non merci',
  saveFailed: 'Impossible d’enregistrer votre choix',
  sendLabel: 'Partager les statistiques d’utilisation avec Nous',
  sendDesc:
    'Uniquement des comptages, envoyés une fois par jour avec un identifiant aléatoire pour ce profil. Jamais vos messages, fichiers, chemins ni textes d’erreur.',
  unavailable: 'Mettez à jour le backend Hermes pour modifier ce réglage.',
  stripBody: 'Uniquement des comptages. Jamais vos messages ni vos fichiers.',
  stripReaskBody:
    'Nouvelle demande : une version précédente pouvait enregistrer « Non merci » avant que vous ne voyiez cette question.',
  stripChoices: { share: 'Partager avec Nous', off: 'Non merci' },
  stripDetails: 'Détails',
  dataUse: {
    title: 'Utilisation des données par le fournisseur de modèle',
    intro: 'Les statistiques d’utilisation ne concernent que Hermes. Les désactiver ne change pas ce que votre fournisseur de modèle fait de vos discussions.',
    chats: 'Discussions et fichiers dans les statistiques',
    chatsValue: 'Jamais inclus',
    training: 'Entraînement des modèles',
    retention: 'Conservation',
    notByDefault: 'Non utilisé pour l’entraînement par défaut',
    trains: 'Utilisé pour entraîner les modèles du fournisseur',
    depends: 'Dépend du fournisseur en amont et des réglages de votre compte',
    unknown: 'Inconnu : non vérifié pour cette route',
    days: (days: number) => `Conservé jusqu’à ${days} jours par défaut`,
    source: 'Politique du fournisseur',
    controls: 'Réglages de confidentialité du compte',
    noRoute: 'Aucun modèle n’est configuré pour cet agent.',
    unverified: 'Aucune politique vérifiée pour ce point de terminaison.'
  }
}
