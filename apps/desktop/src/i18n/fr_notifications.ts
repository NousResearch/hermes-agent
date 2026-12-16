// Notification settings copy used when the desktop locale loads.
export const frNotifications = {
  title: 'Notifications',
  intro: "Notifications système (pas les toasts de l'application). Par appareil.",
  enableAll: 'Activer les notifications',
  enableAllDesc: 'Désactivé coupe toutes les notifications ci-dessous.',
  focusedHint: 'Les alertes de fin ne se déclenchent que quand Hermes est en arrière-plan.',
  kinds: {
    approval: {
      label: 'Approbation requise',
      description: "Une commande attend que vous l'approuviez ou la rejetiez."
    },
    input: {
      label: 'Saisie requise',
      description: "Hermes a posé une question ou a besoin d'un mot de passe ou d'un secret."
    },
    turnDone: {
      label: 'Réponse prête',
      description: "Un tour s'est terminé pendant que Hermes était en arrière-plan."
    },
    turnError: {
      label: 'Échec du tour',
      description: 'Erreurs de tour en arrière-plan.'
    },
    backgroundDone: {
      label: 'Tâche en arrière-plan terminée',
      description: "Une commande terminal en arrière-plan s'est terminée."
    },
    inbox: {
      label: 'Résultats des tâches planifiées',
      description: 'Une tâche planifiée est terminée et son résultat est dans la boîte de réception.'
    },
    credits: {
      label: 'Alertes de crédits',
      description: "L'accès aux crédits est suspendu ou rétabli."
    },
    plugin: {
      label: 'Notifications des plugins',
      description: 'Un plugin desktop a envoyé une notification pendant que Hermes était en arrière-plan.'
    }
  },
  browserPermission: {
    title: 'Notifications du navigateur',
    allow: 'Autoriser',
    states: {
      default:
        "Affiche des alertes de ce navigateur quand l'onglet est en arrière-plan. Tant que vous ne l'autorisez pas, seul le titre de l'onglet clignote.",
      granted:
        "Autorisé. Les alertes s'affichent quand cet onglet est en arrière-plan ; le titre de l'onglet clignote aussi.",
      denied: "Bloqué dans les paramètres du site de ce navigateur. Le titre de l'onglet clignote quand même.",
      insecure: "Nécessite HTTPS, par exemple Tailscale serve. En HTTP simple, seul le titre de l'onglet clignote.",
      unsupported: "Ce navigateur ne peut pas afficher de notifications. Le titre de l'onglet clignote quand même."
    }
  },
  phonePresence: {
    title: 'Cet ordinateur pour les notifications du téléphone',
    description: 'Ce que cette fenêtre indique à Hermes sur votre présence. Un plugin de notifications sur téléphone décide quoi en faire.',
    unsupported: 'Sur ce backend, les notifications du téléphone ne dépendent pas de votre activité.',
    disconnected: 'Non connecté.',
    watchingComputer: (time: string) => `Tant qu’une conversation est ouverte dans cette fenêtre, Hermes sait quand vous avez utilisé cet ordinateur pour la dernière fois. Dernière saisie il y a ${time}.`,
    watchingWindow: (time: string) => `Tant qu’une conversation est ouverte dans cette fenêtre, Hermes sait quand vous avez utilisé cette fenêtre pour la dernière fois. Dernière saisie il y a ${time}.`,
    watchingWindowNoInput: 'Tant qu’une conversation est ouverte dans cette fenêtre, Hermes sait quand vous avez utilisé cette fenêtre pour la dernière fois. Aucune saisie détectée pour l’instant.'
  },
  test: 'Envoyer une notification de test',
  testTitle: 'Hermes',
  testBody: 'Les notifications fonctionnent.',
  testSent:
    "Test envoyé. Si rien n'apparaît, vérifiez les autorisations de notification de votre système et le mode Ne pas déranger.",
  testUnsupported: 'Ce système ne prend pas en charge les notifications natives.',
  route: {
    title: 'Où arrivent les alertes',
    desktop: {
      shown: 'Cet ordinateur : affichée. Les vraies alertes apparaissent quand Hermes est en arrière-plan ou que la conversation n\'est pas à l\'écran.',
      shownButOff: 'Cet ordinateur : le test s\'est affiché, mais les notifications sont désactivées, donc aucune vraie alerte n\'apparaîtra ici.',
      notShown: 'Cet ordinateur : non affichée. Ce système ne prend pas en charge les notifications natives.'
    },
    phone: {
      held: 'Téléphone : vous êtes actif sur cet ordinateur, donc un plugin de notifications téléphone qui suit l\'activité retiendrait son alerte.',
      mayAlert: 'Téléphone : vous n\'utilisez pas cet ordinateur, donc un plugin de notifications téléphone peut alerter.',
      notReported: 'Téléphone : inconnu. Cette fenêtre n\'indique pas à Hermes si vous êtes là en ce moment.'
    },
    phoneUnconfirmed: 'Hermes ne peut pas confirmer qu\'un téléphone est associé ni qu\'il a reçu quoi que ce soit.'
  },
  muteSoundsTitle: 'Couper les sons de l’interface',
  muteSoundsDesc:
    'Coupe les signaux automatiques de fin, d’activation et de réflexion, le retour haptique et les sons des notifications système. Les aperçus sonores et les réponses vocales restent audibles.',
  completionSoundTitle: 'Son de fin',
  completionSoundDesc: "Se joue à la fin d'un tour d'agent. Choisissez un préréglage et prévisualisez-le ici.",
  completionSoundPreview: 'Aperçu',
  completionSoundVolumeTitle: 'Volume du son de fin',
  completionSoundVolumeDesc: "Règle le volume du son joué à la fin d'un tour d'agent."
}
