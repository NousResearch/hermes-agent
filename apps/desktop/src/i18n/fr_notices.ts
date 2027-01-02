import type { TranslationOverrides } from './define-locale'
import { frDesktopCommands } from './fr_desktop_commands'
import { frSessionCommands } from './fr_session_commands'

// Shell notices (remote-display toast, butterbar, keep-awake offer), spread into fr.ts.
export const frNotices = {
  remoteDisplayBanner: {
    message: reason =>
      `Rendu logiciel actif — affichage distant détecté (${reason}). L'accélération GPU est désactivée pour éviter les scintillements.`
  },
  previewDraft: {
    discardTitle: 'Abandonner les modifications non enregistrées ?',
    discardBody: label => `${label} contient des modifications non enregistrées. Si vous les abandonnez, elles seront perdues.`,
    discardConfirm: 'Abandonner les modifications'
  },
  butterbar: {
    goTo: (index, total) => `Afficher l'avis ${index} sur ${total}`,
    legal: {
      before: "L'utilisation de Hermes Agent est soumise à nos ",
      terms: "Conditions d'utilisation",
      between: ' et à notre ',
      privacy: 'Politique de confidentialité',
      after: '.'
    }
  },
  promptNotices: {
    legacySendUnconfirmed:
      "Ce serveur n'a pas pu confirmer l'envoi précédent de ce message ; il a peut-être déjà été exécuté. Vérifiez la conversation avant de le renvoyer.",
    restoredDraftAttachmentsDropped:
      "Les pièces jointes de votre message non envoyé n'ont pas été restaurées. Joignez-les à nouveau avant de l'envoyer.",
    mcpReloadDeferred:
      'Cette discussion est occupée : la modification MCP s’applique à la fin de son tour et au prochain rechargement MCP, ou à la réouverture de la discussion',
    mcpReloadUnavailable: servers => `Connexion impossible : ${servers}`,
    compactedTurnUnavailable:
      'Ce message a été résumé lors de la compression de la conversation : il ne peut plus être restauré ni modifié.',
    staleTurnUnavailable: 'Ce message ne fait plus partie de l’historique de cette discussion.',
    reviewTrashed: count =>
      count === 1
        ? 'Un nouveau fichier a été placé dans la corbeille. Vous pouvez l’y restaurer.'
        : `${count} nouveaux fichiers ont été placés dans la corbeille. Vous pouvez les y restaurer.`,
    sessionCommands: frSessionCommands,
    desktopCommands: frDesktopCommands
  },
  keepAwakeOffer: {
    title: 'Votre ordinateur s’est mis en veille pendant que Hermes travaillait',
    message:
      'Hermes peut empêcher la mise en veille pendant qu’une tâche s’exécute. L’écran s’éteint toujours, et sur batterie l’ordinateur peut quand même se mettre en veille.',
    action: 'Empêcher la veille pendant le travail'
  },
  freePlanLimit: {
    title: 'Vous avez épuisé votre quota gratuit',
    body: time =>
      (time ? `Votre quota gratuit sera renouvelé à ${time}. ` : '') +
      'À partir de 20 $ US par mois, les forfaits incluent un quota utilisable avec tous les modèles et donnent accès à Hermes dans le cloud, qui continue de travailler même lorsque votre ordinateur est éteint.',
    status: time => (time ? `Quota gratuit épuisé · Renouvellement à ${time}` : 'Quota gratuit épuisé'),
    viewPlans: 'Voir les forfaits',
    sendWhenResets: 'Envoyer au renouvellement du quota',
    sendsAt: time => `Envoi prévu à ${time}`,
    welcomeBack: 'Vous revoilà ! Souhaitez-vous que j’envoie votre message précédent ?',
    sendPrompt: 'Envoyer le message précédent'
  },
  billingBlock: {
    titleNous: 'Plus de crédits Nous',
    titleProvider: provider => `Plus de crédits — ${provider}`,
    fallbackMessage: 'Votre compte est à court de crédits. Ajoutez-en pour continuer.',
    openBilling: 'Ouvrir la facturation',
    addCredits: 'Ajouter des crédits',
    dismiss: 'Fermer'
  }
} satisfies Pick<
  TranslationOverrides,
  'remoteDisplayBanner' | 'previewDraft' | 'butterbar' | 'promptNotices' | 'keepAwakeOffer' | 'billingBlock' | 'freePlanLimit'
>
