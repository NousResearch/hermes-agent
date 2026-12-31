import type { UpdateWaitCopy } from './types_update_wait'

export const frUpdateWait: UpdateWaitCopy = {
  preflightHeading: count => (count === 1 ? '1 tâche active en cours' : `${count} tâches actives en cours`),
  preflightBody:
    'Le travail en cours n’est jamais interrompu. Lancer la mise à jour attend la fin de ces tâches avant le redémarrage.',
  windowsAppBody:
    'Hermes se ferme le temps que ce travail se termine, pendant 10 minutes au maximum, puis se met à jour et se rouvre. Ce qui est encore en cours après ce délai est arrêté.',
  thisDeviceBody:
    'Hermes se ferme et laisse d’abord ce travail se terminer, pendant environ 30 minutes au maximum par défaut, puis se met à jour et se rouvre. La mise à jour n’arrête rien de tout cela.',
  thisDeviceForceBody:
    'Les réponses de chat dans cette app et les exécutions planifiées sont coupées et ne sont pas relancées. Les commandes en arrière-plan sont arrêtées. Les sous-agents en arrière-plan ne reprennent après le redémarrage que si delegation.auto_resume est activé.',
  preflightErrorHeading: 'Impossible de vérifier les tâches actives',
  retryCheck: 'Réessayer la vérification',
  updateWhenIdle: 'Mettre à jour une fois inactif',
  waitingTitle: 'En attente de la fin du travail actif',
  waitingBody: 'Le travail en cours n’est jamais interrompu. La mise à jour reprendra automatiquement dès la fin.',
  waitingCountdown: remaining => `Fenêtre d’attente : ${remaining} restantes`,
  waitingForAnswer: 'Attend votre réponse',
  openChat: 'Ouvrir le chat',
  continueInBackground: 'Continuer en arrière-plan',
  cancelUpdate: 'Annuler la mise à jour',
  cancelling: 'Annulation…',
  cancelUnavailable: 'La mise à jour est déjà en cours d’application et ne peut plus être annulée.',
  forceAction: 'Arrêter le travail actif et mettre à jour',
  forceConfirmTitle: 'Arrêter le travail actif et mettre à jour maintenant ?',
  forceConfirmBody: count =>
    count === 1
      ? 'Cela interrompt 1 tâche en cours pour redémarrer le backend immédiatement.'
      : `Cela interrompt ${count} tâches en cours pour redémarrer le backend immédiatement.`,
  forceConfirmAction: 'Arrêter et mettre à jour',
  forcing: 'Arrêt du travail actif…',
  keepWaiting: 'Continuer d’attendre',
  pillHint: count => (count > 0 ? `attente · ${count}` : 'attente'),
  pillTooltip: count =>
    count === 1
      ? 'Mise à jour du backend en attente d’1 tâche active — cliquer pour voir'
      : `Mise à jour du backend en attente de ${count} tâches actives — cliquer pour voir`,
  kindChat: 'Chat actif',
  kindRoutine: 'Routine en cours',
  kindSubagent: 'Sous-agent',
  kindProcess: 'Commande en arrière-plan',
  kindApi: 'Requête API',
  kindDeferred: 'Travail restant d’un tour précédent',
  kindMutation: 'Modification d’un chat',
  kindNotice: 'Résultat d’un sous-agent à transmettre',
  kindBackgroundPrompt: 'Prompt en arrière-plan',
  kindSideQuestion: 'Question annexe',
  kindPreviewRestart: 'Redémarrage de l’aperçu',
  kindWork: 'Tâche active'
}
