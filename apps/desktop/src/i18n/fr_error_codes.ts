import type { Translations } from './types'

type ThreadCopy = Translations['assistant']['thread']

// The error card's per-code title and body (lib/error-surface-copy.ts), keyed by error_surface.code.
export const frErrorCodes: Partial<ThreadCopy['errorCodes']> = {
  compression_deferred: {
    title: 'Cette conversation doit d’abord être résumée',
    body: 'Hermes raccourcit une longue conversation avant de pouvoir répondre. Rien n’est perdu. Renvoyez votre message dans un instant.',
    bodyNoRetry: 'Certains outils ont peut-être déjà été exécutés. Vérifiez les résultats avant de continuer.'
  },
  cron_session_read_only: {
    title: 'Cette conversation appartient à une tâche planifiée',
    body: 'Elle n’exécute que cette tâche ; votre message n’a donc pas été exécuté. Démarrez une nouvelle conversation pour l’envoyer.'
  },
  session_read_only: {
    title: 'Cette conversation est en lecture seule',
    body: 'C’est un historique enregistré que Hermes peut afficher mais pas poursuivre ; votre message n’a donc pas été exécuté. Démarrez une nouvelle conversation pour l’envoyer.'
  },
  workspace_unavailable: {
    title: 'Le dossier de cette conversation a disparu',
    body: "Le dossier dans lequel travaille cette conversation a été déplacé ou supprimé ; votre message n'a donc pas été exécuté. Recréez le dossier ou utilisez « Déplacer vers un projet » pour lui en attribuer un autre, puis réessayez."
  },
  launch_credentials_unavailable: {
    title: 'La clé API de cette conversation a changé',
    body: "Cette conversation a démarré avec une clé API qui a depuis été modifiée ou supprimée ; votre message n'a donc pas été envoyé. Une conversation ouverte ne passe jamais d'elle-même à une autre clé. Utilisez « Démarrer une nouvelle session » pour utiliser votre clé actuelle."
  },
  local_model_not_found: {
    title: (_provider, model) => `${model || 'Ce modèle local'} est introuvable sur cet ordinateur`,
    body: 'Il a peut-être été supprimé, ou son nom est mal saisi. Votre message n’a été envoyé à aucun modèle. Choisissez un autre modèle.'
  },
  local_pick_pending: {
    title: 'Le passage au modèle local n’est pas terminé',
    body: 'Votre message n’a été envoyé à aucun modèle. Réessayez pour terminer le changement et confirmez-le si demandé, ou choisissez un autre modèle.'
  },
  local_runtime_unavailable: {
    title: 'Impossible de joindre le serveur de modèles local',
    body: 'Le serveur de modèles local ne tourne pas encore : il est peut-être encore en train de démarrer. Réessayez dans un instant, ou passez à un autre modèle.',
    bodyNoRetry:
      'Dans l’application de bureau Hermes, choisissez « Installer le moteur » s’il manque ou « Activer » s’il est déjà installé. Vous pouvez aussi lancer `hermes model` dans un terminal ou changer de modèle.'
  },
  data_policy_denied: {
    title: 'Cette conversation nécessite un modèle qui ne s’entraîne pas sur vos données',
    body: (provider, model) =>
      `Cette conversation contient un résultat provenant d’une application connectée. ${model || 'Ce modèle'} sur ${provider} peut s’entraîner sur vos données, donc Hermes ne l’a pas envoyée. Choisissez un modèle qui ne le fait pas, ou démarrez une nouvelle conversation.`
  }
}
