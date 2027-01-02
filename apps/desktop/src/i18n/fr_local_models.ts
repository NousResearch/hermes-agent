import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

export const frLocalModels: TranslationOverride<Translations['settings']['localModels']> = {
  connectionChanged: 'La connexion des modèles locaux a changé',
  title: 'Modèles locaux',
  runtimeTitle: 'Moteur local',
  runtimeReady: backend => `Prêt · ${backend}`,
  serverRunning: 'En cours',
  runtimeInstalled: 'Moteur llama.cpp installé',
  runtimeInstalledDetail: (tag, backend) =>
    `Build ${tag}, backend ${backend}. Hermes démarre et gère le serveur pour vous.`,
  installTitle: 'Installer le moteur local',
  installDetail:
    "Télécharge le moteur d'inférence llama.cpp (quelques centaines de Mo). Les modèles téléchargés s'exécutent entièrement sur cette machine : aucun compte requis et aucune donnée ne quitte votre ordinateur.",
  installAction: 'Installer le moteur',
  installing: 'Installation du moteur…',
  installFailed: "Échec de l'installation du moteur",
  hardwareTitle: 'Cette machine',
  hardwareTitleOn: machine => `Matériel de ${machine}`,
  installDetailOn: machine =>
    `Télécharge le moteur d’inférence llama.cpp (quelques centaines de Mo) sur ${machine}. Les modèles téléchargés s’exécutent entièrement sur ${machine}, sans compte.`,
  quickstartDetailOn: (model, size, machine) =>
    `Un clic configure tout sur ${machine} : le moteur local, ${model} (téléchargement de ${size}) et votre modèle par défaut pour les nouvelles conversations.`,
  quickstartDetailReadyOn: (model, machine) =>
    `Un clic définit ${model} comme modèle par défaut pour les nouvelles conversations. Tout s’exécute sur ${machine}.`,
  hardwareLoading: 'Analyse de votre matériel…',
  vram: label => `${label} de mémoire GPU`,
  ram: label => `${label} de RAM`,
  unifiedMemory: 'Mémoire unifiée',
  modelsTitle: 'Modèles',
  recommended: 'Recommandé',
  recommendedReason: {
    'product-default': 'Le modèle par défaut de cette machine, choisi par son fabricant.',
    'best-quality-resident':
      "Le modèle de meilleure qualité qui tient entièrement dans votre GPU et s'exécute à pleine vitesse. La sélection équilibre qualité et vitesse prévue sur ce matériel.",
    'speed-gated-quality':
      'Un modèle de meilleure qualité tient sur cette machine, mais sa bande passante mémoire le rendrait trop lent. Celui-ci est le meilleur modèle qui reste rapide.'
  },
  missingDefaultTitle: 'Votre modèle par défaut est introuvable',
  missingDefaultDetail: model =>
    `Les nouvelles conversations doivent utiliser ${model}, mais son fichier n’est plus sur le disque. Choisissez un autre modèle ou téléchargez-le à nouveau.`,
  detectedServerTitle: 'Les nouvelles conversations utilisent un autre serveur local',
  detectedServerDetail: (model, server) =>
    `${model} n’est pas stocké dans Hermes. Les nouvelles conversations passent par le llama-server à l’adresse ${server}, qui exécute peut-être un autre modèle. Si ce n’est pas ce que vous voulez, choisissez un autre modèle.`,
  noRecommendationTitle: 'Aucune recommandation automatique pour cette machine',
  noRecommendationDetail:
    "La configuration automatique nécessite un modèle présélectionné qui tient entièrement dans la mémoire GPU ou unifiée et s'exécute à pleine vitesse. Vous pouvez toujours choisir un modèle ci-dessous ou parcourir d'autres modèles.",
  noRecommendationAction: 'Parcourir les modèles',
  downloaded: 'Téléchargé',
  downloadAction: size => `Télécharger · ${size}`,
  downloadProgress: (done, total) => `Téléchargement de ${done} sur ${total}`,
  downloadDoneToast: model => `${model} est prêt.`,
  installDoneToast: 'Le moteur local est installé et prêt.',
  quickstartTitle: 'Exécuter un modèle sur cette machine',
  quickstartDetail: (model, size) =>
    `Un clic configure tout : le moteur local, ${model} (téléchargement de ${size}) et votre modèle par défaut pour les nouvelles conversations. Aucune donnée ne quitte cet ordinateur.`,
  quickstartDetailReady: model =>
    `Un clic définit ${model} comme modèle par défaut pour les nouvelles conversations. Tout s'exécute sur cette machine.`,
  quickstartAction: 'Configurer pour moi',
  quickstartConfigure: 'Configuration…',
  quickstartDoneToast: model => `${model} est configuré : les nouvelles conversations s'exécutent sur cette machine.`,
  quickstartFailed: 'Échec de la configuration du modèle local',
  quickstartStageEngine: 'Moteur',
  quickstartStageModel: 'Modèle',
  quickstartStageFinish: 'Terminer',
  useAction: 'Utiliser',
  activePill: 'Par défaut',
  updateTitle: 'Mise à jour du moteur disponible',
  updateDetail: (next, current) =>
    `Une nouvelle build llama.cpp (${next}) est prête à être installée. Vous utilisez ${current}. Les modèles continuent de fonctionner pendant le téléchargement.`,
  updateSameBuildDetail: tag =>
    `Hermes fournit désormais llama.cpp ${tag} avec des fichiers nécessaires à son exécution. La mise à jour retélécharge le moteur. Les modèles continuent de fonctionner pendant le téléchargement.`,
  updateAction: 'Mettre à jour le moteur',
  updating: 'Mise à jour du moteur…',
  upToDateTitle: 'Moteur à jour',
  upToDateDetail: (tag, backend) =>
    `llama.cpp ${tag} (${backend}) est en cours d'exécution : il s'agit de la dernière build fournie par Hermes.`,
  activeDetail:
    "Les nouvelles conversations utilisent ce modèle. Il se charge lors de l'envoi de votre premier message.",
  activeNotLoaded: 'Se charge avec votre premier message',
  loadedPill: 'En mémoire',
  placementResident: 'entièrement sur le GPU',
  placementSpilled: 'partiellement dans la RAM',
  placementResidentTip: 'S’exécute entièrement dans la mémoire GPU avec cette fenêtre de contexte, à pleine vitesse.',
  placementSpilledTip:
    'Une partie de ce modèle s’exécute depuis la RAM système. Il fonctionne, mais plus lentement. Une build plus compacte ou un contexte plus petit tiendrait entièrement dans le GPU.',
  loadingPill: 'Chargement…',
  ejectTip: 'Libérer la mémoire GPU (le modèle se rechargera au prochain message)',
  ejected: 'Modèle déchargé : mémoire GPU libérée.',
  ejectFailed: 'Impossible de décharger le modèle',
  stopServer: 'Désactiver',
  startServer: 'Activer',
  runtimeRunningDetail:
    "Le serveur local est en cours d'exécution. Le désactiver libère toute la mémoire GPU et empêche les nouvelles conversations d'utiliser les modèles locaux jusqu'à sa réactivation.",
  serverStopped: 'Serveur local arrêté : mémoire GPU libérée.',
  serverStarted: 'Serveur local en cours d’exécution.',
  serverStopFailed: "Impossible d'arrêter le serveur local",
  serverStartFailed: 'Impossible de démarrer le serveur local',
  activating: 'Démarrage…',
  activateFailed: model => `Impossible de passer à ${model}`,
  activateDoneToast: model => `Les nouvelles conversations utilisent ${model}.`,
  downloadFailed: model => `Échec du téléchargement de ${model}`,
  pillFitsGpu: 'Tient dans votre GPU',
  pillUsesRam: 'Utilise la RAM système',
  pillTooBig: 'Trop volumineux pour cette machine',
  browseTitle: 'Trouver davantage de modèles',
  browseHint:
    'Recherchez dans tout Hugging Face. La taille des modèles téléchargés ici est automatiquement adaptée à votre machine, mais ils ne sont pas testés par notre équipe.',
  browsePlaceholder: 'Rechercher un modèle par nom ou auteur…',
  browseSearching: 'Recherche dans Hugging Face',
  browseListing: 'Lecture des fichiers du modèle',
  browseShowFiles: 'Afficher les fichiers',
  browseRefresh: 'Actualiser',
  browseDownloads: 'téléchargements',
  browseLikes: "mentions J'aime",
  browseGated: 'nécessite une connexion à Hugging Face',
  browseNoGguf: 'Aucun fichier de modèle compatible trouvé.',
  browseFitUnknown: 'Compatibilité inconnue',
  browseAlreadyDownloaded: 'Déjà téléchargé.',
  addedByYou: 'Ajouté par vous',
  browseDownloadStarted: 'Téléchargement de {name}',
  browseDownloadAria: 'Télécharger {name}',
  sideloadButton: 'Ajouter un fichier de modèle',
  sideloadTitle: 'Choisir un fichier de modèle GGUF',
  sideloadDone: '{name} ajouté.',
  sideloadAlreadyPresent: 'Déjà présent dans votre bibliothèque.',
  pillFullContext: max => `Contexte complet de ${max}`,
  pillFullContextTip: 'Utilise dès le départ la fenêtre de contexte complète du modèle',
  pillUpTo: max => `Contexte jusqu’à ${max}`,
  pillGrowsTip: 'Augmente automatiquement lorsque votre conversation a besoin de plus de place',
  pillVision: 'Comprend les images',
  deleteAction: 'Supprimer le modèle',
  deleteConfirm: model => `Supprimer ${model} du disque ?`,
  deleted: model => `${model} supprimé.`,
  deleteFailed: 'Échec de la suppression'
}
