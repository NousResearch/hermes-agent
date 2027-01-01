import type { TranslationOverrides } from './define-locale'

export const frOnboarding: TranslationOverrides['onboarding'] = {
  headerTitle: 'Configurons Hermes Agent pour vous',
  headerDesc:
    'Connectez un fournisseur de modèles pour commencer à discuter. La plupart des options nécessitent un clic.',
  preparingInstall: "Hermes finalise l'installation. Cela prend généralement moins d'une minute au premier lancement.",
  starting: 'Démarrage de Hermes…',
  setupSlowTitle: 'La configuration prend plus de temps que d’habitude.',
  setupSlowBody: 'Hermes est toujours en cours de démarrage en arrière-plan.',
  continueWithoutSetup: 'Continuer sans configuration',
  lookingUpProviders: 'Recherche des fournisseurs...',
  collapse: 'Réduire',
  otherProviders: 'Autres fournisseurs',
  haveApiKey: 'Vous avez une clé API ?',
  chooseLater: 'Je choisirai un fournisseur plus tard',
  recommended: 'Recommandé',
  otherProvider: {
    title: provider => `${provider} est inutilisable pour le moment`,
    message: other => `${other} est toujours connecté. Choisissez l’un de ses modèles pour continuer à discuter.`,
    chooseModel: 'Choisir un modèle'
  },
  connected: 'Connecté',
  featuredPitch: 'Un abonnement, 300+ modèles de pointe — la méthode recommandée pour exécuter Hermes',
  fireworksPitch: 'API de modèles directe — modèles de pointe hébergés par Fireworks',
  localModelsTitle: 'Exécuter des modèles en local',
  localModelsPitch: 'Aucun compte requis — téléchargez un modèle et exécutez-le sur cette machine',
  openRouterPitch: 'Une clé, des centaines de modèles — une valeur par défaut solide',
  apiKeyOptions: {
    fireworks: {
      short: 'API de modèles directe',
      description: 'Accès direct aux modèles hébergés par Fireworks AI.'
    },
    openrouter: {
      short: 'une clé, de nombreux modèles',
      description:
        'Héberge des centaines de modèles derrière une seule clé. Bonne valeur par défaut pour les nouvelles installations.'
    },
    openai: {
      short: 'Modèles de classe GPT',
      description: 'Accès direct aux modèles OpenAI.'
    },
    gemini: {
      short: 'Modèles Gemini',
      description: 'Accès direct aux modèles Google Gemini.'
    },
    xai: {
      short: 'Modèles Grok',
      description: 'Accès direct aux modèles xAI Grok.'
    },
    local: {
      short: 'auto-hébergé',
      description:
        'Pointez Hermes vers un point de terminaison local ou auto-hébergé compatible OpenAI (vLLM, llama.cpp, Ollama, etc).'
    }
  },
  backToSignIn: 'Retour à la connexion',
  getKey: 'Obtenir une clé',
  replaceCurrent: 'Remplacer la valeur actuelle',
  pasteApiKey: 'Collez votre clé API',
  localApiKeyPlaceholder: 'Clé API (facultatif — uniquement si votre point de terminaison en requiert une)',
  localModelNamePlaceholder: 'Nom du modèle (ex. command-a-plus-05-2026)',
  couldNotSave: "Impossible d'enregistrer l'identifiant.",
  connecting: 'Connexion',
  update: 'Mettre à jour',
  flowSubtitles: {
    api_key: 'Connectez-vous avec une clé API',
    pkce: 'Ouvre votre navigateur pour vous connecter, puis continue ici',
    device_code: 'Ouvre une page de vérification dans votre navigateur — Hermes se connecte automatiquement',
    external: 'Connectez-vous une fois dans votre terminal, puis revenez discuter'
  },
  startingSignIn: provider => `Démarrage de la connexion pour ${provider}...`,
  verifyingCode: provider => `Vérification de votre code avec ${provider}...`,
  connectedProvider: provider => `${provider} connecté`,
  connectedPicking: provider => `${provider} connecté. Choix d'un modèle par défaut...`,
  signInFailed: 'Échec de la connexion. Réessayez.',
  signInExpired:
    "La connexion a expiré dans l'attente de l'autorisation. Cela signifie généralement que la page de connexion s'est figée dans l'onglet ouvert (problème côté serveur) — terminez la connexion dans cet onglet, puis réessayez. Si le problème persiste, utilisez plutôt une clé API ou la solution de secours en ligne de commande.",
  signInDidNotFinish: provider =>
    `La connexion avec ${provider} ne s'est pas terminée. Vérifiez votre connexion Internet et réessayez, ou choisissez un autre fournisseur.`,
  tryAgain: 'Réessayer',
  useApiKeyInstead: 'Utiliser une clé API',
  errorDetails: 'Détails',
  pickDifferentProvider: 'Choisissez un autre fournisseur',
  signInWith: provider => `Se connecter avec ${provider}`,
  openedBrowser: provider => `Nous avons ouvert ${provider} dans votre navigateur.`,
  authorizeThere: 'Autorisez Hermes là-bas.',
  copyAuthCode: "Si le navigateur ne revient pas ici automatiquement, copiez le code d'autorisation ou l'URL de rappel complète depuis la barre d'adresse du navigateur et collez-la ci-dessous.",
  pasteAuthCode: "Coller le code d'autorisation ou l'URL de rappel",
  reopenAuthPage: "Rouvrir la page d'autorisation",
  waitingAuthorize: 'En attente de votre autorisation...',
  runOnMachine: machine => `Exécutez-la sur ${machine}, pas sur cet ordinateur.`,
  externalPending: provider =>
    `${provider} se connecte via sa propre CLI. Exécutez cette commande dans un terminal, puis revenez et choisissez « Je me suis connecté » :`,
  qwenOAuthDiscontinued:
    'La connexion OAuth de Qwen a été abandonnée. Exécutez cette commande dans un terminal, choisissez un fournisseur Qwen avec clé API, puis revenez et choisissez « Je me suis connecté » :',
  signedIn: 'Je me suis connecté',
  deviceCodeOpened: provider => `Nous avons ouvert ${provider} dans votre navigateur. Entrez ce code là-bas :`,
  reopenVerification: 'Rouvrir la page de vérification',
  copy: 'Copier',
  defaultModel: 'Modèle par défaut',
  defaultReadyDesc: 'Vous pouvez modifier votre modèle par défaut maintenant ou à tout moment depuis le compositeur.',
  defaultUnchangedDesc: "Votre modèle par défaut n'a pas été modifié. Les nouveaux modèles sont prêts dans le sélecteur.",
  freeTier: 'Gratuit',
  pro: 'Pro',
  free: 'Gratuit',
  price: (input, output) => `${input} entrant / ${output} sortant par Mtok`,
  change: 'Modifier',
  startChatting: 'Commencer',
  docs: provider => `Documentation ${provider}`,
  cliSignIn: {
    intro: "Votre navigateur ouvre la page de connexion. Validez-la, Hermes s'occupe du reste.",
    runYourself: 'Vous préférez le terminal ? Lancez la commande vous-même',
    starting: 'Ouverture de la page de connexion…',
    opened:
      'La page de connexion est ouverte dans votre navigateur. Validez-la et la suite se fait toute seule. Si la page affiche plutôt un code, collez-le ci-dessous.',
    startButton: 'Ouvrir la page de connexion',
    rowSubtitle: 'Connexion dans votre navigateur',
    codeLabel: 'Code de la page de connexion',
    codePlaceholder: 'Collez le code',
    reopen: 'Rouvrir la page de connexion',
    waiting: 'En attente de la fin dans le navigateur…',
    accountAddedTitle: 'Compte ajouté',
    signedInAgainTitle: 'Connecté',
    accountAdded: provider =>
      `Un autre compte ${provider} a été ajouté. Hermes passe au suivant quand un compte atteint la limite de son forfait.`,
    signedInAgain: provider => `Compte ${provider} reconnecté.`,
    accountsTitle: 'Comptes',
    accountsIntro: 'Hermes utilise un compte à la fois et passe au suivant quand il atteint la limite de son forfait.',
    addAccount: provider => `Ajouter un autre compte ${provider}`,
    stateActive: "En cours d'utilisation",
    stateReady: 'Prêt',
    stateSignedOut: 'Déconnecté',
    stateRateLimited: time => `Limite du forfait atteinte · de retour à ${time}`,
    signInAgain: 'Se reconnecter',
    remove: label => `Retirer ${label}`,
    removeDetail:
      "Hermes n'utilise plus ce compte et oublie sa connexion sur cet ordinateur. Le compte lui-même n'est pas modifié."
  }
}
