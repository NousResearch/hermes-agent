import type { TranslationOverrides } from './define-locale'

export const deOnboarding: TranslationOverrides['onboarding'] = {
  headerTitle: 'Hermes Agent für Sie einrichten',
  headerDesc:
    'Verbinden Sie einen Modell-Anbieter, um mit dem Chatten zu beginnen. Die meisten Optionen brauchen nur einen Klick.',
  preparingInstall:
    'Hermes schließt die Installation ab. Das dauert beim ersten Start normalerweise unter einer Minute.',
  starting: 'Hermes wird gestartet…',
  setupSlowTitle: 'Die Einrichtung dauert länger als üblich.',
  setupSlowBody: 'Hermes wird im Hintergrund noch gestartet.',
  continueWithoutSetup: 'Ohne Einrichtung fortfahren',
  lookingUpProviders: 'Anbieter werden gesucht...',
  collapse: 'Einklappen',
  otherProviders: 'Andere Anbieter',
  haveApiKey: 'Ich habe bereits einen API-Key',
  chooseLater: 'Ich wähle später einen Anbieter',
  recommended: 'Empfohlen',
  otherProvider: {
    title: provider => `${provider} kann gerade nicht verwendet werden`,
    message: other => `${other} ist weiterhin verbunden. Wählen Sie eines der Modelle aus, um weiter zu chatten.`,
    chooseModel: 'Modell auswählen'
  },
  connected: 'Verbunden',
  featuredPitch: 'Ein Abo, 300+ Frontier-Modelle – die empfohlene Art, Hermes zu nutzen',
  fireworksPitch: 'Direkte Model-API – Fireworks-gehostete Frontier-Modelle',
  localModelsTitle: 'Modelle lokal ausführen',
  localModelsPitch: 'Kein Konto nötig – laden Sie ein Modell herunter und führen Sie es auf diesem Rechner aus',
  openRouterPitch: 'Ein Key, hunderte Modelle – ein solider Standard',
  apiKeyOptions: {
    fireworks: {
      short: 'direkte Model-API',
      description: 'Direkter Zugriff auf Modelle, die von Fireworks AI gehostet werden.'
    },
    openrouter: {
      short: 'ein Key, viele Modelle',
      description: 'Hostet hunderte Modelle hinter einem einzigen Key. Guter Standard für neue Installationen.'
    },
    openai: {
      short: 'GPT-Klasse-Modelle',
      description: 'Direkter Zugriff auf OpenAI-Modelle.'
    },
    gemini: {
      short: 'Gemini-Modelle',
      description: 'Direkter Zugriff auf Google-Gemini-Modelle.'
    },
    xai: {
      short: 'Grok-Modelle',
      description: 'Direkter Zugriff auf xAI-Grok-Modelle.'
    },
    local: {
      short: 'selbst gehostet',
      description:
        'Verbinden Sie Hermes mit einem lokalen oder selbst gehosteten OpenAI-kompatiblen Endpunkt (vLLM, llama.cpp, Ollama usw.).'
    }
  },
  backToSignIn: 'Zurück zur Anmeldung',
  getKey: 'Einen Key holen',
  replaceCurrent: 'Aktuellen Wert ersetzen',
  pasteApiKey: 'API-Key einfügen',
  localApiKeyPlaceholder: 'API-Key (optional – nur falls Ihr Endpunkt einen benötigt)',
  localModelNamePlaceholder: 'Modellname (z. B. command-a-plus-05-2026)',
  couldNotSave: 'Anmeldedaten konnten nicht gespeichert werden.',
  connecting: 'Verbinden',
  update: 'Aktualisieren',
  flowSubtitles: {
    api_key: 'Mit einem API-Key verbinden',
    pkce: 'Öffnet Ihren Browser zur Anmeldung und fährt dann hier fort',
    device_code: 'Öffnet eine Verifizierungsseite in Ihrem Browser – Hermes verbindet sich automatisch',
    external: 'Melden Sie sich einmal in Ihrem Terminal an und kehren Sie dann zum Chatten zurück'
  },
  startingSignIn: provider => `Anmeldung für ${provider} wird gestartet...`,
  verifyingCode: provider => `Ihr Code wird mit ${provider} überprüft…`,
  connectedProvider: provider => `${provider} verbunden`,
  connectedPicking: provider => `${provider} verbunden. Standardmodell wird ausgewählt...`,
  signInFailed: 'Anmeldung fehlgeschlagen. Versuchen Sie es erneut.',
  signInExpired:
    'Die Anmeldung ist beim Warten auf die Autorisierung abgelaufen. Meist bedeutet das, dass die Anmeldeseite im geöffneten Tab hängen geblieben ist (serverseitiges Problem) – schließen Sie die Anmeldung dort ab und versuchen Sie es dann erneut. Wenn es weiterhin fehlschlägt, verwenden Sie stattdessen einen API-Key oder die CLI als Alternative.',
  signInDidNotFinish: provider =>
    `Die Anmeldung bei ${provider} wurde nicht abgeschlossen. Prüfen Sie Ihre Internetverbindung und versuchen Sie es erneut, oder wählen Sie einen anderen Anbieter.`,
  tryAgain: 'Erneut versuchen',
  useApiKeyInstead: 'API-Key verwenden',
  errorDetails: 'Details',
  pickDifferentProvider: 'Einen anderen Anbieter wählen',
  signInWith: provider => `Mit ${provider} anmelden`,
  openedBrowser: provider => `Wir haben ${provider} in Ihrem Browser geöffnet.`,
  authorizeThere: 'Autorisieren Sie Hermes dort.',
  copyAuthCode: 'Falls der Browser nicht automatisch hierher zurückkehrt, kopieren Sie den Autorisierungscode oder die vollständige Callback-URL aus der Adressleiste des Browsers und fügen Sie sie unten ein.',
  pasteAuthCode: 'Autorisierungscode oder Callback-URL einfügen',
  reopenAuthPage: 'Autorisierungsseite erneut öffnen',
  waitingAuthorize: 'Warten auf Ihre Autorisierung…',
  runOnMachine: machine => `Führen Sie ihn auf ${machine} aus, nicht auf diesem Computer.`,
  externalPending: provider =>
    `${provider} meldet sich über seine eigene CLI an. Führen Sie diesen Befehl in einem Terminal aus, kehren Sie dann zurück und wählen Sie „Ich habe mich angemeldet“:`,
  qwenOAuthDiscontinued:
    'Die Qwen-OAuth-Anmeldung wurde eingestellt. Führen Sie diesen Befehl in einem Terminal aus, wählen Sie einen Qwen-Anbieter mit API-Schlüssel, kehren Sie dann zurück und wählen Sie „Ich habe mich angemeldet“:',
  signedIn: 'Ich habe mich angemeldet',
  deviceCodeOpened: provider => `Wir haben ${provider} in Ihrem Browser geöffnet. Geben Sie dort diesen Code ein:`,
  reopenVerification: 'Verifikationsseite erneut öffnen',
  copy: 'Kopieren',
  defaultModel: 'Standardmodell',
  defaultReadyDesc: 'Du kannst dein Standardmodell jetzt oder jederzeit im Eingabefeld ändern.',
  defaultUnchangedDesc: 'Dein Standardmodell wurde nicht geändert. Neue Modelle sind im Modellwähler verfügbar.',
  freeTier: 'Free-Tier',
  pro: 'Pro',
  free: 'Kostenlos',
  price: (input, output) => `${input} rein / ${output} raus pro Mtok`,
  change: 'Ändern',
  startChatting: 'Loslegen',
  docs: provider => `${provider}-Doku`,
  cliSignIn: {
    intro: 'Ihr Browser öffnet die Anmeldeseite. Bestätigen Sie dort, den Rest erledigt Hermes.',
    runYourself: 'Lieber im Terminal? Befehl selbst ausführen',
    starting: 'Anmeldeseite wird geöffnet…',
    opened:
      'Die Anmeldeseite ist in Ihrem Browser geöffnet. Bestätigen Sie dort, dann geht es von selbst weiter. Zeigt die Seite stattdessen einen Code, fügen Sie ihn unten ein.',
    startButton: 'Anmeldeseite öffnen',
    rowSubtitle: 'Anmeldung im Browser',
    codeLabel: 'Code von der Anmeldeseite',
    codePlaceholder: 'Code einfügen',
    reopen: 'Anmeldeseite erneut öffnen',
    waiting: 'Warte auf den Abschluss im Browser…',
    accountAddedTitle: 'Konto hinzugefügt',
    signedInAgainTitle: 'Angemeldet',
    accountAdded: provider =>
      `Weiteres ${provider}-Konto hinzugefügt. Hermes wechselt zum nächsten Konto, wenn eines sein Planlimit erreicht.`,
    signedInAgain: provider => `${provider}-Konto erneut angemeldet.`,
    accountsTitle: 'Konten',
    accountsIntro: 'Hermes nutzt jeweils ein Konto und wechselt zum nächsten, wenn es sein Planlimit erreicht.',
    addAccount: provider => `Weiteres ${provider}-Konto hinzufügen`,
    stateActive: 'In Verwendung',
    stateReady: 'Bereit',
    stateSignedOut: 'Abgemeldet',
    stateRateLimited: time => `Planlimit erreicht · wieder ab ${time}`,
    signInAgain: 'Erneut anmelden',
    remove: label => `${label} entfernen`,
    removeDetail:
      'Hermes verwendet dieses Konto nicht mehr und vergisst seine Anmeldung auf diesem Computer. Das Konto selbst bleibt unverändert.'
  }
}
