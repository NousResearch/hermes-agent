import type { VoiceLiveCopy } from './types_voice_live'

export const frVoiceLive: VoiceLiveCopy = {
  engineGemini: 'Gemini Live (duplex intégral, délègue à Hermes)',
  engineGeminiShort: 'Gemini Live',
  engineGeminiNeedsKey: 'Ajoutez une clé API Gemini dans Outils et clés pour utiliser Gemini Live',
  tapToResume: 'Touchez pour reprendre',
  tapToResumeHint: 'Le système a mis l’audio en pause. Touchez pour reprendre la conversation vocale.',
  interrupt: 'Interrompre',
  speakerBargeIn: 'Autoriser l’interruption par haut-parleur',
  speakerBargeInHint:
    'Laisse votre voix interrompre les réponses pendant la lecture sur haut-parleur. Sur téléphone, utilisez des écouteurs pour éviter l’écho.',
  insecureContext:
    'La conversation vocale en direct nécessite une page sécurisée. Ouvrez cette page en HTTPS (par exemple Tailscale Serve : https://<device>.<tailnet>.ts.net) ou via un tunnel SSH vers 127.0.0.1.',
  noAudioContext: 'Ce navigateur ne peut pas lire l’audio en direct (Web Audio est indisponible).',
  noMediaDevices: 'Ce navigateur n’expose pas de micro ici.',
  wakePauseFailed: 'Impossible de libérer le micro de la commande vocale. Réessayez.',
  sessionLost: 'Gemini Live a perdu cette conversation de son côté. Appuyez sur Réessayer pour en démarrer une nouvelle.',
  geminiKeyReady: 'Clé Gemini trouvée. Gemini Live est prêt.',
  geminiKeyMissing:
    'Aucune clé API Gemini pour l’instant. Gemini Live utilise GEMINI_LIVE_API_KEY, GEMINI_API_KEY ou GOOGLE_API_KEY ; aucune clé OpenAI n’est nécessaire.',
  addGeminiKey: 'Ajouter une clé Gemini',
  geminiEngineUnsupported: 'Ce backend Hermes ne propose pas encore Gemini Live. Mettez Hermes à jour pour l’utiliser.'
}

/** The `settings.fieldLabels.voice` and `settings.fieldDescriptions.voice` overlay. */
export const frVoiceSettings = {
  fieldLabels: {
    maxRecordingSeconds: "Durée maximale d'enregistrement",
    autoTts: 'Lire les réponses à haute voix',
    voiceChatMode: 'Mode de conversation vocale',
    gptLive: {
      voice: 'Voix GPT-Live',
      instructions: 'Personnalité GPT-Live'
    },
    geminiLive: {
      model: 'Modèle Gemini Live',
      voice: 'Voix Gemini Live',
      thinkingLevel: 'Niveau de réflexion Gemini Live',
      instructions: 'Personnalité Gemini Live'
    }
  },
  fieldDescriptions: {
    autoTts: "Lit automatiquement les réponses de l'assistant à voix haute.",
    voiceChatMode:
      'chained : reconnaissance vocale → Hermes → synthèse vocale avec les fournisseurs ci-dessous. gpt-live : un modèle vocal OpenAI full-duplex (gpt-live-1) écoute et parle, et confie chaque vraie demande à Hermes — le modèle que vous avez sélectionné répond avec l’ensemble des outils. Nécessite une clé API OpenAI ; la couche vocale est facturée 0,05 $ par minute. gemini-live : un modèle vocal Google Gemini Live full-duplex écoute et parle, et confie chaque vraie demande à Hermes de la même façon. Aucune clé OpenAI n’est nécessaire ; ajoutez une clé Gemini dans Outils et clés.',
    gptLive: {
      voice: 'Voix du mode GPT-Live. Les identifiants de voix personnalisés sont acceptés.',
      instructions:
        'Phrases supplémentaires pour la personnalité vocale en direct (ton, rythme, langue). Hermes conserve son propre prompt système.'
    },
    geminiLive: {
      model:
        'Modèle Gemini Live. Les identifiants de modèle personnalisés sont acceptés. Seul gemini-4-live accepte un niveau de réflexion autre que auto (y compris minimal).',
      voice: 'Voix du mode Gemini Live. Les noms de voix personnalisés sont acceptés.',
      thinkingLevel:
        'Seul gemini-4-live accepte un niveau de réflexion autre que auto (y compris minimal) ; les autres modèles doivent utiliser auto. Sur gemini-4-live, minimal répond le plus vite ; low, medium et high réfléchissent en arrière-plan.',
      instructions:
        'Phrases supplémentaires pour la personnalité Gemini Live (ton, rythme, langue). Hermes conserve son propre prompt système.'
    }
  }
}
