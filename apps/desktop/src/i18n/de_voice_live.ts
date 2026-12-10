import type { VoiceLiveCopy } from './types_voice_live'

export const deVoiceLive: VoiceLiveCopy = {
  engineGemini: 'Gemini Live (Vollduplex, delegiert an Hermes)',
  engineGeminiShort: 'Gemini Live',
  engineGeminiNeedsKey: 'Füge in Tools & Schlüssel einen Gemini-API-Schlüssel hinzu, um Gemini Live zu nutzen',
  tapToResume: 'Zum Fortsetzen tippen',
  tapToResumeHint: 'Das System hat das Audio pausiert. Tippe, um den Sprachchat fortzusetzen.',
  interrupt: 'Unterbrechen',
  speakerBargeIn: 'Unterbrechen per Lautsprecher erlauben',
  speakerBargeInHint:
    'Lass deine Stimme Antworten unterbrechen, während der Lautsprecher spielt. Auf Handys Kopfhörer verwenden, um Echos zu vermeiden.',
  insecureContext:
    'Live-Sprache braucht eine sichere Seite. Öffne diese Seite über HTTPS (z. B. Tailscale Serve: https://<device>.<tailnet>.ts.net) oder über einen SSH-Tunnel zu 127.0.0.1.',
  noAudioContext: 'Dieser Browser kann kein Live-Audio abspielen (Web Audio ist nicht verfügbar).',
  noMediaDevices: 'Dieser Browser stellt hier kein Mikrofon bereit.',
  wakePauseFailed: 'Das Mikrofon konnte nicht vom Wake-Word freigegeben werden. Versuche es erneut.',
  sessionLost:
    'Gemini Live hat dieses Gespräch auf seiner Seite verloren. Tippe auf „Erneut versuchen“, um ein neues zu starten.',
  geminiKeyReady: 'Gemini-Schlüssel gefunden. Gemini Live ist bereit.',
  geminiKeyMissing:
    'Noch kein Gemini-API-Schlüssel. Gemini Live verwendet GEMINI_LIVE_API_KEY, GEMINI_API_KEY oder GOOGLE_API_KEY; ein OpenAI-Schlüssel wird nicht benötigt.',
  addGeminiKey: 'Gemini-Schlüssel hinzufügen',
  geminiEngineUnsupported: 'Dieses Hermes-Backend bietet Gemini Live noch nicht an. Aktualisiere Hermes, um es zu nutzen.'
}

/** The `settings.fieldLabels.voice` and `settings.fieldDescriptions.voice` overlay. */
export const deVoiceSettings = {
  fieldLabels: {
    maxRecordingSeconds: 'Maximale Aufnahmelänge',
    autoTts: 'Antworten vorlesen',
    voiceChatMode: 'Sprachchat-Modus',
    gptLive: {
      voice: 'GPT-Live-Stimme',
      instructions: 'GPT-Live-Persona'
    },
    geminiLive: {
      model: 'Gemini-Live-Modell',
      voice: 'Gemini-Live-Stimme',
      thinkingLevel: 'Gemini-Live-Denkstufe',
      instructions: 'Gemini-Live-Persona'
    }
  },
  fieldDescriptions: {
    autoTts: 'Assistentenantworten automatisch vorlesen.',
    voiceChatMode:
      'chained: Sprache zu Text → Hermes → Text zu Sprache mit den Anbietern unten. gpt-live: Ein Vollduplex-Sprachmodell von OpenAI (gpt-live-1) hört zu und spricht und übergibt jede echte Anfrage an Hermes – das von Ihnen gewählte Modell antwortet mit allen Tools. Erfordert einen OpenAI-API-Schlüssel; die Sprachschicht kostet 0,05 $ pro Minute. gemini-live: Ein Vollduplex-Sprachmodell von Google Gemini Live hört zu und spricht und übergibt jede echte Anfrage auf dieselbe Weise an Hermes. Kein OpenAI-Schlüssel nötig; fügen Sie unter Tools & Schlüssel einen Gemini-Schlüssel hinzu.',
    gptLive: {
      voice: 'Stimme für den GPT-Live-Modus. Eigene Stimm-IDs werden akzeptiert.',
      instructions:
        'Zusätzliche Sätze für die Live-Sprachpersona (Ton, Tempo, Sprache). Hermes behält seinen eigenen System-Prompt.'
    },
    geminiLive: {
      model:
        'Gemini-Live-Modell. Eigene Modell-IDs werden akzeptiert. Nur gemini-4-live akzeptiert eine andere Denkstufe als auto (einschließlich minimal).',
      voice: 'Stimme für den Gemini-Live-Modus. Eigene Stimmnamen werden akzeptiert.',
      thinkingLevel:
        'Nur gemini-4-live akzeptiert eine andere Denkstufe als auto (einschließlich minimal). Andere Modelle brauchen auto. Auf gemini-4-live antwortet minimal am schnellsten; low, medium und high denken im Hintergrund.',
      instructions:
        'Zusätzliche Sätze für die Live-Sprachpersona (Ton, Tempo, Sprache). Hermes behält seinen eigenen System-Prompt.'
    }
  }
}
