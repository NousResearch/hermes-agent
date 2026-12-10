import type { VoiceLiveCopy } from './types_voice_live'

export const esVoiceLive: VoiceLiveCopy = {
  engineGemini: 'Gemini Live (full-duplex, delega en Hermes)',
  engineGeminiShort: 'Gemini Live',
  engineGeminiNeedsKey: 'Añade una clave API de Gemini en Herramientas y claves para usar Gemini Live',
  tapToResume: 'Toca para reanudar',
  tapToResumeHint: 'El sistema pausó el audio. Toca para reanudar el chat de voz.',
  interrupt: 'Interrumpir',
  speakerBargeIn: 'Permitir interrumpir con el altavoz',
  speakerBargeInHint:
    'Deja que tu voz interrumpa las respuestas mientras suena el altavoz. En móviles, usa auriculares para evitar el eco.',
  insecureContext:
    'El chat de voz en vivo necesita una página segura. Abre esta página por HTTPS (por ejemplo, Tailscale Serve: https://<device>.<tailnet>.ts.net) o a través de un túnel SSH a 127.0.0.1.',
  noAudioContext: 'Este navegador no puede reproducir audio en vivo (Web Audio no está disponible).',
  noMediaDevices: 'Este navegador no ofrece acceso al micrófono aquí.',
  wakePauseFailed: 'No se pudo liberar el micrófono de la palabra de activación. Inténtalo de nuevo.',
  sessionLost: 'Gemini Live perdió esta conversación de su lado. Toca Reintentar para empezar una nueva.',
  geminiKeyReady: 'Clave de Gemini encontrada. Gemini Live está listo.',
  geminiKeyMissing:
    'Todavía no hay clave API de Gemini. Gemini Live usa GEMINI_LIVE_API_KEY, GEMINI_API_KEY o GOOGLE_API_KEY; no necesitas una clave de OpenAI.',
  addGeminiKey: 'Añadir clave de Gemini',
  geminiEngineUnsupported: 'Este backend de Hermes todavía no ofrece Gemini Live. Actualiza Hermes para usarlo.'
}

/** The `settings.fieldLabels.voice` and `settings.fieldDescriptions.voice` overlay. */
export const esVoiceSettings = {
  fieldLabels: {
    maxRecordingSeconds: 'Duración máxima de grabación',
    autoTts: 'Leer respuestas en voz alta',
    voiceChatMode: 'Modo de chat de voz',
    gptLive: {
      voice: 'Voz de GPT-Live',
      instructions: 'Personalidad de GPT-Live'
    },
    geminiLive: {
      model: 'Modelo de Gemini Live',
      voice: 'Voz de Gemini Live',
      thinkingLevel: 'Nivel de razonamiento de Gemini Live',
      instructions: 'Personalidad de Gemini Live'
    }
  },
  fieldDescriptions: {
    autoTts: 'Lee automáticamente en voz alta las respuestas del asistente.',
    voiceChatMode:
      'chained: voz a texto → Hermes → texto a voz con los proveedores de abajo. gpt-live: un modelo de voz full-duplex de OpenAI (gpt-live-1) escucha y habla, y pasa cada solicitud real a Hermes; el modelo que hayas seleccionado responde con todas las herramientas. Requiere una clave API de OpenAI; la capa de voz cuesta 0,05 US$ por minuto. gemini-live: un modelo full-duplex de Google Gemini Live escucha y habla, y pasa cada solicitud real a Hermes de la misma forma. No necesita clave de OpenAI; añade una clave de Gemini en Herramientas y claves.',
    gptLive: {
      voice: 'Voz del modo GPT-Live. Se aceptan ID de voz personalizados.',
      instructions:
        'Frases adicionales para la personalidad de voz en vivo (tono, ritmo, idioma). Hermes mantiene su propio prompt de sistema.'
    },
    geminiLive: {
      model:
        'Modelo de Gemini Live. Se aceptan IDs de modelo personalizados. Solo gemini-4-live acepta un nivel de razonamiento distinto de auto (incluido minimal).',
      voice: 'Voz del modo Gemini Live. Se aceptan nombres de voz personalizados.',
      thinkingLevel:
        'Solo gemini-4-live acepta un nivel de razonamiento distinto de auto (incluido minimal); los demás modelos necesitan auto. En gemini-4-live, minimal responde más rápido; low, medium y high razonan en segundo plano.',
      instructions:
        'Frases adicionales para la personalidad de Gemini Live (tono, ritmo, idioma). Hermes mantiene su propio prompt de sistema.'
    }
  }
}
