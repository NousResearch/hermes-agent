import type { VoiceLiveCopy } from './types_voice_live'

export const ruVoiceLive: VoiceLiveCopy = {
  engineGemini: 'Gemini Live (полный дуплекс, передаёт задачи Hermes)',
  engineGeminiShort: 'Gemini Live',
  engineGeminiNeedsKey: 'Чтобы использовать Gemini Live, добавьте ключ Gemini API в разделе «Инструменты и ключи»',
  tapToResume: 'Нажмите, чтобы продолжить',
  tapToResumeHint: 'Система приостановила звук. Нажмите, чтобы продолжить голосовой чат.',
  interrupt: 'Прервать',
  speakerBargeIn: 'Разрешить перебивать через динамик',
  speakerBargeInHint:
    'Голос сможет прерывать ответы, пока играет динамик. На телефонах используйте наушники, чтобы не было эха.',
  insecureContext:
    'Живому голосу нужна защищённая страница. Откройте эту страницу по HTTPS (например, Tailscale Serve: https://<device>.<tailnet>.ts.net) или через SSH-туннель к 127.0.0.1.',
  noAudioContext: 'Этот браузер не может воспроизводить живой звук (Web Audio недоступен).',
  noMediaDevices: 'Этот браузер здесь не предоставляет доступ к микрофону.',
  wakePauseFailed: 'Не удалось освободить микрофон от ключевого слова. Попробуйте снова.',
  sessionLost: 'Gemini Live потерял этот разговор на своей стороне. Нажмите «Попробовать снова», чтобы начать новый.',
  geminiKeyReady: 'Ключ Gemini найден. Gemini Live готов к работе.',
  geminiKeyMissing:
    'Ключа Gemini API пока нет. Gemini Live использует GEMINI_LIVE_API_KEY, GEMINI_API_KEY или GOOGLE_API_KEY; ключ OpenAI не нужен.',
  addGeminiKey: 'Добавить ключ Gemini',
  geminiEngineUnsupported: 'Этот бэкенд Hermes пока не предлагает Gemini Live. Обновите Hermes, чтобы им пользоваться.'
}

/** The `settings.fieldLabels.voice` and `settings.fieldDescriptions.voice` overlay. */
export const ruVoiceSettings = {
  fieldLabels: {
    maxRecordingSeconds: 'Макс. длительность записи',
    autoTts: 'Зачитывать ответы вслух',
    geminiLive: {
      model: 'Модель Gemini Live',
      voice: 'Голос Gemini Live',
      thinkingLevel: 'Уровень размышлений Gemini Live',
      instructions: 'Персона Gemini Live'
    }
  },
  fieldDescriptions: {
    autoTts: 'Автоматически зачитывать ответы ассистента.',
    geminiLive: {
      model:
        'Модель Gemini Live. Можно указать свой ID модели. Уровень размышлений, отличный от auto (включая minimal), принимает только gemini-4-live.',
      voice: 'Голос для режима Gemini Live. Можно указать собственное название голоса.',
      thinkingLevel:
        'Уровень размышлений, отличный от auto (включая minimal), принимает только gemini-4-live; остальным моделям нужен auto. На gemini-4-live minimal отвечает быстрее всего; low, medium и high размышляют в фоновом режиме.',
      instructions:
        'Дополнительные предложения для персоны голосового режима (тон, темп, язык). Собственный системный промпт Hermes сохраняется.'
    }
  }
}
