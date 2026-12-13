import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/**
 * The two kinds of voice call, named the same on every surface that picks or reports one:
 * live voice (one realtime model, needs the user's own sign-in or key) and Voice Chat (the
 * agent answers, speech-to-text and text-to-speech carry it). Engine names stay brand names.
 */
const pl: VoiceKindsCopy = {
  autoOption: 'Auto: na żywo, gdy gotowe',
  chatOption: 'Voice Chat (nie na żywo)',
  callLive: (engine: string) => `Przycisk połączenia uruchamia głos na żywo z ${engine}.`,
  callChat: 'Przycisk połączenia uruchamia Voice Chat (nie na żywo).',
  callNotReady: (engine: string) =>
    `Przycisk połączenia jest ustawiony na ${engine}, który nie jest jeszcze gotowy, więc połączenia korzystają z Voice Chat.`,
  howToLive:
    'Głos na żywo nie jest jeszcze skonfigurowany. Aby połączenia były na żywo, przygotuj jeden z poniższych silników. Twoja subskrypcja Nous obejmuje Voice Chat, ale nie głos na żywo.',
  ready: 'Gotowe',
  notReady: 'Nieskonfigurowane',
  needsSignInOrKey: (account: string, vendor: string) => `Wymaga: zalogowania do ${account} lub klucza API ${vendor}`,
  needsKey: (vendor: string) => `Wymaga: klucz API ${vendor}`,
  menuLive: (engine: string) => `Połączenia używają głosu na żywo (${engine})`,
  menuChat: 'Połączenia używają Voice Chat (nie na żywo)',
  menuLiveHint: 'Głos na żywo wymaga zalogowania do ChatGPT lub klucza OpenAI, xAI albo Gemini'
}

const en = {
  autoOption: 'Auto: live when ready',
  chatOption: 'Voice Chat (not live)',
  callLive: (engine: string) => `The call button starts live voice with ${engine}.`,
  callChat: 'The call button starts Voice Chat (not live).',
  callNotReady: (engine: string) =>
    `The call button is set to ${engine}, which is not ready yet, so calls use Voice Chat.`,
  howToLive:
    'No live voice is set up yet. To make calls live, get one of the engines below ready. Your Nous subscription covers Voice Chat, not live voice.',
  ready: 'Ready',
  notReady: 'Not set up',
  needsSignInOrKey: (account: string, vendor: string) => `Needs: ${account} sign-in or ${vendor} API key`,
  needsKey: (vendor: string) => `Needs: ${vendor} API key`,
  menuLive: (engine: string) => `Calls use live voice (${engine})`,
  menuChat: 'Calls use Voice Chat (not live)',
  menuLiveHint: 'Live voice needs a ChatGPT sign-in or an OpenAI, xAI or Gemini key'
}

type VoiceKindsCopy = typeof en

const copy = {
  en,
  fr: {
    autoOption: 'Auto : direct si prêt',
    chatOption: 'Voice Chat (pas en direct)',
    callLive: engine => `Le bouton d’appel lance la voix en direct avec ${engine}.`,
    callChat: 'Le bouton d’appel lance Voice Chat (pas en direct).',
    callNotReady: engine =>
      `Le bouton d’appel est réglé sur ${engine}, qui n’est pas encore prêt : les appels utilisent donc Voice Chat.`,
    howToLive:
      'Aucune voix en direct n’est encore configurée. Pour des appels en direct, préparez l’un des moteurs ci-dessous. Votre abonnement Nous couvre Voice Chat, pas la voix en direct.',
    ready: 'Prêt',
    notReady: 'Pas configuré',
    needsSignInOrKey: (account, vendor) => `Nécessite une connexion ${account} ou une clé API ${vendor}`,
    needsKey: vendor => `Nécessite une clé API ${vendor}`,
    menuLive: engine => `Les appels utilisent la voix en direct (${engine})`,
    menuChat: 'Les appels utilisent Voice Chat (pas en direct)',
    menuLiveHint: 'La voix en direct nécessite une connexion ChatGPT ou une clé OpenAI, xAI ou Gemini'
  },
  de: {
    autoOption: 'Auto: live, wenn bereit',
    chatOption: 'Voice Chat (nicht live)',
    callLive: engine => `Der Anruf-Button startet die Live-Stimme mit ${engine}.`,
    callChat: 'Der Anruf-Button startet Voice Chat (nicht live).',
    callNotReady: engine =>
      `Der Anruf-Button ist auf ${engine} gestellt, das noch nicht bereit ist, daher nutzen Anrufe Voice Chat.`,
    howToLive:
      'Noch keine Live-Stimme eingerichtet. Für Live-Anrufe mach eine der Engines unten bereit. Dein Nous-Abo deckt Voice Chat ab, nicht die Live-Stimme.',
    ready: 'Bereit',
    notReady: 'Nicht eingerichtet',
    needsSignInOrKey: (account, vendor) => `Braucht eine ${account}-Anmeldung oder einen ${vendor}-API-Schlüssel`,
    needsKey: vendor => `Braucht einen ${vendor}-API-Schlüssel`,
    menuLive: engine => `Anrufe nutzen die Live-Stimme (${engine})`,
    menuChat: 'Anrufe nutzen Voice Chat (nicht live)',
    menuLiveHint: 'Die Live-Stimme braucht eine ChatGPT-Anmeldung oder einen OpenAI-, xAI- oder Gemini-Schlüssel'
  },
  es: {
    autoOption: 'Auto: en vivo si está lista',
    chatOption: 'Voice Chat (no en vivo)',
    callLive: engine => `El botón de llamada inicia la voz en vivo con ${engine}.`,
    callChat: 'El botón de llamada inicia Voice Chat (no en vivo).',
    callNotReady: engine =>
      `El botón de llamada está configurado en ${engine}, que aún no está listo, así que las llamadas usan Voice Chat.`,
    howToLive:
      'Aún no hay ninguna voz en vivo configurada. Para llamadas en vivo, prepara uno de los motores de abajo. Tu suscripción de Nous cubre Voice Chat, no la voz en vivo.',
    ready: 'Listo',
    notReady: 'Sin configurar',
    needsSignInOrKey: (account, vendor) => `Necesita iniciar sesión con ${account} o una clave API de ${vendor}`,
    needsKey: vendor => `Necesita una clave API de ${vendor}`,
    menuLive: engine => `Las llamadas usan voz en vivo (${engine})`,
    menuChat: 'Las llamadas usan Voice Chat (no en vivo)',
    menuLiveHint: 'La voz en vivo necesita iniciar sesión con ChatGPT o una clave de OpenAI, xAI o Gemini'
  },
  ja: {
    autoOption: '自動：準備できたらライブ',
    chatOption: 'Voice Chat（ライブではない）',
    callLive: engine => `通話ボタンは ${engine} のライブ音声を開始します。`,
    callChat: '通話ボタンは Voice Chat（ライブではない）を開始します。',
    callNotReady: engine =>
      `通話ボタンは ${engine} に設定されていますが、まだ準備ができていないため、通話は Voice Chat を使います。`,
    howToLive:
      'ライブ音声はまだ設定されていません。ライブ通話にするには、下のエンジンのどれかを準備してください。Nous のサブスクリプションは Voice Chat に対応し、ライブ音声には対応していません。',
    ready: '準備完了',
    notReady: '未設定',
    needsSignInOrKey: (account, vendor) => `${account} へのサインインまたは ${vendor} API キーが必要です`,
    needsKey: vendor => `${vendor} API キーが必要です`,
    menuLive: engine => `通話はライブ音声を使用（${engine}）`,
    menuChat: '通話は Voice Chat を使用（ライブではない）',
    menuLiveHint: 'ライブ音声には ChatGPT へのサインイン、または OpenAI・xAI・Gemini のキーが必要です'
  },
  zh: {
    autoOption: '自动：就绪时实时',
    chatOption: 'Voice Chat（非实时）',
    callLive: engine => `通话按钮将用 ${engine} 开始实时语音。`,
    callChat: '通话按钮将开始 Voice Chat（非实时）。',
    callNotReady: engine => `通话按钮设为 ${engine}，但它还没有准备好，所以通话使用 Voice Chat。`,
    howToLive:
      '还没有设置实时语音。要进行实时通话，请让下方任一引擎就绪。你的 Nous 订阅包含 Voice Chat，不包含实时语音。',
    ready: '已就绪',
    notReady: '未设置',
    needsSignInOrKey: (account, vendor) => `需要登录 ${account} 或 ${vendor} API 密钥`,
    needsKey: vendor => `需要 ${vendor} API 密钥`,
    menuLive: engine => `通话使用实时语音（${engine}）`,
    menuChat: '通话使用 Voice Chat（非实时）',
    menuLiveHint: '实时语音需要登录 ChatGPT，或 OpenAI、xAI、Gemini 密钥'
  },
  'zh-hant': {
    autoOption: '自動：就緒時即時',
    chatOption: 'Voice Chat（非即時）',
    callLive: engine => `通話按鈕會用 ${engine} 開始即時語音。`,
    callChat: '通話按鈕會開始 Voice Chat（非即時）。',
    callNotReady: engine => `通話按鈕設為 ${engine}，但它還沒有準備好，所以通話使用 Voice Chat。`,
    howToLive:
      '還沒有設定即時語音。要進行即時通話，請讓下方任一引擎就緒。你的 Nous 訂閱包含 Voice Chat，不包含即時語音。',
    ready: '已就緒',
    notReady: '未設定',
    needsSignInOrKey: (account, vendor) => `需要登入 ${account} 或 ${vendor} API 金鑰`,
    needsKey: vendor => `需要 ${vendor} API 金鑰`,
    menuLive: engine => `通話使用即時語音（${engine}）`,
    menuChat: '通話使用 Voice Chat（非即時）',
    menuLiveHint: '即時語音需要登入 ChatGPT，或 OpenAI、xAI、Gemini 金鑰'
  },
  ru: {
    autoOption: 'Авто: живой, когда готов',
    chatOption: 'Voice Chat (не в реальном времени)',
    callLive: engine => `Кнопка звонка запускает живой голос с ${engine}.`,
    callChat: 'Кнопка звонка запускает Voice Chat (не в реальном времени).',
    callNotReady: engine =>
      `Кнопка звонка настроена на ${engine}, но он ещё не готов, поэтому звонки используют Voice Chat.`,
    howToLive:
      'Живой голос пока не настроен. Чтобы звонки шли вживую, подготовьте один из движков ниже. Подписка Nous включает Voice Chat, но не живой голос.',
    ready: 'Готово',
    notReady: 'Не настроено',
    needsSignInOrKey: (account, vendor) => `Нужен вход через ${account} или API-ключ ${vendor}`,
    needsKey: vendor => `Нужен API-ключ ${vendor}`,
    menuLive: engine => `Звонки используют живой голос (${engine})`,
    menuChat: 'Звонки используют Voice Chat (не в реальном времени)',
    menuLiveHint: 'Для живого голоса нужен вход через ChatGPT или ключ OpenAI, xAI или Gemini'
  },
  ar: {
    autoOption: 'تلقائي: مباشر عند الجاهزية',
    chatOption: 'Voice Chat (غير مباشر)',
    callLive: engine => `يبدأ زر الاتصال الصوت المباشر مع ${engine}.`,
    callChat: 'يبدأ زر الاتصال Voice Chat (غير مباشر).',
    callNotReady: engine => `زر الاتصال مضبوط على ${engine}، وهو غير جاهز بعد، لذا تستخدم المكالمات Voice Chat.`,
    howToLive:
      'لم يُعدّ أي صوت مباشر بعد. لتصبح المكالمات مباشرة، جهّز أحد المحركات أدناه. يشمل اشتراك Nous خدمة Voice Chat وليس الصوت المباشر.',
    ready: 'جاهز',
    notReady: 'غير مُعد',
    needsSignInOrKey: (account, vendor) => `يحتاج إلى تسجيل الدخول باستخدام ${account} أو مفتاح API من ${vendor}`,
    needsKey: vendor => `يحتاج إلى مفتاح API من ${vendor}`,
    menuLive: engine => `تستخدم المكالمات الصوت المباشر (${engine})`,
    menuChat: 'تستخدم المكالمات Voice Chat (غير مباشر)',
    menuLiveHint: 'يحتاج الصوت المباشر إلى تسجيل الدخول باستخدام ChatGPT أو مفتاح OpenAI أو xAI أو Gemini'
  },
  pl
} satisfies Record<BundledLocale, VoiceKindsCopy>

export const voiceKindsCopy = redesignCopy('voiceKinds', copy)

export function useVoiceKindsCopy(): VoiceKindsCopy {
  const { locale } = useI18n()

  return voiceKindsCopy(locale)
}
