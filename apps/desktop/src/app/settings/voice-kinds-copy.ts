import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/**
 * The two kinds of voice call, named the same on every surface that picks or reports one:
 * live voice (one realtime model, needs the user's own sign-in or key) and Voice Chat (the
 * agent answers, speech-to-text and text-to-speech carry it). Engine names stay brand names.
 */
const en = {
  autoOption: 'Auto: live when ready',
  chatOption: 'Voice Chat (not live)',
  callLive: (engine: string) => `The call button starts live voice with ${engine}.`,
  callChat: 'The call button starts Voice Chat (not live).',
  callNotReady: (engine: string) => `The call button is set to ${engine}, which is not ready yet, so calls use Voice Chat.`,
  howToLive:
    'No live voice is set up yet. To make calls live, sign in to a Nous account with paid access (GPT-Live runs on it), or get one of the engines below ready.',
  ready: 'Ready',
  readyNous: 'Ready: signed in to Nous',
  notReady: 'Not set up',
  needsSignInOrKey: (account: string, vendor: string) => `Needs: ${account} sign-in or ${vendor} API key`,
  needsNousOrSignInOrKey: (account: string, vendor: string) => `Needs: Nous sign-in, ${account} sign-in or ${vendor} API key`,
  needsKey: (vendor: string) => `Needs: ${vendor} API key`,
  menuLive: (engine: string) => `Calls use live voice (${engine})`,
  menuChat: 'Calls use Voice Chat (not live)',
  menuLiveHint: 'Live voice needs a Nous account with paid access, a ChatGPT sign-in, or an OpenAI, xAI or Gemini key'
}

type VoiceKindsCopy = typeof en

const copy = {
  cs: {
    autoOption: 'Automaticky: živý hlas, jakmile je připraven',
    chatOption: 'Hlasový chat (ne živý hlas)',
    callLive: (engine: string) => `Tlačítko volání spustí živý hlas přes ${engine}.`,
    callChat: 'Tlačítko volání spustí hlasový chat (ne živý hlas).',
    callNotReady: (engine: string) =>
      `Tlačítko volání je nastaveno na ${engine}, což zatím není připraveno, proto volání použijí hlasový chat.`,
    howToLive:
      'Živý hlas zatím není nastaven. Chcete-li volat živě, připravte jeden z motorů níže. Předplatné Nous pokrývá hlasový chat, ne živý hlas.',
    ready: 'Připraveno',
    readyNous: 'Připraveno: přihlášeni k Nous',
    notReady: 'Není nastaveno',
    needsSignInOrKey: (account: string, vendor: string) => `Vyžaduje přihlášení k ${account} nebo klíč API ${vendor}`,
    needsNousOrSignInOrKey: (account: string, vendor: string) =>
      `Potřebuje: přihlášení Nous, přihlášení ${account} nebo API klíč ${vendor}`,
    needsKey: (vendor: string) => `Vyžaduje klíč API: ${vendor}`,
    menuLive: (engine: string) => `Volání použijí živý hlas (${engine})`,
    menuChat: 'Volání použijí hlasový chat (ne živý hlas)',
    menuLiveHint: 'Živý hlas vyžaduje přihlášení k ChatGPT nebo klíč API OpenAI, xAI či Gemini'
  },
  en,
  fr: {
    autoOption: 'Auto : direct si prêt',
    chatOption: 'Voice Chat (pas en direct)',
    callLive: engine => `Le bouton d’appel lance la voix en direct avec ${engine}.`,
    callChat: 'Le bouton d’appel lance Voice Chat (pas en direct).',
    callNotReady: engine => `Le bouton d’appel est réglé sur ${engine}, qui n’est pas encore prêt : les appels utilisent donc Voice Chat.`,
    howToLive:
      'Aucune voix en direct n’est encore configurée. Pour des appels en direct, connectez-vous à un compte Nous avec accès payant (GPT-Live l’utilise), ou préparez l’un des moteurs ci-dessous.',
    ready: 'Prêt',
    readyNous: 'Prêt : connecté à Nous',
    notReady: 'Pas configuré',
    needsSignInOrKey: (account, vendor) => `Nécessite une connexion ${account} ou une clé API ${vendor}`,
    needsNousOrSignInOrKey: (account, vendor) => `Nécessite une connexion Nous, une connexion ${account} ou une clé API ${vendor}`,
    needsKey: vendor => `Nécessite une clé API ${vendor}`,
    menuLive: engine => `Les appels utilisent la voix en direct (${engine})`,
    menuChat: 'Les appels utilisent Voice Chat (pas en direct)',
    menuLiveHint: 'La voix en direct nécessite un compte Nous avec accès payant, une connexion ChatGPT ou une clé OpenAI, xAI ou Gemini'
  },
  de: {
    autoOption: 'Auto: live, wenn bereit',
    chatOption: 'Voice Chat (nicht live)',
    callLive: engine => `Der Anruf-Button startet die Live-Stimme mit ${engine}.`,
    callChat: 'Der Anruf-Button startet Voice Chat (nicht live).',
    callNotReady: engine => `Der Anruf-Button ist auf ${engine} gestellt, das noch nicht bereit ist, daher nutzen Anrufe Voice Chat.`,
    howToLive:
      'Noch keine Live-Stimme eingerichtet. Für Live-Anrufe melde dich bei einem Nous-Konto mit bezahltem Zugang an (GPT-Live läuft darüber) oder mach eine der Engines unten bereit.',
    ready: 'Bereit',
    readyNous: 'Bereit: bei Nous angemeldet',
    notReady: 'Nicht eingerichtet',
    needsSignInOrKey: (account, vendor) => `Braucht eine ${account}-Anmeldung oder einen ${vendor}-API-Schlüssel`,
    needsNousOrSignInOrKey: (account, vendor) => `Braucht eine Nous-Anmeldung, eine ${account}-Anmeldung oder einen ${vendor}-API-Schlüssel`,
    needsKey: vendor => `Braucht einen ${vendor}-API-Schlüssel`,
    menuLive: engine => `Anrufe nutzen die Live-Stimme (${engine})`,
    menuChat: 'Anrufe nutzen Voice Chat (nicht live)',
    menuLiveHint: 'Die Live-Stimme braucht ein Nous-Konto mit bezahltem Zugang, eine ChatGPT-Anmeldung oder einen OpenAI-, xAI- oder Gemini-Schlüssel'
  },
  es: {
    autoOption: 'Auto: en vivo si está lista',
    chatOption: 'Voice Chat (no en vivo)',
    callLive: engine => `El botón de llamada inicia la voz en vivo con ${engine}.`,
    callChat: 'El botón de llamada inicia Voice Chat (no en vivo).',
    callNotReady: engine => `El botón de llamada está configurado en ${engine}, que aún no está listo, así que las llamadas usan Voice Chat.`,
    howToLive:
      'Aún no hay ninguna voz en vivo configurada. Para llamadas en vivo, inicia sesión en una cuenta de Nous con acceso de pago (GPT-Live la usa), o prepara uno de los motores de abajo.',
    ready: 'Listo',
    readyNous: 'Listo: sesión iniciada en Nous',
    notReady: 'Sin configurar',
    needsSignInOrKey: (account, vendor) => `Necesita iniciar sesión con ${account} o una clave API de ${vendor}`,
    needsNousOrSignInOrKey: (account, vendor) => `Necesita iniciar sesión en Nous, iniciar sesión con ${account} o una clave API de ${vendor}`,
    needsKey: vendor => `Necesita una clave API de ${vendor}`,
    menuLive: engine => `Las llamadas usan voz en vivo (${engine})`,
    menuChat: 'Las llamadas usan Voice Chat (no en vivo)',
    menuLiveHint: 'La voz en vivo necesita una cuenta de Nous con acceso de pago, iniciar sesión con ChatGPT o una clave de OpenAI, xAI o Gemini'
  },
  ja: {
    autoOption: '自動：準備できたらライブ',
    chatOption: 'Voice Chat（ライブではない）',
    callLive: engine => `通話ボタンは ${engine} のライブ音声を開始します。`,
    callChat: '通話ボタンは Voice Chat（ライブではない）を開始します。',
    callNotReady: engine => `通話ボタンは ${engine} に設定されていますが、まだ準備ができていないため、通話は Voice Chat を使います。`,
    howToLive:
      'ライブ音声はまだ設定されていません。ライブ通話にするには、有料アクセスのある Nous アカウントにサインインする（GPT-Live がそれで動作します）か、下のエンジンのどれかを準備してください。',
    ready: '準備完了',
    readyNous: '準備完了: Nous にサインイン済み',
    notReady: '未設定',
    needsSignInOrKey: (account, vendor) => `${account} へのサインインまたは ${vendor} API キーが必要です`,
    needsNousOrSignInOrKey: (account, vendor) => `Nous へのサインイン、${account} へのサインイン、または ${vendor} API キーが必要です`,
    needsKey: vendor => `${vendor} API キーが必要です`,
    menuLive: engine => `通話はライブ音声を使用（${engine}）`,
    menuChat: '通話は Voice Chat を使用（ライブではない）',
    menuLiveHint: 'ライブ音声には、有料アクセスのある Nous アカウント、ChatGPT へのサインイン、または OpenAI・xAI・Gemini のキーが必要です'
  },
  zh: {
    autoOption: '自动：就绪时实时',
    chatOption: 'Voice Chat（非实时）',
    callLive: engine => `通话按钮将用 ${engine} 开始实时语音。`,
    callChat: '通话按钮将开始 Voice Chat（非实时）。',
    callNotReady: engine => `通话按钮设为 ${engine}，但它还没有准备好，所以通话使用 Voice Chat。`,
    howToLive:
      '还没有设置实时语音。要进行实时通话，请登录有付费权限的 Nous 账户（GPT-Live 可使用它），或让下方任一引擎就绪。',
    ready: '已就绪',
    readyNous: '已就绪：已登录 Nous',
    notReady: '未设置',
    needsSignInOrKey: (account, vendor) => `需要登录 ${account} 或 ${vendor} API 密钥`,
    needsNousOrSignInOrKey: (account, vendor) => `需要登录 Nous、登录 ${account} 或 ${vendor} API 密钥`,
    needsKey: vendor => `需要 ${vendor} API 密钥`,
    menuLive: engine => `通话使用实时语音（${engine}）`,
    menuChat: '通话使用 Voice Chat（非实时）',
    menuLiveHint: '实时语音需要有付费权限的 Nous 账户、登录 ChatGPT，或 OpenAI、xAI、Gemini 密钥'
  },
  'zh-hant': {
    autoOption: '自動：就緒時即時',
    chatOption: 'Voice Chat（非即時）',
    callLive: engine => `通話按鈕會用 ${engine} 開始即時語音。`,
    callChat: '通話按鈕會開始 Voice Chat（非即時）。',
    callNotReady: engine => `通話按鈕設為 ${engine}，但它還沒有準備好，所以通話使用 Voice Chat。`,
    howToLive:
      '還沒有設定即時語音。要進行即時通話，請登入有付費權限的 Nous 帳戶（GPT-Live 可使用它），或讓下方任一引擎就緒。',
    ready: '已就緒',
    readyNous: '已就緒：已登入 Nous',
    notReady: '未設定',
    needsSignInOrKey: (account, vendor) => `需要登入 ${account} 或 ${vendor} API 金鑰`,
    needsNousOrSignInOrKey: (account, vendor) => `需要登入 Nous、登入 ${account} 或 ${vendor} API 金鑰`,
    needsKey: vendor => `需要 ${vendor} API 金鑰`,
    menuLive: engine => `通話使用即時語音（${engine}）`,
    menuChat: '通話使用 Voice Chat（非即時）',
    menuLiveHint: '即時語音需要有付費權限的 Nous 帳戶、登入 ChatGPT，或 OpenAI、xAI、Gemini 金鑰'
  },
  ru: {
    autoOption: 'Авто: живой, когда готов',
    chatOption: 'Voice Chat (не в реальном времени)',
    callLive: engine => `Кнопка звонка запускает живой голос с ${engine}.`,
    callChat: 'Кнопка звонка запускает Voice Chat (не в реальном времени).',
    callNotReady: engine => `Кнопка звонка настроена на ${engine}, но он ещё не готов, поэтому звонки используют Voice Chat.`,
    howToLive:
      'Живой голос пока не настроен. Чтобы звонки шли вживую, войдите в аккаунт Nous с платным доступом (GPT-Live работает через него) или подготовьте один из движков ниже.',
    ready: 'Готово',
    readyNous: 'Готово: вход в Nous выполнен',
    notReady: 'Не настроено',
    needsSignInOrKey: (account, vendor) => `Нужен вход через ${account} или API-ключ ${vendor}`,
    needsNousOrSignInOrKey: (account, vendor) => `Нужен вход в Nous, вход через ${account} или API-ключ ${vendor}`,
    needsKey: vendor => `Нужен API-ключ ${vendor}`,
    menuLive: engine => `Звонки используют живой голос (${engine})`,
    menuChat: 'Звонки используют Voice Chat (не в реальном времени)',
    menuLiveHint: 'Для живого голоса нужен аккаунт Nous с платным доступом, вход через ChatGPT или ключ OpenAI, xAI или Gemini'
  },
  ar: {
    autoOption: 'تلقائي: مباشر عند الجاهزية',
    chatOption: 'Voice Chat (غير مباشر)',
    callLive: engine => `يبدأ زر الاتصال الصوت المباشر مع ${engine}.`,
    callChat: 'يبدأ زر الاتصال Voice Chat (غير مباشر).',
    callNotReady: engine => `زر الاتصال مضبوط على ${engine}، وهو غير جاهز بعد، لذا تستخدم المكالمات Voice Chat.`,
    howToLive:
      'لم يُعدّ أي صوت مباشر بعد. لتصبح المكالمات مباشرة، سجّل الدخول إلى حساب Nous بوصول مدفوع (يعمل GPT-Live عبره)، أو جهّز أحد المحركات أدناه.',
    ready: 'جاهز',
    readyNous: 'جاهز: تم تسجيل الدخول إلى Nous',
    notReady: 'غير مُعد',
    needsSignInOrKey: (account, vendor) => `يحتاج إلى تسجيل الدخول باستخدام ${account} أو مفتاح API من ${vendor}`,
    needsNousOrSignInOrKey: (account, vendor) => `يحتاج إلى تسجيل الدخول إلى Nous، أو تسجيل الدخول باستخدام ${account}، أو مفتاح API من ${vendor}`,
    needsKey: vendor => `يحتاج إلى مفتاح API من ${vendor}`,
    menuLive: engine => `تستخدم المكالمات الصوت المباشر (${engine})`,
    menuChat: 'تستخدم المكالمات Voice Chat (غير مباشر)',
    menuLiveHint: 'يحتاج الصوت المباشر إلى حساب Nous بوصول مدفوع، أو تسجيل الدخول باستخدام ChatGPT، أو مفتاح OpenAI أو xAI أو Gemini'
  }
} satisfies Record<BundledLocale, VoiceKindsCopy>

export const voiceKindsCopy = redesignCopy('voiceKinds', copy)

export function useVoiceKindsCopy(): VoiceKindsCopy {
  const { locale } = useI18n()

  return voiceKindsCopy(locale)
}
