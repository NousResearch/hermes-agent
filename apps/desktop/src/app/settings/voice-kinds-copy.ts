import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/**
 * The two kinds of voice call, named the same on every surface that picks or reports one:
 * live voice (one realtime model, needs the user's own sign-in or key) and Voice Chat (the
 * agent answers, speech-to-text and text-to-speech carry it). Engine names stay brand names.
 */
const en = {
  autoOrder: 'Auto tries GPT-Live, Grok Voice, then Gemini Live. If none is ready, Voice Chat transcribes your speech and reads replies aloud. Live voices hand tasks to Hermes.',
  billingOrder: 'By default, if your sign-in can’t take the call, Hermes tries your API key, then Nous credits (GPT-Live only).',
  gptTerms: (nous: boolean) => `${nous ? 'Paid Nous sign-in (credits billed per second), ' : ''}ChatGPT sign-in or OpenAI API key ($0.05/min for voice)`,
  elevenTerms: 'ElevenLabs API key and plan credits ($0.08/min plus model tokens). Never used by Auto.',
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
  en,
  fr: {
    autoOrder: 'Auto essaie GPT-Live, Grok Voice puis Gemini Live. Sinon, Voice Chat transcrit vos paroles et lit les réponses. Les voix en direct confient les tâches à Hermes.',
    billingOrder: 'Par défaut, si votre compte ne peut pas prendre l’appel, Hermes essaie votre clé API puis vos crédits Nous (GPT-Live uniquement).',
    gptTerms: (nous) => `${nous ? 'Connexion Nous payante (crédits à la seconde), ' : ''}connexion ChatGPT ou clé API OpenAI (0,05 $/min pour la voix)`,
    elevenTerms: 'Clé API ElevenLabs et crédits du forfait (0,08 $/min plus les jetons du modèle). Jamais choisi en mode Auto.',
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
    autoOrder: 'Auto versucht GPT-Live, Grok Voice und dann Gemini Live. Sonst transkribiert Voice Chat das Gesprochene und liest Antworten vor. Live-Stimmen übergeben Aufgaben an Hermes.',
    billingOrder: 'Wenn die Anmeldung nicht ausreicht, versucht Hermes standardmäßig den API-Schlüssel, dann Nous-Guthaben (nur GPT-Live).',
    gptTerms: (nous) => `${nous ? 'Bezahlter Nous-Zugang (Guthaben pro Sekunde), ' : ''}ChatGPT-Anmeldung oder OpenAI-API-Schlüssel (0,05 $/Min. für Sprache)`,
    elevenTerms: 'ElevenLabs-API-Schlüssel und Tarifguthaben (0,08 $/Min. plus Modell-Tokens). Nie automatisch ausgewählt.',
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
    autoOrder: 'Auto prueba GPT-Live, Grok Voice y Gemini Live en ese orden. Si ninguno está listo, Voice Chat transcribe tu voz y lee las respuestas. Las voces en directo pasan las tareas a Hermes.',
    billingOrder: 'Si tu sesión no admite la llamada, Hermes prueba por defecto tu clave API y después tus créditos de Nous (solo GPT-Live).',
    gptTerms: (nous) => `${nous ? 'Cuenta de pago de Nous (créditos por segundo), ' : ''}sesión de ChatGPT o clave API de OpenAI (0,05 $/min de voz)`,
    elevenTerms: 'Clave API de ElevenLabs y créditos del plan (0,08 $/min más los tokens del modelo). Auto nunca lo elige.',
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
    autoOrder: '自動では GPT-Live、Grok Voice、Gemini Live の順に試し、使えない場合は Voice Chat が音声を文字に変換して返答を読み上げます。ライブ音声は作業を Hermes に引き継ぎます。',
    billingOrder: '通常、ログイン中のアカウントで通話できないときは API キー、次に Nous クレジット（GPT-Live のみ）を試します。',
    gptTerms: (nous) => `${nous ? '有料 Nous アカウントへのログイン（クレジットは秒単位）、' : ''}ChatGPT へのログイン、または OpenAI API キー（音声は毎分 $0.05）`,
    elevenTerms: 'ElevenLabs API キーとプランのクレジット（毎分 $0.08 とモデルトークン料金）。自動では選択されません。',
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
    autoOrder: '自动模式依次尝试 GPT-Live、Grok Voice 和 Gemini Live。若都不可用，Voice Chat 会转录语音并朗读回复。实时语音会把任务交给 Hermes。',
    billingOrder: '默认先用已登录的账号，无法通话时依次尝试你的 API 密钥和 Nous 额度（仅限 GPT-Live）。',
    gptTerms: (nous) => `${nous ? '登录 Nous 付费账号（额度按秒扣除）、' : ''}登录 ChatGPT 或使用 OpenAI API 密钥（语音每分钟 $0.05）`,
    elevenTerms: 'ElevenLabs API 密钥和套餐额度（每分钟 $0.08，另加模型令牌费用）。自动模式不会选择它。',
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
    autoOrder: '自動模式會依序嘗試 GPT-Live、Grok Voice 和 Gemini Live。若都無法使用，Voice Chat 會轉錄語音並朗讀回覆。即時語音會將任務交給 Hermes。',
    billingOrder: '預設先用已登入的帳號，無法通話時依序嘗試你的 API 金鑰和 Nous 額度（僅限 GPT-Live）。',
    gptTerms: (nous) => `${nous ? '登入 Nous 付費帳號（額度按秒扣除）、' : ''}登入 ChatGPT 或使用 OpenAI API 金鑰（語音每分鐘 $0.05）`,
    elevenTerms: 'ElevenLabs API 金鑰和方案額度（每分鐘 $0.08，另加模型權杖費用）。自動模式不會選用。',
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
    autoOrder: 'Автовыбор проверяет GPT-Live, Grok Voice и Gemini Live по очереди. Если они недоступны, Voice Chat распознаёт речь и читает ответы вслух. Голосовые модели передают задачи Hermes.',
    billingOrder: 'По умолчанию, если звонок через аккаунт не проходит, Hermes пробует ваш ключ API, затем кредиты Nous (только GPT-Live).',
    gptTerms: (nous) => `${nous ? 'Вход в платный аккаунт Nous (кредиты посекундно), ' : ''}вход через ChatGPT или ключ API OpenAI (0,05 $/мин за голос)`,
    elevenTerms: 'Ключ API ElevenLabs и кредиты тарифа (0,08 $/мин плюс токены модели). Не выбирается автоматически.',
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
    autoOrder: 'يجرّب الوضع التلقائي GPT-Live ثم Grok Voice ثم Gemini Live. إن لم يتوفر أي منها، يحوّل Voice Chat كلامك إلى نص ويقرأ الردود. تحيل الأصوات المباشرة المهام إلى Hermes.',
    billingOrder: 'افتراضيًا، إذا تعذّرت المكالمة بحسابك المسجّل، يجرّب Hermes مفتاح API ثم رصيد Nous (لـ GPT-Live فقط).',
    gptTerms: (nous) => `${nous ? 'حساب Nous مدفوع (الرصيد بالثانية) أو ' : ''}تسجيل الدخول إلى ChatGPT أو مفتاح OpenAI API ‏($0.05 للدقيقة للصوت)`,
    elevenTerms: 'مفتاح ElevenLabs API ورصيد الخطة ($0.08 للدقيقة إضافة إلى رموز النموذج). لا يختاره الوضع التلقائي.',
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
  },
  'pt-br': {
    autoOrder: 'O Auto tenta GPT-Live, Grok Voice e depois Gemini Live. Se nenhum estiver pronto, o Voice Chat transcreve a sua fala e lê as respostas em voz alta. As vozes ao vivo passam as tarefas para o Hermes.',
    billingOrder: 'Por padrão, se o seu login não puder atender à chamada, o Hermes tenta a sua chave de API e depois os créditos Nous (apenas GPT-Live).',
    gptTerms: (nous: boolean) => `${nous ? 'Login pago no Nous (créditos cobrados por segundo), ' : ''}login do ChatGPT ou chave de API da OpenAI ($0,05/min para voz)`,
    elevenTerms: 'Chave de API da ElevenLabs e créditos do plano ($0,08/min mais tokens do modelo). Nunca usado pelo Auto.',
    autoOption: 'Auto: ao vivo quando pronto',
    chatOption: 'Voice Chat (não ao vivo)',
    callLive: engine => `O botão de chamada inicia a voz ao vivo com ${engine}.`,
    callChat: 'O botão de chamada inicia o Voice Chat (não ao vivo).',
    callNotReady: engine => `O botão de chamada está definido como ${engine}, que ainda não está pronto, então as chamadas usam o Voice Chat.`,
    howToLive:
      'A voz ao vivo ainda não está configurada. Para deixar as chamadas ao vivo, faça login em uma conta Nous com acesso pago (o GPT-Live roda nela) ou prepare um dos motores abaixo.',
    ready: 'Pronto',
    readyNous: 'Pronto: conectado à Nous',
    notReady: 'Não configurado',
    needsSignInOrKey: (account, vendor) => `Precisa de login em ${account} ou de uma chave de API ${vendor}`,
    needsNousOrSignInOrKey: (account, vendor) => `Precisa de login na Nous, login em ${account} ou de uma chave de API ${vendor}`,
    needsKey: vendor => `Precisa de uma chave de API ${vendor}`,
    menuLive: engine => `As chamadas usam voz ao vivo (${engine})`,
    menuChat: 'As chamadas usam o Voice Chat (não ao vivo)',
    menuLiveHint: 'A voz ao vivo precisa de uma conta Nous com acesso pago, login no ChatGPT ou uma chave OpenAI, xAI ou Gemini'
  }
} satisfies Record<BundledLocale, VoiceKindsCopy>

export const voiceKindsCopy = redesignCopy('voiceKinds', copy)

export function useVoiceKindsCopy(): VoiceKindsCopy {
  const { locale } = useI18n()

  return voiceKindsCopy(locale)
}
