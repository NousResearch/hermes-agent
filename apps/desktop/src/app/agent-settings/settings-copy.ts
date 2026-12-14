import { useI18n } from '@/i18n'
import { BUNDLED_LOCALES } from '@/i18n/catalog'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

import type { AgentSettingsSection } from './settings-routes'

export interface EditorCopy {
  general: string
  access: string
  runtime: string
  limits: string
  browser: string
  providers: string
  safety: string
  invalid: string
  soulDescription: string
  characters: string
  voiceModeDescription: string
  voiceGroups: Record<'conversation' | 'listening' | 'speaking', string>
  voiceAdvancedDescription: string
  sttNotReady: (provider: string) => string
  sttAutomatic: (provider: string) => string
  sttAutomaticNone: string
  sttAutomaticOff: string
  sttNotInPlan: string
  sttNothingReady: string
  sttOrApiKey: string
  sttNotEntitled: string
  sttViewPlans: string
  descriptions: Record<Exclude<AgentSettingsSection, 'tools-advanced'>, string>
}

const copy = {
  en: {
    general: 'General',
    access: 'Access',
    runtime: 'Runtime',
    limits: 'Runtime & Limits',
    browser: 'Browser & Logins',
    providers: 'Providers & Keys',
    safety: 'Safety & Approvals',
    invalid: 'This setting is not part of this agent. Choose a section below.',
    soulDescription: 'Plain text or Markdown. Changes apply to new chats.',
    characters: 'Characters',
    voiceGroups: { conversation: 'Conversation', listening: 'Listening', speaking: 'Speaking' },
    voiceAdvancedDescription: 'Recording, transcription, and provider options',
    sttNotReady: provider =>
      `${provider} isn’t ready for this agent yet. Voice input fails until you finish the setup below.`,
    sttAutomatic: provider => `Automatic: ${provider}`,
    sttAutomaticNone: 'Automatic: nothing ready',
    sttAutomaticOff: 'Automatic (speech-to-text is off)',
    sttNotInPlan: 'Not in your plan',
    sttNothingReady:
      'No speech-to-text provider can run for this agent yet. Voice input fails until one is set up: Local Whisper below, or pick another provider.',
    sttOrApiKey: 'Or use an API key instead:',
    sttNotEntitled: 'Your Nous plan doesn’t include speech-to-text. Change your plan, or pick another provider.',
    sttViewPlans: 'View plans',
    voiceModeDescription:
      'There are two kinds of voice call. Live voice (GPT-Live, Grok Voice, Gemini Live) talks with you in real time and hands real tasks to the agent; it needs a ChatGPT or xAI sign-in, or an API key from OpenAI, xAI or Gemini (an OpenAI API key bills $0.05 per minute for the voice layer). Voice Chat (not live) hears you, lets the agent answer, then reads the reply aloud, using the speech-to-text and text-to-speech settings below.',
    descriptions: {
      general: 'Name, color, and where this agent runs.',
      instructions: 'The system prompt and persona for this agent. Every new chat starts from it.',
      model: 'Which models this agent uses, and what happens when one fails.',
      chat: 'How this agent talks to you and handles what you send it.',
      memory: 'What this agent remembers between chats, and how it handles long ones.',
      voice: 'How this agent listens and talks back.',
      tools: 'Turn off any tools this agent shouldn’t use.',
      skills: 'Choose the skills this agent can use.',
      plugins: 'The plugins installed for this agent.',
      messaging: 'Channels where you can talk to this agent outside Hermes.',
      schedules: 'Tasks this agent runs on a schedule, and where it sends the results.',
      safety: 'When this agent asks first, and what it can see and reach.',
      browser: 'Saved logins this agent can use, and how its browser behaves.',
      providers: 'Accounts and keys this agent uses to reach models.',
      workspace: 'Where this agent works and how its code runs.',
      limits: 'Where this agent’s commands run, and how far a run can go.'
    }
  },
  fr: {
    general: 'Général',
    access: 'Accès',
    runtime: 'Exécution',
    limits: 'Exécution et limites',
    browser: 'Navigateur et connexions',
    providers: 'Fournisseurs et clés',
    safety: 'Sécurité et approbations',
    invalid: 'Ce réglage ne fait pas partie de cet agent. Choisissez une section ci-dessous.',
    soulDescription: 'Texte brut ou Markdown. Les modifications s’appliquent aux nouvelles discussions.',
    characters: 'Caractères',
    voiceGroups: { conversation: 'Conversation', listening: 'Écoute', speaking: 'Parole' },
    voiceAdvancedDescription: 'Enregistrement, transcription et options des fournisseurs',
    sttNotReady: provider =>
      `${provider} n’est pas encore prêt pour cet agent. La saisie vocale échoue tant que la configuration ci-dessous n’est pas terminée.`,
    sttAutomatic: provider => `Automatique : ${provider}`,
    sttAutomaticNone: 'Automatique : rien de prêt',
    sttAutomaticOff: 'Automatique (reconnaissance vocale désactivée)',
    sttNotInPlan: 'Hors de votre forfait',
    sttNothingReady:
      'Aucun fournisseur de reconnaissance vocale ne peut fonctionner pour cet agent. La saisie vocale échoue tant qu’aucun n’est configuré : Local Whisper ci-dessous, ou choisissez un autre fournisseur.',
    sttOrApiKey: 'Ou utilisez plutôt une clé API :',
    sttNotEntitled:
      'Votre forfait Nous n’inclut pas la reconnaissance vocale. Changez de forfait ou choisissez un autre fournisseur.',
    sttViewPlans: 'Voir les forfaits',
    voiceModeDescription:
      'Il existe deux types d’appel vocal. La voix en direct (GPT-Live, Grok Voice, Gemini Live) vous parle en temps réel et confie les vraies tâches à l’agent ; elle nécessite une connexion ChatGPT ou xAI, ou une clé API OpenAI, xAI ou Gemini (une clé OpenAI facture la couche vocale 0,05 $ par minute). Voice Chat (pas en direct) vous écoute, laisse l’agent répondre, puis lit la réponse à voix haute, avec les réglages de reconnaissance et de synthèse vocales ci-dessous.',
    descriptions: {
      general: 'Le nom, la couleur et l’emplacement d’exécution de cet agent.',
      instructions:
        'Les instructions système et la personnalité de cet agent. Chaque nouvelle discussion commence avec elles.',
      model: 'Les modèles utilisés par cet agent et les solutions de secours en cas d’échec.',
      chat: 'Comment cet agent vous répond et traite ce que vous lui envoyez.',
      memory: 'Ce que cet agent retient entre les discussions et comment il gère les longues conversations.',
      voice: 'Comment cet agent écoute et répond à voix haute.',
      tools: 'Désactivez les outils que cet agent ne doit pas utiliser.',
      skills: 'Choisissez les compétences que cet agent peut utiliser.',
      plugins: 'Les extensions installées pour cet agent.',
      messaging: 'Les canaux où vous pouvez parler à cet agent en dehors de Hermes.',
      schedules: 'Les tâches planifiées de cet agent et la destination de leurs résultats.',
      safety: 'Quand cet agent demande votre accord et ce à quoi il peut accéder.',
      browser: 'Les connexions enregistrées utilisables par cet agent et le comportement de son navigateur.',
      providers: 'Les comptes et les clés utilisés par cet agent pour accéder aux modèles.',
      workspace: 'Où cet agent travaille et comment son code s’exécute.',
      limits: 'Où les commandes de cet agent s’exécutent et les limites de chaque exécution.'
    }
  },
  de: {
    general: 'Allgemein',
    access: 'Zugriff',
    runtime: 'Laufzeit',
    limits: 'Laufzeit & Limits',
    browser: 'Browser & Anmeldungen',
    providers: 'Anbieter & Schlüssel',
    safety: 'Sicherheit & Freigaben',
    invalid: 'Diese Einstellung gehört nicht zu diesem Agenten. Wähle unten einen Bereich.',
    soulDescription: 'Klartext oder Markdown. Änderungen gelten für neue Chats.',
    characters: 'Zeichen',
    voiceGroups: { conversation: 'Gespräch', listening: 'Zuhören', speaking: 'Sprechen' },
    voiceAdvancedDescription: 'Aufnahme, Transkription und Anbieteroptionen',
    sttNotReady: provider =>
      `${provider} ist für diesen Agenten noch nicht bereit. Spracheingabe schlägt fehl, bis Sie die Einrichtung unten abschließen.`,
    sttAutomatic: provider => `Automatisch: ${provider}`,
    sttAutomaticNone: 'Automatisch: nichts bereit',
    sttAutomaticOff: 'Automatisch (Spracherkennung ist aus)',
    sttNotInPlan: 'Nicht in Ihrem Tarif',
    sttNothingReady:
      'Für diesen Agenten kann noch kein Speech-to-Text-Anbieter laufen. Spracheingabe schlägt fehl, bis einer eingerichtet ist: Local Whisper unten oder ein anderer Anbieter.',
    sttOrApiKey: 'Oder stattdessen einen API-Schlüssel verwenden:',
    sttNotEntitled:
      'Ihr Nous-Tarif enthält kein Speech-to-Text. Wechseln Sie den Tarif oder wählen Sie einen anderen Anbieter.',
    sttViewPlans: 'Tarife ansehen',
    voiceModeDescription:
      'Es gibt zwei Arten von Sprachanrufen. Die Live-Stimme (GPT-Live, Grok Voice, Gemini Live) spricht in Echtzeit mit dir und übergibt echte Aufgaben an den Agenten; sie braucht eine ChatGPT- oder xAI-Anmeldung oder einen OpenAI-, xAI- oder Gemini-API-Schlüssel (ein OpenAI-Schlüssel kostet 0,05 $ pro Minute für die Sprachebene). Voice Chat (nicht live) hört dir zu, lässt den Agenten antworten und liest die Antwort vor, mit den Einstellungen für Spracherkennung und Sprachausgabe unten.',
    descriptions: {
      general: 'Name, Farbe und Ausführungsort dieses Agenten.',
      instructions: 'Systemanweisungen und Persönlichkeit dieses Agenten. Jeder neue Chat beginnt damit.',
      model: 'Welche Modelle dieser Agent verwendet und was passiert, wenn eines ausfällt.',
      chat: 'Wie dieser Agent antwortet und mit deinen Nachrichten umgeht.',
      memory: 'Was sich dieser Agent zwischen Chats merkt und wie er lange Gespräche verarbeitet.',
      voice: 'Wie dieser Agent zuhört und spricht.',
      tools: 'Deaktiviere Werkzeuge, die dieser Agent nicht verwenden soll.',
      skills: 'Wähle die Fähigkeiten, die dieser Agent verwenden darf.',
      plugins: 'Die für diesen Agenten installierten Plugins.',
      messaging: 'Kanäle, über die du außerhalb von Hermes mit diesem Agenten sprechen kannst.',
      schedules: 'Geplante Aufgaben dieses Agenten und die Ziele für ihre Ergebnisse.',
      safety: 'Wann dieser Agent zuerst nachfragt und worauf er zugreifen kann.',
      browser: 'Gespeicherte Anmeldungen für diesen Agenten und das Verhalten seines Browsers.',
      providers: 'Konten und Schlüssel, mit denen dieser Agent auf Modelle zugreift.',
      workspace: 'Wo dieser Agent arbeitet und wie sein Code ausgeführt wird.',
      limits: 'Wo die Befehle dieses Agenten laufen und wie weit ein Lauf gehen darf.'
    }
  },
  es: {
    general: 'General',
    access: 'Acceso',
    runtime: 'Ejecución',
    limits: 'Ejecución y límites',
    browser: 'Navegador e inicios de sesión',
    providers: 'Proveedores y claves',
    safety: 'Seguridad y aprobaciones',
    invalid: 'Este ajuste no pertenece a este agente. Elige una sección a continuación.',
    soulDescription: 'Texto sin formato o Markdown. Los cambios se aplican a los chats nuevos.',
    characters: 'Caracteres',
    voiceGroups: { conversation: 'Conversación', listening: 'Escucha', speaking: 'Habla' },
    voiceAdvancedDescription: 'Grabación, transcripción y opciones del proveedor',
    sttNotReady: provider =>
      `${provider} aún no está listo para este agente. La entrada de voz falla hasta que completes la configuración de abajo.`,
    sttAutomatic: provider => `Automático: ${provider}`,
    sttAutomaticNone: 'Automático: nada listo',
    sttAutomaticOff: 'Automático (voz a texto desactivado)',
    sttNotInPlan: 'No incluido en tu plan',
    sttNothingReady:
      'Ningún proveedor de voz a texto puede funcionar para este agente todavía. La entrada de voz falla hasta que configures uno: Local Whisper abajo, o elige otro proveedor.',
    sttOrApiKey: 'O usa una clave de API en su lugar:',
    sttNotEntitled: 'Tu plan de Nous no incluye voz a texto. Cambia de plan o elige otro proveedor.',
    sttViewPlans: 'Ver planes',
    voiceModeDescription:
      'Hay dos tipos de llamada de voz. La voz en vivo (GPT-Live, Grok Voice, Gemini Live) habla contigo en tiempo real y pasa las tareas reales al agente; necesita iniciar sesión con ChatGPT o xAI, o una clave API de OpenAI, xAI o Gemini (una clave de OpenAI cobra 0,05 $ por minuto por la capa de voz). Voice Chat (no en vivo) te escucha, deja que el agente responda y luego lee la respuesta en voz alta, con los ajustes de voz a texto y texto a voz de abajo.',
    descriptions: {
      general: 'El nombre, el color y dónde se ejecuta este agente.',
      instructions:
        'Las instrucciones del sistema y la personalidad de este agente. Cada chat nuevo comienza con ellas.',
      model: 'Qué modelos usa este agente y qué ocurre cuando uno falla.',
      chat: 'Cómo te responde este agente y procesa lo que le envías.',
      memory: 'Qué recuerda este agente entre chats y cómo gestiona las conversaciones largas.',
      voice: 'Cómo escucha y habla este agente.',
      tools: 'Desactiva las herramientas que este agente no deba usar.',
      skills: 'Elige las habilidades que puede usar este agente.',
      plugins: 'Los complementos instalados para este agente.',
      messaging: 'Canales donde puedes hablar con este agente fuera de Hermes.',
      schedules: 'Las tareas programadas de este agente y dónde envía los resultados.',
      safety: 'Cuándo pide permiso este agente y a qué puede acceder.',
      browser: 'Los inicios de sesión guardados que puede usar este agente y cómo se comporta su navegador.',
      providers: 'Las cuentas y las claves que usa este agente para acceder a los modelos.',
      workspace: 'Dónde trabaja este agente y cómo se ejecuta su código.',
      limits: 'Dónde se ejecutan los comandos de este agente y hasta dónde puede llegar cada ejecución.'
    }
  },
  ja: {
    general: '一般',
    access: 'アクセス',
    runtime: '実行環境',
    limits: '実行環境と制限',
    browser: 'ブラウザーとログイン',
    providers: 'プロバイダーとキー',
    safety: '安全性と承認',
    invalid: 'この設定はこのエージェントの設定ではありません。下のセクションを選択してください。',
    soulDescription: 'プレーンテキストまたはMarkdown。変更は新しいチャットに適用されます。',
    characters: '文字数',
    voiceGroups: { conversation: '会話', listening: '聞き取り', speaking: '読み上げ' },
    voiceAdvancedDescription: '録音、文字起こし、プロバイダーの設定',
    sttNotReady: provider =>
      `${provider} はこのエージェントでまだ使えません。下の設定を完了するまで音声入力は失敗します。`,
    sttAutomatic: provider => `自動: ${provider}`,
    sttAutomaticNone: '自動: 利用可能なものなし',
    sttAutomaticOff: '自動（音声入力はオフ）',
    sttNotInPlan: 'プランに含まれていません',
    sttNothingReady:
      'このエージェントで動作する音声認識プロバイダーがまだありません。設定するまで音声入力は失敗します。下の Local Whisper を設定するか、別のプロバイダーを選んでください。',
    sttOrApiKey: 'または API キーを使う:',
    sttNotEntitled:
      'ご利用の Nous プランには音声認識が含まれていません。プランを変更するか、別のプロバイダーを選んでください。',
    sttViewPlans: 'プランを見る',
    voiceModeDescription:
      '音声通話には2種類あります。ライブ音声（GPT-Live、Grok Voice、Gemini Live）はリアルタイムで会話し、実際の作業はエージェントに渡します。ChatGPT または xAI へのサインイン、または OpenAI・xAI・Gemini の API キーが必要です（OpenAI キーでは音声レイヤーが1分あたり $0.05 課金されます）。Voice Chat（ライブではない）はあなたの声を聞き、エージェントが答え、その返答を読み上げます。下の音声認識と読み上げの設定を使います。',
    descriptions: {
      general: 'このエージェントの名前、色、実行場所。',
      instructions: 'このエージェントのシステムプロンプトとペルソナ。新しいチャットは毎回これを基に始まります。',
      model: 'このエージェントが使用するモデルと、失敗した場合の動作。',
      chat: 'このエージェントの応答方法と、送信した内容の扱い方。',
      memory: 'チャット間で記憶する内容と、長い会話の扱い方。',
      voice: 'このエージェントの音声入力と応答の方法。',
      tools: 'このエージェントに使わせたくないツールを無効にします。',
      skills: 'このエージェントが使用できるスキルを選びます。',
      plugins: 'このエージェントにインストールされているプラグインです。',
      messaging: 'Hermesの外でこのエージェントと会話できるチャンネル。',
      schedules: 'このエージェントの定期実行タスクと、結果の送信先。',
      safety: 'このエージェントが事前に確認する条件と、アクセスできる範囲。',
      browser: 'このエージェントが利用できる保存済みログインと、ブラウザーの動作。',
      providers: 'モデルへのアクセスに使用するアカウントとキー。',
      workspace: 'このエージェントの作業場所と、コードの実行方法。',
      limits: 'このエージェントのコマンドの実行場所と、実行の制限。'
    }
  },
  zh: {
    general: '常规',
    access: '访问',
    runtime: '运行环境',
    limits: '运行环境与限制',
    browser: '浏览器与登录',
    providers: '提供商与密钥',
    safety: '安全与审批',
    invalid: '此设置不属于此智能体。请选择下方的设置分区。',
    soulDescription: '纯文本或 Markdown。更改会应用于新对话。',
    characters: '字符数',
    voiceGroups: { conversation: '对话', listening: '聆听', speaking: '朗读' },
    voiceAdvancedDescription: '录音、转录和提供商选项',
    sttNotReady: provider => `${provider} 尚未为此智能体就绪。完成下方设置前，语音输入会失败。`,
    sttAutomatic: provider => `自动：${provider}`,
    sttAutomaticNone: '自动：没有可用的',
    sttAutomaticOff: '自动（语音转文字已关闭）',
    sttNotInPlan: '不在你的套餐内',
    sttNothingReady:
      '此智能体还没有可运行的语音转文字提供商。设置好之前语音输入会失败：设置下方的 Local Whisper，或选择其他提供商。',
    sttOrApiKey: '或改用 API 密钥：',
    sttNotEntitled: '你的 Nous 套餐不包含语音转文字。请更换套餐，或选择其他提供商。',
    sttViewPlans: '查看套餐',
    voiceModeDescription:
      '语音通话有两种。实时语音（GPT-Live、Grok Voice、Gemini Live）与你实时对话，并把实际任务交给智能体；它需要登录 ChatGPT 或 xAI，或 OpenAI、xAI、Gemini API 密钥（使用 OpenAI 密钥时语音层按每分钟 $0.05 计费）。Voice Chat（非实时）听你说话，让智能体回答，再朗读回复，使用下方的语音转文字和文字转语音设置。',
    descriptions: {
      general: '此智能体的名称、颜色和运行位置。',
      instructions: '此智能体的系统提示词与角色设定。每次新对话都会以此为基础。',
      model: '此智能体使用的模型，以及模型失败时的处理方式。',
      chat: '此智能体如何回复你，以及如何处理你发送的内容。',
      memory: '此智能体在对话之间记住什么，以及如何处理长对话。',
      voice: '此智能体如何聆听并用语音回复。',
      tools: '关闭此智能体不应使用的工具。',
      skills: '选择此智能体可以使用的技能。',
      plugins: '为此智能体安装的插件。',
      messaging: '在 Hermes 之外与此智能体交流的渠道。',
      schedules: '此智能体定时运行的任务，以及结果的发送位置。',
      safety: '此智能体何时先征求同意，以及可以访问的范围。',
      browser: '此智能体可用的已保存登录信息，以及浏览器的行为。',
      providers: '此智能体访问模型时使用的账户和密钥。',
      workspace: '此智能体的工作位置，以及代码的运行方式。',
      limits: '此智能体命令的运行位置，以及每次运行的限制。'
    }
  },
  'zh-hant': {
    general: '一般',
    access: '存取',
    runtime: '執行環境',
    limits: '執行環境與限制',
    browser: '瀏覽器與登入',
    providers: '供應商與金鑰',
    safety: '安全與核准',
    invalid: '此設定不屬於此智慧體。請選擇下方的設定區段。',
    soulDescription: '純文字或 Markdown。變更會套用於新對話。',
    characters: '字元數',
    voiceGroups: { conversation: '對話', listening: '聆聽', speaking: '朗讀' },
    voiceAdvancedDescription: '錄音、轉錄和供應商選項',
    sttNotReady: provider => `${provider} 尚未為此智慧體就緒。完成下方設定前，語音輸入會失敗。`,
    sttAutomatic: provider => `自動：${provider}`,
    sttAutomaticNone: '自動：沒有可用的',
    sttAutomaticOff: '自動（語音轉文字已關閉）',
    sttNotInPlan: '不在你的方案內',
    sttNothingReady:
      '此智慧體還沒有可執行的語音轉文字供應商。設定好之前語音輸入會失敗：設定下方的 Local Whisper，或選擇其他供應商。',
    sttOrApiKey: '或改用 API 金鑰：',
    sttNotEntitled: '你的 Nous 方案不包含語音轉文字。請更換方案，或選擇其他供應商。',
    sttViewPlans: '查看方案',
    voiceModeDescription:
      '語音通話有兩種。即時語音（GPT-Live、Grok Voice、Gemini Live）與你即時對話，並把實際任務交給智慧體；它需要登入 ChatGPT 或 xAI，或 OpenAI、xAI、Gemini API 金鑰（使用 OpenAI 金鑰時語音層按每分鐘 $0.05 計費）。Voice Chat（非即時）聽你說話，讓智慧體回答，再朗讀回覆，使用下方的語音轉文字和文字轉語音設定。',
    descriptions: {
      general: '此智慧體的名稱、顏色與執行位置。',
      instructions: '此智慧體的系統提示詞與角色設定。每次新對話都會以此為基礎。',
      model: '此智慧體使用的模型，以及模型失敗時的處理方式。',
      chat: '此智慧體如何回覆你，以及如何處理你傳送的內容。',
      memory: '此智慧體在對話之間記住什麼，以及如何處理長對話。',
      voice: '此智慧體如何聆聽並以語音回覆。',
      tools: '關閉此智慧體不應使用的工具。',
      skills: '選擇此智慧體可以使用的技能。',
      plugins: '為此智慧體安裝的外掛。',
      messaging: '在 Hermes 之外與此智慧體交流的管道。',
      schedules: '此智慧體定時執行的工作，以及結果的傳送位置。',
      safety: '此智慧體何時先徵求同意，以及可以存取的範圍。',
      browser: '此智慧體可用的已儲存登入資訊，以及瀏覽器的行為。',
      providers: '此智慧體存取模型時使用的帳戶與金鑰。',
      workspace: '此智慧體的工作位置，以及程式碼的執行方式。',
      limits: '此智慧體命令的執行位置，以及每次執行的限制。'
    }
  },
  ru: {
    general: 'Общие',
    access: 'Доступ',
    runtime: 'Среда выполнения',
    limits: 'Среда выполнения и ограничения',
    browser: 'Браузер и вход',
    providers: 'Провайдеры и ключи',
    safety: 'Безопасность и разрешения',
    invalid: 'Эта настройка не относится к этому агенту. Выберите раздел ниже.',
    soulDescription: 'Обычный текст или Markdown. Изменения применяются к новым чатам.',
    characters: 'Символы',
    voiceGroups: { conversation: 'Разговор', listening: 'Распознавание', speaking: 'Озвучивание' },
    voiceAdvancedDescription: 'Запись, распознавание речи и настройки провайдера',
    sttNotReady: provider =>
      `${provider} ещё не готов для этого агента. Голосовой ввод не работает, пока вы не завершите настройку ниже.`,
    sttAutomatic: provider => `Автоматически: ${provider}`,
    sttAutomaticNone: 'Автоматически: ничего не готово',
    sttAutomaticOff: 'Автоматически (распознавание речи выключено)',
    sttNotInPlan: 'Не входит в ваш тариф',
    sttNothingReady:
      'Для этого агента пока не может работать ни один провайдер распознавания речи. Голосовой ввод не работает, пока вы его не настроите: Local Whisper ниже или другой провайдер.',
    sttOrApiKey: 'Или используйте API-ключ:',
    sttNotEntitled: 'Ваш тариф Nous не включает распознавание речи. Смените тариф или выберите другого провайдера.',
    sttViewPlans: 'Посмотреть тарифы',
    voiceModeDescription:
      'Есть два вида голосовых звонков. Живой голос (GPT-Live, Grok Voice, Gemini Live) говорит с вами в реальном времени и передаёт настоящие задачи агенту; ему нужен вход через ChatGPT или xAI либо API-ключ OpenAI, xAI или Gemini (с ключом OpenAI голосовой слой стоит $0,05 в минуту). Voice Chat (не в реальном времени) слушает вас, даёт агенту ответить и зачитывает ответ вслух, используя настройки распознавания и синтеза речи ниже.',
    descriptions: {
      general: 'Имя, цвет и место запуска этого агента.',
      instructions: 'Системные инструкции и роль этого агента. Каждый новый чат начинается с них.',
      model: 'Какие модели использует агент и что происходит при сбое одной из них.',
      chat: 'Как этот агент отвечает и обрабатывает ваши сообщения.',
      memory: 'Что этот агент запоминает между чатами и как обрабатывает длинные разговоры.',
      voice: 'Как этот агент слушает и отвечает голосом.',
      tools: 'Отключите инструменты, которые этот агент не должен использовать.',
      skills: 'Выберите навыки, доступные этому агенту.',
      plugins: 'Плагины, установленные для этого агента.',
      messaging: 'Каналы для общения с этим агентом за пределами Hermes.',
      schedules: 'Задачи этого агента по расписанию и места отправки результатов.',
      safety: 'Когда этот агент сначала спрашивает разрешение и к чему имеет доступ.',
      browser: 'Сохранённые входы, доступные этому агенту, и поведение его браузера.',
      providers: 'Учётные записи и ключи для доступа этого агента к моделям.',
      workspace: 'Где работает этот агент и как выполняется его код.',
      limits: 'Где выполняются команды этого агента и каковы пределы каждого запуска.'
    }
  },
  ar: {
    general: 'عام',
    access: 'الوصول',
    runtime: 'بيئة التشغيل',
    limits: 'بيئة التشغيل والحدود',
    browser: 'المتصفح وتسجيل الدخول',
    providers: 'المزوّدون والمفاتيح',
    safety: 'الأمان والموافقات',
    invalid: 'هذا الإعداد ليس جزءًا من هذا الوكيل. اختر قسمًا أدناه.',
    soulDescription: 'نص عادي أو Markdown. تُطبّق التغييرات على المحادثات الجديدة.',
    characters: 'عدد الأحرف',
    voiceGroups: { conversation: 'المحادثة', listening: 'الاستماع', speaking: 'التحدث' },
    voiceAdvancedDescription: 'خيارات التسجيل والتفريغ ومزود الخدمة',
    sttNotReady: provider => `${provider} ليس جاهزًا لهذا الوكيل بعد. سيفشل الإدخال الصوتي حتى تُكمل الإعداد أدناه.`,
    sttAutomatic: provider => `تلقائي: ${provider}`,
    sttAutomaticNone: 'تلقائي: لا شيء جاهز',
    sttAutomaticOff: 'تلقائي (تحويل الكلام إلى نص متوقف)',
    sttNotInPlan: 'غير مشمول في خطتك',
    sttNothingReady:
      'لا يوجد بعد مزود لتحويل الكلام إلى نص يمكنه العمل لهذا الوكيل. سيفشل الإدخال الصوتي حتى تُعدّ واحدًا: Local Whisper أدناه، أو اختر مزودًا آخر.',
    sttOrApiKey: 'أو استخدم مفتاح API بدلاً من ذلك:',
    sttNotEntitled: 'خطة Nous الخاصة بك لا تتضمن تحويل الكلام إلى نص. غيّر خطتك أو اختر مزودًا آخر.',
    sttViewPlans: 'عرض الخطط',
    voiceModeDescription:
      'هناك نوعان من المكالمات الصوتية. الصوت المباشر (GPT-Live وGrok Voice وGemini Live) يتحدث معك في الوقت الفعلي ويسلّم المهام الحقيقية إلى الوكيل؛ ويحتاج إلى تسجيل الدخول باستخدام ChatGPT أو xAI، أو مفتاح API من OpenAI أو xAI أو Gemini (مفتاح OpenAI يُحتسب 0.05 دولار في الدقيقة لطبقة الصوت). أما Voice Chat (غير مباشر) فيسمعك ويترك الوكيل يجيب ثم يقرأ الرد بصوت عالٍ، مستخدمًا إعدادات تحويل الكلام إلى نص والنص إلى كلام أدناه.',
    descriptions: {
      general: 'اسم هذا الوكيل ولونه ومكان تشغيله.',
      instructions: 'تعليمات النظام وشخصية هذا الوكيل. تبدأ كل محادثة جديدة بها.',
      model: 'النماذج التي يستخدمها هذا الوكيل وما يحدث عند فشل أحدها.',
      chat: 'كيف يرد هذا الوكيل عليك ويتعامل مع ما ترسله.',
      memory: 'ما يتذكره هذا الوكيل بين المحادثات وكيف يتعامل مع المحادثات الطويلة.',
      voice: 'كيف يستمع هذا الوكيل ويرد صوتيًا.',
      tools: 'عطّل الأدوات التي لا ينبغي لهذا الوكيل استخدامها.',
      skills: 'اختر المهارات التي يمكن لهذا الوكيل استخدامها.',
      plugins: 'الإضافات المثبتة لهذا الوكيل.',
      messaging: 'القنوات التي يمكنك التحدث فيها مع هذا الوكيل خارج Hermes.',
      schedules: 'المهام المجدولة لهذا الوكيل والأماكن التي يرسل إليها النتائج.',
      safety: 'متى يطلب هذا الوكيل الإذن أولًا وما يمكنه الوصول إليه.',
      browser: 'تسجيلات الدخول المحفوظة المتاحة لهذا الوكيل وكيف يعمل متصفحه.',
      providers: 'الحسابات والمفاتيح التي يستخدمها هذا الوكيل للوصول إلى النماذج.',
      workspace: 'مكان عمل هذا الوكيل وكيفية تشغيل شفرته.',
      limits: 'مكان تنفيذ أوامر هذا الوكيل وحدود كل تشغيل.'
    }
  },
  pl: {
    general: 'Ogólne',
    access: 'Dostęp',
    runtime: 'Środowisko uruchomieniowe',
    limits: 'Środowisko uruchomieniowe i limity',
    browser: 'Przeglądarka i logowania',
    providers: 'Dostawcy i klucze',
    safety: 'Bezpieczeństwo i zatwierdzenia',
    invalid: 'To ustawienie nie należy do tego agenta. Wybierz sekcję poniżej.',
    soulDescription: 'Zwykły tekst lub Markdown. Zmiany dotyczą nowych czatów.',
    characters: 'Postacie',
    voiceGroups: {
      conversation: 'Rozmowa',
      listening: 'Słuchanie',
      speaking: 'Mówienie'
    },
    voiceAdvancedDescription: 'Nagrywanie, transkrypcja i opcje dostawcy',
    sttNotReady: provider =>
      `${provider} nie jest jeszcze gotowy dla tego agenta. Wejście głosowe nie działa, dopóki nie ukończysz konfiguracji poniżej.`,
    sttAutomatic: provider => `Automatycznie: ${provider}`,
    sttAutomaticNone: 'Automatycznie: nic nie jest gotowe',
    sttAutomaticOff: 'Automatycznie (rozpoznawanie mowy jest wyłączone)',
    sttNotInPlan: 'Brak w twoim planie',
    sttNothingReady:
      'Żaden dostawca rozpoznawania mowy nie może jeszcze działać dla tego agenta. Wejście głosowe nie działa, dopóki nie skonfigurujesz jednego: lokalnego Whispera poniżej lub innego dostawcy.',
    sttOrApiKey: 'Albo użyj klucza API:',
    sttNotEntitled: 'Twój plan Nous nie obejmuje rozpoznawania mowy. Zmień plan lub wybierz innego dostawcę.',
    sttViewPlans: 'Zobacz plany',
    voiceModeDescription:
      'Są dwa rodzaje rozmów głosowych. Głos na żywo (GPT-Live, Grok Voice, Gemini Live) rozmawia z tobą w czasie rzeczywistym i przekazuje realne zadania agentowi; wymaga zalogowania do ChatGPT lub xAI albo klucza API od OpenAI, xAI lub Gemini (klucz API OpenAI kosztuje 0,05 USD za minutę warstwy głosowej). Czat głosowy (nie na żywo) słyszy cię, pozwala agentowi odpowiedzieć, a następnie odczytuje odpowiedź na głos, korzystając z ustawień rozpoznawania mowy i syntezy mowy poniżej.',
    descriptions: {
      general: 'Nazwa, kolor i miejsce działania tego agenta.',
      instructions: 'Prompt systemowy i persona tego agenta. Każdy nowy czat zaczyna się od niej.',
      model: 'Jakie modele wykorzystuje ten agent i co się dzieje, gdy któryś zawiedzie.',
      chat: 'Jak ten agent rozmawia z tobą i co robi z tym, co mu wysyłasz.',
      memory: 'Co ten agent pamięta między czatami i jak radzi sobie z długimi rozmowami.',
      voice: 'Jak ten agent słucha i odpowiada głosem.',
      tools: 'Wyłącz narzędzia, których ten agent nie powinien używać.',
      skills: 'Wybierz umiejętności, z których ten agent może korzystać.',
      plugins: 'Wtyczki zainstalowane dla tego agenta.',
      messaging: 'Kanały, w których możesz rozmawiać z tym agentem poza Hermesem.',
      schedules: 'Zadania, które ten agent wykonuje według harmonogramu, i gdzie wysyła wyniki.',
      safety: 'Kiedy ten agent pyta najpierw i do czego ma wgląd oraz dostęp.',
      browser: 'Zapisane logowania, z których ten agent może korzystać, oraz zachowanie jego przeglądarki.',
      providers: 'Konta i klucze, których ten agent używa do łączenia się z modelami.',
      workspace: 'Gdzie pracuje ten agent i jak uruchamiany jest jego kod.',
      limits: 'Gdzie uruchamiane są polecenia tego agenta i jak daleko może zajść jedno uruchomienie.'
    }
  }
} satisfies Record<BundledLocale, EditorCopy>

const duplicate = {
  en: 'Duplicate',
  fr: 'Dupliquer',
  de: 'Duplizieren',
  es: 'Duplicar',
  ja: '複製',
  zh: '复制',
  'zh-hant': '複製',
  ru: 'Дублировать',
  ar: 'تكرار',
  pl: 'Duplikuj'
} satisfies Record<BundledLocale, string>

interface GeneralCopy {
  identity: string
  nameDescription: string
  profile: string
  folder: string
  folderDescription: string
  manage: string
  duplicateDescription: string
  deleteTitle: string
  deleteDescription: string
  color: string
  colorDescription: string
  colorSwatch: string
  envKeys: string
  envKeysDescription: string
  editKeys: string
  defaultAgent: string
  defaultAgentDescription: string
  /** The default agent's own row: the switch is on and only another agent can take it over. */
  isDefaultAgentDescription: string
}

const general = {
  en: {
    identity: 'Identity',
    nameDescription: 'Shown in the agent list and chat headers.',
    profile: 'Files',
    folder: 'Agent folder',
    folderDescription: 'Where this agent’s config, SOUL.md and memory live.',
    manage: 'Manage',
    duplicateDescription: 'Start a new agent from a copy of this one.',
    deleteTitle: 'Delete agent',
    deleteDescription: 'Permanently removes this agent and its settings.',
    color: 'Color',
    colorDescription: 'Tints this agent in the list.',
    colorSwatch: 'Color',
    envKeys: 'Environment keys',
    envKeysDescription: 'Variables and API keys in this agent’s .env file.',
    editKeys: 'Edit keys',
    defaultAgent: 'Default agent',
    defaultAgentDescription: 'Used for new chats when you don’t pick an agent.',
    isDefaultAgentDescription:
      'Used for new chats when you don’t pick an agent. To change it, make another agent the default.'
  },
  fr: {
    identity: 'Identité',
    nameDescription: 'Affiché dans la liste des agents et en tête des discussions.',
    profile: 'Fichiers',
    folder: 'Dossier de l’agent',
    folderDescription: 'Emplacement de la configuration, de SOUL.md et de la mémoire de cet agent.',
    manage: 'Gérer',
    duplicateDescription: 'Créer un nouvel agent à partir d’une copie de celui-ci.',
    deleteTitle: 'Supprimer l’agent',
    deleteDescription: 'Supprime définitivement cet agent et ses réglages.',
    color: 'Couleur',
    colorDescription: 'Teinte cet agent dans la liste.',
    colorSwatch: 'Couleur',
    envKeys: 'Variables d’environnement',
    envKeysDescription: 'Variables et clés API du fichier .env de cet agent.',
    editKeys: 'Modifier les clés',
    defaultAgent: 'Agent par défaut',
    defaultAgentDescription: 'Utilisé pour les nouvelles discussions quand vous ne choisissez pas d’agent.',
    isDefaultAgentDescription:
      'Utilisé pour les nouvelles discussions quand vous ne choisissez pas d’agent. Pour le changer, définissez un autre agent par défaut.'
  },
  de: {
    identity: 'Identität',
    nameDescription: 'Wird in der Agentenliste und in Chat-Kopfzeilen angezeigt.',
    profile: 'Dateien',
    folder: 'Agentenordner',
    folderDescription: 'Hier liegen Konfiguration, SOUL.md und Gedächtnis dieses Agenten.',
    manage: 'Verwalten',
    duplicateDescription: 'Einen neuen Agenten als Kopie dieses Agenten anlegen.',
    deleteTitle: 'Agent löschen',
    deleteDescription: 'Entfernt diesen Agenten und seine Einstellungen dauerhaft.',
    color: 'Farbe',
    colorDescription: 'Färbt diesen Agenten in der Liste.',
    colorSwatch: 'Farbe',
    envKeys: 'Umgebungsvariablen',
    envKeysDescription: 'Variablen und API-Schlüssel in der .env-Datei dieses Agenten.',
    editKeys: 'Schlüssel bearbeiten',
    defaultAgent: 'Standardagent',
    defaultAgentDescription: 'Wird für neue Chats verwendet, wenn du keinen Agenten wählst.',
    isDefaultAgentDescription:
      'Wird für neue Chats verwendet, wenn du keinen Agenten wählst. Um das zu ändern, mache einen anderen Agenten zum Standard.'
  },
  es: {
    identity: 'Identidad',
    nameDescription: 'Se muestra en la lista de agentes y en los encabezados de chat.',
    profile: 'Archivos',
    folder: 'Carpeta del agente',
    folderDescription: 'Donde viven la configuración, SOUL.md y la memoria de este agente.',
    manage: 'Gestionar',
    duplicateDescription: 'Crea un agente nuevo a partir de una copia de este.',
    deleteTitle: 'Eliminar agente',
    deleteDescription: 'Elimina de forma permanente este agente y su configuración.',
    color: 'Color',
    colorDescription: 'Tiñe este agente en la lista.',
    colorSwatch: 'Color',
    envKeys: 'Variables de entorno',
    envKeysDescription: 'Variables y claves API del archivo .env de este agente.',
    editKeys: 'Editar claves',
    defaultAgent: 'Agente predeterminado',
    defaultAgentDescription: 'Se usa en los chats nuevos cuando no eliges un agente.',
    isDefaultAgentDescription:
      'Se usa en los chats nuevos cuando no eliges un agente. Para cambiarlo, haz que otro agente sea el predeterminado.'
  },
  ja: {
    identity: 'ID',
    nameDescription: 'エージェント一覧とチャットのヘッダーに表示されます。',
    profile: 'ファイル',
    folder: 'エージェントフォルダー',
    folderDescription: 'このエージェントの設定、SOUL.md、メモリーの保存場所です。',
    manage: '管理',
    duplicateDescription: 'このエージェントのコピーから新しいエージェントを作成します。',
    deleteTitle: 'エージェントを削除',
    deleteDescription: 'このエージェントと設定を完全に削除します。',
    color: '色',
    colorDescription: '一覧でこのエージェントに付ける色です。',
    colorSwatch: '色',
    envKeys: '環境変数',
    envKeysDescription: 'このエージェントの .env ファイルにある変数と API キーです。',
    editKeys: 'キーを編集',
    defaultAgent: '既定のエージェント',
    defaultAgentDescription: 'エージェントを選ばずに始めた新しいチャットで使います。',
    isDefaultAgentDescription:
      'エージェントを選ばずに始めた新しいチャットで使います。変更するには、別のエージェントをデフォルトにしてください。'
  },
  zh: {
    identity: '身份',
    nameDescription: '显示在智能体列表和对话标题中。',
    profile: '文件',
    folder: '智能体文件夹',
    folderDescription: '此智能体的配置、SOUL.md 和记忆所在位置。',
    manage: '管理',
    duplicateDescription: '以此智能体的副本创建新的智能体。',
    deleteTitle: '删除智能体',
    deleteDescription: '永久删除此智能体及其设置。',
    color: '颜色',
    colorDescription: '在列表中为此智能体着色。',
    colorSwatch: '颜色',
    envKeys: '环境变量',
    envKeysDescription: '此智能体 .env 文件中的变量和 API 密钥。',
    editKeys: '编辑密钥',
    defaultAgent: '默认智能体',
    defaultAgentDescription: '新建对话未选择智能体时使用。',
    isDefaultAgentDescription: '新建对话未选择智能体时使用。如需更改，请将其他智能体设为默认。'
  },
  'zh-hant': {
    identity: '身分',
    nameDescription: '顯示在智慧體清單與對話標題中。',
    profile: '檔案',
    folder: '智慧體資料夾',
    folderDescription: '此智慧體的設定、SOUL.md 與記憶所在位置。',
    manage: '管理',
    duplicateDescription: '以此智慧體的副本建立新的智慧體。',
    deleteTitle: '刪除智慧體',
    deleteDescription: '永久刪除此智慧體及其設定。',
    color: '顏色',
    colorDescription: '在清單中為此智慧體著色。',
    colorSwatch: '顏色',
    envKeys: '環境變數',
    envKeysDescription: '此智慧體 .env 檔案中的變數與 API 金鑰。',
    editKeys: '編輯金鑰',
    defaultAgent: '預設智慧體',
    defaultAgentDescription: '新對話未選擇智慧體時使用。',
    isDefaultAgentDescription: '新對話未選擇智慧體時使用。如需變更，請將其他智慧體設為預設。'
  },
  ru: {
    identity: 'Идентификация',
    nameDescription: 'Отображается в списке агентов и в заголовках чатов.',
    profile: 'Файлы',
    folder: 'Папка агента',
    folderDescription: 'Здесь хранятся настройки, SOUL.md и память этого агента.',
    manage: 'Управление',
    duplicateDescription: 'Создать нового агента на основе копии этого.',
    deleteTitle: 'Удалить агента',
    deleteDescription: 'Безвозвратно удаляет этого агента и его настройки.',
    color: 'Цвет',
    colorDescription: 'Цвет этого агента в списке.',
    colorSwatch: 'Цвет',
    envKeys: 'Переменные окружения',
    envKeysDescription: 'Переменные и API-ключи в файле .env этого агента.',
    editKeys: 'Изменить ключи',
    defaultAgent: 'Агент по умолчанию',
    defaultAgentDescription: 'Используется в новых чатах, если агент не выбран.',
    isDefaultAgentDescription:
      'Используется в новых чатах, если агент не выбран. Чтобы изменить, сделайте основным другого агента.'
  },
  ar: {
    identity: 'الهوية',
    nameDescription: 'يظهر في قائمة الوكلاء وفي عناوين المحادثات.',
    profile: 'الملفات',
    folder: 'مجلد الوكيل',
    folderDescription: 'مكان إعدادات هذا الوكيل وملف SOUL.md وذاكرته.',
    manage: 'الإدارة',
    duplicateDescription: 'أنشئ وكيلًا جديدًا من نسخة من هذا الوكيل.',
    deleteTitle: 'حذف الوكيل',
    deleteDescription: 'يزيل هذا الوكيل وإعداداته نهائيًا.',
    color: 'اللون',
    colorDescription: 'يلوّن هذا الوكيل في القائمة.',
    colorSwatch: 'اللون',
    envKeys: 'متغيرات البيئة',
    envKeysDescription: 'المتغيرات ومفاتيح API في ملف ‎.env لهذا الوكيل.',
    editKeys: 'تعديل المفاتيح',
    defaultAgent: 'الوكيل الافتراضي',
    defaultAgentDescription: 'يُستخدم في المحادثات الجديدة عندما لا تختار وكيلًا.',
    isDefaultAgentDescription: 'يُستخدم في المحادثات الجديدة عندما لا تختار وكيلًا. لتغييره، اجعل وكيلًا آخر هو الافتراضي.'
  },
  pl: {
    identity: 'Tożsamość',
    nameDescription: 'Wyświetlana na liście agentów i w nagłówkach czatów.',
    profile: 'Pliki',
    folder: 'Folder agenta',
    folderDescription: 'Gdzie znajdują się konfiguracja tego agenta, SOUL.md i pamięć.',
    manage: 'Zarządzaj',
    duplicateDescription: 'Utwórz nowego agenta na podstawie kopii tego.',
    deleteTitle: 'Usuń agenta',
    deleteDescription: 'Trwale usuwa tego agenta i jego ustawienia.',
    color: 'Kolor',
    colorDescription: 'Nadaje temu agentowi kolor na liście.',
    colorSwatch: 'Kolor',
    envKeys: 'Klucze środowiska',
    envKeysDescription: 'Zmienne i klucze API w pliku .env tego agenta.',
    editKeys: 'Edytuj klucze',
    defaultAgent: 'Domyślny agent',
    defaultAgentDescription: 'Używany w nowych czatach, gdy nie wybierzesz agenta.',
    isDefaultAgentDescription:
      'Używany w nowych czatach, gdy nie wybierzesz agenta. Aby to zmienić, ustaw innego agenta jako domyślnego.'
  }
} satisfies Record<BundledLocale, GeneralCopy>

const editorCopy = (locale: BundledLocale) => ({
  ...copy[locale],
  duplicate: duplicate[locale],
  generalPage: general[locale]
})

export const agentSettingsEditorCopy = redesignCopy(
  'agentSettingsEditor',
  Object.fromEntries(BUNDLED_LOCALES.map(locale => [locale, editorCopy(locale)])) as Record<
    BundledLocale,
    ReturnType<typeof editorCopy>
  >
)

export function useAgentSettingsEditorCopy() {
  const { locale } = useI18n()

  return agentSettingsEditorCopy(locale)
}
