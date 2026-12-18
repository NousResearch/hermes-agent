import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

export interface TemporaryChatCopy {
  menuItem: string
  unavailableTitle: string
  unavailableBody: string
  browsePlugins: string
  close: string
  title: (agent: string) => string
  providedBy: (provider: string) => string
  keptHeading: string
  restrictionsHeading: string
  modelNote: string
  start: string
  starting: string
  declined: string
  label: (provider: string) => string
  save: string
  saveTitle: string
  saveBody: string
  saveConfirm: string
  saving: string
}

const COPY: Record<BundledLocale, TemporaryChatCopy> = {
  en: {
    menuItem: 'New temporary chat…',
    unavailableTitle: 'Temporary chats aren’t set up',
    unavailableBody:
      'Hermes saves every chat to your history and search. No temporary-chat plugin is installed for this agent, so a chat started now is saved like any other and is not labelled temporary.',
    browsePlugins: 'Browse plugins',
    close: 'Close',
    title: agent => `New temporary chat with ${agent}`,
    providedBy: provider => `Provided by ${provider}`,
    keptHeading: 'What is kept',
    restrictionsHeading: 'While it is open',
    modelNote: 'Your model provider still receives the conversation, as with any chat.',
    start: 'Start temporary chat',
    starting: 'Starting…',
    declined: 'The plugin did not open a temporary chat. Nothing was started.',
    label: provider => `Temporary chat · ${provider}`,
    save: 'Save to history…',
    saveTitle: 'Save this chat to your history?',
    saveBody: 'It will appear in your chat list and in search like any other chat.',
    saveConfirm: 'Save to history',
    saving: 'Saving…'
  },
  fr: {
    menuItem: 'Nouvelle discussion temporaire…',
    unavailableTitle: 'Les discussions temporaires ne sont pas configurées',
    unavailableBody:
      'Hermes enregistre chaque discussion dans votre historique et la recherche. Aucun plugin de discussion temporaire n’est installé pour cet agent : une discussion lancée maintenant est enregistrée comme les autres et n’est pas marquée temporaire.',
    browsePlugins: 'Parcourir les plugins',
    close: 'Fermer',
    title: agent => `Nouvelle discussion temporaire avec ${agent}`,
    providedBy: provider => `Fourni par ${provider}`,
    keptHeading: 'Ce qui est conservé',
    restrictionsHeading: 'Tant qu’elle est ouverte',
    modelNote: 'Votre fournisseur de modèle reçoit toujours la conversation, comme pour toute discussion.',
    start: 'Lancer la discussion temporaire',
    starting: 'Lancement…',
    declined: 'Le plugin n’a pas ouvert de discussion temporaire. Rien n’a été lancé.',
    label: provider => `Discussion temporaire · ${provider}`,
    save: 'Enregistrer dans l’historique…',
    saveTitle: 'Enregistrer cette discussion dans votre historique ?',
    saveBody: 'Elle apparaîtra dans votre liste de discussions et dans la recherche comme les autres.',
    saveConfirm: 'Enregistrer dans l’historique',
    saving: 'Enregistrement…'
  },
  de: {
    menuItem: 'Neuer temporärer Chat…',
    unavailableTitle: 'Temporäre Chats sind nicht eingerichtet',
    unavailableBody:
      'Hermes speichert jeden Chat im Verlauf und in der Suche. Für diesen Agenten ist kein Plugin für temporäre Chats installiert – ein jetzt gestarteter Chat wird wie jeder andere gespeichert und nicht als temporär gekennzeichnet.',
    browsePlugins: 'Plugins durchsuchen',
    close: 'Schließen',
    title: agent => `Neuer temporärer Chat mit ${agent}`,
    providedBy: provider => `Bereitgestellt von ${provider}`,
    keptHeading: 'Was gespeichert bleibt',
    restrictionsHeading: 'Solange er offen ist',
    modelNote: 'Dein Modellanbieter erhält die Unterhaltung trotzdem, wie bei jedem Chat.',
    start: 'Temporären Chat starten',
    starting: 'Wird gestartet…',
    declined: 'Das Plugin hat keinen temporären Chat geöffnet. Es wurde nichts gestartet.',
    label: provider => `Temporärer Chat · ${provider}`,
    save: 'Im Verlauf speichern…',
    saveTitle: 'Diesen Chat im Verlauf speichern?',
    saveBody: 'Er erscheint dann wie jeder andere Chat in deiner Chatliste und in der Suche.',
    saveConfirm: 'Im Verlauf speichern',
    saving: 'Wird gespeichert…'
  },
  es: {
    menuItem: 'Nuevo chat temporal…',
    unavailableTitle: 'Los chats temporales no están configurados',
    unavailableBody:
      'Hermes guarda cada chat en tu historial y en la búsqueda. No hay ningún plugin de chats temporales instalado para este agente, así que un chat iniciado ahora se guarda como cualquier otro y no se marca como temporal.',
    browsePlugins: 'Explorar plugins',
    close: 'Cerrar',
    title: agent => `Nuevo chat temporal con ${agent}`,
    providedBy: provider => `Proporcionado por ${provider}`,
    keptHeading: 'Qué se conserva',
    restrictionsHeading: 'Mientras está abierto',
    modelNote: 'Tu proveedor de modelos sigue recibiendo la conversación, como en cualquier chat.',
    start: 'Iniciar chat temporal',
    starting: 'Iniciando…',
    declined: 'El plugin no abrió un chat temporal. No se inició nada.',
    label: provider => `Chat temporal · ${provider}`,
    save: 'Guardar en el historial…',
    saveTitle: '¿Guardar este chat en tu historial?',
    saveBody: 'Aparecerá en tu lista de chats y en la búsqueda como cualquier otro.',
    saveConfirm: 'Guardar en el historial',
    saving: 'Guardando…'
  },
  ja: {
    menuItem: '新しい一時チャット…',
    unavailableTitle: '一時チャットは設定されていません',
    unavailableBody:
      'Hermes はすべてのチャットを履歴と検索に保存します。このエージェントには一時チャットのプラグインがインストールされていないため、今始めたチャットは通常どおり保存され、一時チャットとは表示されません。',
    browsePlugins: 'プラグインを探す',
    close: '閉じる',
    title: agent => `${agent} との新しい一時チャット`,
    providedBy: provider => `提供: ${provider}`,
    keptHeading: '保存されるもの',
    restrictionsHeading: '開いている間',
    modelNote: '他のチャットと同様に、モデルプロバイダーには会話が送信されます。',
    start: '一時チャットを開始',
    starting: '開始中…',
    declined: 'プラグインは一時チャットを開きませんでした。何も開始されていません。',
    label: provider => `一時チャット · ${provider}`,
    save: '履歴に保存…',
    saveTitle: 'このチャットを履歴に保存しますか?',
    saveBody: '他のチャットと同様に、チャット一覧と検索に表示されます。',
    saveConfirm: '履歴に保存',
    saving: '保存中…'
  },
  zh: {
    menuItem: '新建临时对话…',
    unavailableTitle: '尚未设置临时对话',
    unavailableBody:
      'Hermes 会把每个对话保存到历史记录和搜索中。此智能体未安装临时对话插件，因此现在开始的对话会像其他对话一样被保存，不会标记为临时。',
    browsePlugins: '浏览插件',
    close: '关闭',
    title: agent => `与 ${agent} 新建临时对话`,
    providedBy: provider => `由 ${provider} 提供`,
    keptHeading: '会保留的内容',
    restrictionsHeading: '打开期间',
    modelNote: '与任何对话一样，模型提供商仍会收到对话内容。',
    start: '开始临时对话',
    starting: '正在开始…',
    declined: '插件没有打开临时对话，未开始任何对话。',
    label: provider => `临时对话 · ${provider}`,
    save: '保存到历史记录…',
    saveTitle: '将此对话保存到历史记录？',
    saveBody: '它会像其他对话一样出现在对话列表和搜索中。',
    saveConfirm: '保存到历史记录',
    saving: '正在保存…'
  },
  'zh-hant': {
    menuItem: '新增臨時對話…',
    unavailableTitle: '尚未設定臨時對話',
    unavailableBody:
      'Hermes 會把每個對話儲存到歷史記錄和搜尋中。此智慧體未安裝臨時對話外掛，因此現在開始的對話會像其他對話一樣被儲存，不會標記為臨時。',
    browsePlugins: '瀏覽外掛',
    close: '關閉',
    title: agent => `與 ${agent} 新增臨時對話`,
    providedBy: provider => `由 ${provider} 提供`,
    keptHeading: '會保留的內容',
    restrictionsHeading: '開啟期間',
    modelNote: '與任何對話一樣，模型供應商仍會收到對話內容。',
    start: '開始臨時對話',
    starting: '正在開始…',
    declined: '外掛沒有開啟臨時對話，未開始任何對話。',
    label: provider => `臨時對話 · ${provider}`,
    save: '儲存到歷史記錄…',
    saveTitle: '將此對話儲存到歷史記錄？',
    saveBody: '它會像其他對話一樣出現在對話清單和搜尋中。',
    saveConfirm: '儲存到歷史記錄',
    saving: '正在儲存…'
  },
  ru: {
    menuItem: 'Новый временный чат…',
    unavailableTitle: 'Временные чаты не настроены',
    unavailableBody:
      'Hermes сохраняет каждый чат в истории и поиске. Для этого агента не установлен плагин временных чатов, поэтому начатый сейчас чат сохранится как обычный и не будет помечен как временный.',
    browsePlugins: 'Открыть плагины',
    close: 'Закрыть',
    title: agent => `Новый временный чат с ${agent}`,
    providedBy: provider => `Предоставляет ${provider}`,
    keptHeading: 'Что сохраняется',
    restrictionsHeading: 'Пока чат открыт',
    modelNote: 'Поставщик модели по-прежнему получает переписку, как и в любом чате.',
    start: 'Начать временный чат',
    starting: 'Запуск…',
    declined: 'Плагин не открыл временный чат. Ничего не запущено.',
    label: provider => `Временный чат · ${provider}`,
    save: 'Сохранить в историю…',
    saveTitle: 'Сохранить этот чат в историю?',
    saveBody: 'Он появится в списке чатов и в поиске, как любой другой.',
    saveConfirm: 'Сохранить в историю',
    saving: 'Сохранение…'
  },
  ar: {
    menuItem: 'محادثة مؤقتة جديدة…',
    unavailableTitle: 'المحادثات المؤقتة غير مُعدّة',
    unavailableBody:
      'يحفظ Hermes كل محادثة في السجل والبحث. لا توجد إضافة للمحادثات المؤقتة مثبّتة لهذا الوكيل، لذا تُحفظ المحادثة التي تبدأها الآن مثل أي محادثة أخرى ولا تُوسم بأنها مؤقتة.',
    browsePlugins: 'تصفّح الإضافات',
    close: 'إغلاق',
    title: agent => `محادثة مؤقتة جديدة مع ${agent}`,
    providedBy: provider => `مقدَّمة من ${provider}`,
    keptHeading: 'ما يُحتفظ به',
    restrictionsHeading: 'أثناء فتحها',
    modelNote: 'لا يزال مزوّد النموذج يتلقى المحادثة كما في أي محادثة.',
    start: 'بدء محادثة مؤقتة',
    starting: 'جارٍ البدء…',
    declined: 'لم تفتح الإضافة محادثة مؤقتة. لم يبدأ أي شيء.',
    label: provider => `محادثة مؤقتة · ${provider}`,
    save: 'حفظ في السجل…',
    saveTitle: 'حفظ هذه المحادثة في السجل؟',
    saveBody: 'ستظهر في قائمة المحادثات وفي البحث مثل أي محادثة أخرى.',
    saveConfirm: 'حفظ في السجل',
    saving: 'جارٍ الحفظ…'
  }
}

export const temporaryChatCopy = redesignCopy('temporaryChat', COPY)

export function useTemporaryChatCopy(): TemporaryChatCopy {
  const { locale } = useI18n()

  return temporaryChatCopy(locale)
}
