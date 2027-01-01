import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** The words of a Library item's Details window (item-source-dialog.tsx). */
export interface LibrarySourceCopy {
  details: string
  request: string
  reply: string
  together: string
  alone: string
  noRequest: string
  reuse: string
  reuseHint: string
  reuseNoFiles: string
  goToMessage: string
  jumpFailed: string
  loading: string
  failed: string
  missing: string
  detailsOf: (name: string) => string
  from: (chat: string, when: string) => string
  tool: (tool: string) => string
}

const en: LibrarySourceCopy = {
  details: 'Details',
  request: 'Your request',
  reply: 'Reply',
  together: 'Created together',
  alone: 'Nothing else came from this request.',
  noRequest: 'No message from you started this.',
  reuse: 'Use request in new chat',
  reuseHint: 'Using it opens a draft you can edit. Nothing is sent.',
  reuseNoFiles: 'Files attached to it are not added.',
  goToMessage: 'Go to message',
  jumpFailed: 'That message could not be found, so the chat is open where it was.',
  loading: 'Loading details',
  failed: 'The chat this came from could not be read.',
  missing: 'This item is no longer in its chat.',
  detailsOf: name => `Details of ${name}`,
  from: (chat, when) => `From “${chat}” · ${when}`,
  tool: tool => `Made with ${tool}`
}

const fr: LibrarySourceCopy = {
  details: 'Détails',
  request: 'Votre demande',
  reply: 'Réponse',
  together: 'Créés ensemble',
  alone: 'Rien d’autre n’est issu de cette demande.',
  noRequest: 'Aucun message de votre part n’est à l’origine de cet élément.',
  reuse: 'Reprendre la demande dans une discussion',
  reuseHint: 'Un brouillon modifiable s’ouvre. Rien n’est envoyé.',
  reuseNoFiles: 'Les fichiers joints ne sont pas repris.',
  goToMessage: 'Aller au message',
  jumpFailed: 'Ce message est introuvable ; la discussion est ouverte là où elle en était.',
  loading: 'Chargement des détails',
  failed: 'Impossible de lire la discussion d’origine.',
  missing: 'Cet élément n’est plus dans sa discussion.',
  detailsOf: name => `Détails de ${name}`,
  from: (chat, when) => `De « ${chat} » · ${when}`,
  tool: tool => `Créé avec ${tool}`
}

const de: LibrarySourceCopy = {
  details: 'Details',
  request: 'Deine Anfrage',
  reply: 'Antwort',
  together: 'Zusammen erstellt',
  alone: 'Aus dieser Anfrage ist sonst nichts entstanden.',
  noRequest: 'Keine Nachricht von dir hat das ausgelöst.',
  reuse: 'Anfrage in neuem Chat verwenden',
  reuseHint: 'Es öffnet sich ein Entwurf, den du bearbeiten kannst. Nichts wird gesendet.',
  reuseNoFiles: 'Angehängte Dateien werden nicht übernommen.',
  goToMessage: 'Zur Nachricht',
  jumpFailed: 'Diese Nachricht wurde nicht gefunden; der Chat ist an der letzten Stelle geöffnet.',
  loading: 'Details werden geladen',
  failed: 'Der ursprüngliche Chat konnte nicht gelesen werden.',
  missing: 'Dieser Eintrag ist nicht mehr in seinem Chat.',
  detailsOf: name => `Details zu ${name}`,
  from: (chat, when) => `Aus „${chat}“ · ${when}`,
  tool: tool => `Erstellt mit ${tool}`
}

const es: LibrarySourceCopy = {
  details: 'Detalles',
  request: 'Tu petición',
  reply: 'Respuesta',
  together: 'Creados juntos',
  alone: 'No salió nada más de esta petición.',
  noRequest: 'Ningún mensaje tuyo inició esto.',
  reuse: 'Usar la petición en un chat nuevo',
  reuseHint: 'Se abre un borrador que puedes editar. No se envía nada.',
  reuseNoFiles: 'Los archivos adjuntos no se añaden.',
  goToMessage: 'Ir al mensaje',
  jumpFailed: 'No se encontró ese mensaje; el chat está abierto donde estaba.',
  loading: 'Cargando detalles',
  failed: 'No se pudo leer el chat de origen.',
  missing: 'Este elemento ya no está en su chat.',
  detailsOf: name => `Detalles de ${name}`,
  from: (chat, when) => `De «${chat}» · ${when}`,
  tool: tool => `Creado con ${tool}`
}

const ja: LibrarySourceCopy = {
  details: '詳細',
  request: 'あなたの依頼',
  reply: '返信',
  together: '一緒に作成された項目',
  alone: 'この依頼から作成されたものは他にありません。',
  noRequest: 'あなたのメッセージから始まったものではありません。',
  reuse: '依頼を新しいチャットで使う',
  reuseHint: '編集できる下書きが開きます。何も送信されません。',
  reuseNoFiles: '添付ファイルは引き継がれません。',
  goToMessage: 'メッセージへ移動',
  jumpFailed: 'そのメッセージが見つからないため、チャットを元の位置で開いています。',
  loading: '詳細を読み込み中',
  failed: '元のチャットを読み込めませんでした。',
  missing: 'この項目は元のチャットにもうありません。',
  detailsOf: name => `${name} の詳細`,
  from: (chat, when) => `「${chat}」から · ${when}`,
  tool: tool => `${tool} で作成`
}

const zh: LibrarySourceCopy = {
  details: '详情',
  request: '你的请求',
  reply: '回复',
  together: '一同创建',
  alone: '此请求没有产生其他内容。',
  noRequest: '这不是由你的消息触发的。',
  reuse: '在新对话中使用此请求',
  reuseHint: '会打开一份可编辑的草稿，不会发送任何内容。',
  reuseNoFiles: '不会带上原请求的附件。',
  goToMessage: '转到消息',
  jumpFailed: '找不到该消息，对话已在原位置打开。',
  loading: '正在加载详情',
  failed: '无法读取来源对话。',
  missing: '此项已不在其对话中。',
  detailsOf: name => `${name} 的详情`,
  from: (chat, when) => `来自“${chat}” · ${when}`,
  tool: tool => `使用 ${tool} 创建`
}

const zhHant: LibrarySourceCopy = {
  details: '詳細資料',
  request: '你的請求',
  reply: '回覆',
  together: '一同建立',
  alone: '此請求沒有產生其他內容。',
  noRequest: '這不是由你的訊息觸發的。',
  reuse: '在新對話中使用此請求',
  reuseHint: '會開啟一份可編輯的草稿，不會傳送任何內容。',
  reuseNoFiles: '不會帶上原請求的附件。',
  goToMessage: '前往訊息',
  jumpFailed: '找不到該訊息，對話已在原位置開啟。',
  loading: '正在載入詳細資料',
  failed: '無法讀取來源對話。',
  missing: '此項目已不在其對話中。',
  detailsOf: name => `${name} 的詳細資料`,
  from: (chat, when) => `來自「${chat}」 · ${when}`,
  tool: tool => `使用 ${tool} 建立`
}

const ru: LibrarySourceCopy = {
  details: 'Подробности',
  request: 'Ваш запрос',
  reply: 'Ответ',
  together: 'Создано вместе',
  alone: 'По этому запросу больше ничего не создано.',
  noRequest: 'Это началось не с вашего сообщения.',
  reuse: 'Использовать запрос в новом чате',
  reuseHint: 'Откроется черновик, который можно изменить. Ничего не отправляется.',
  reuseNoFiles: 'Вложенные файлы не добавляются.',
  goToMessage: 'К сообщению',
  jumpFailed: 'Сообщение не найдено; чат открыт на прежнем месте.',
  loading: 'Загрузка подробностей',
  failed: 'Не удалось прочитать исходный чат.',
  missing: 'Этого элемента больше нет в его чате.',
  detailsOf: name => `Подробности: ${name}`,
  from: (chat, when) => `Из «${chat}» · ${when}`,
  tool: tool => `Создано с помощью ${tool}`
}

const ar: LibrarySourceCopy = {
  details: 'التفاصيل',
  request: 'طلبك',
  reply: 'الرد',
  together: 'أُنشئت معًا',
  alone: 'لم ينتج شيء آخر عن هذا الطلب.',
  noRequest: 'لم تبدأ هذا أي رسالة منك.',
  reuse: 'استخدام الطلب في محادثة جديدة',
  reuseHint: 'تُفتح مسودة يمكنك تعديلها. لا يُرسل شيء.',
  reuseNoFiles: 'لا تُضاف الملفات المرفقة به.',
  goToMessage: 'الانتقال إلى الرسالة',
  jumpFailed: 'تعذّر العثور على الرسالة، والمحادثة مفتوحة حيث كانت.',
  loading: 'جارٍ تحميل التفاصيل',
  failed: 'تعذّرت قراءة المحادثة الأصلية.',
  missing: 'لم يعد هذا العنصر في محادثته.',
  detailsOf: name => `تفاصيل ${name}`,
  from: (chat, when) => `من «${chat}» · ${when}`,
  tool: tool => `أُنشئ باستخدام ${tool}`
}

const cs: LibrarySourceCopy = {
  details: 'Podrobnosti',
  request: 'Vaše zadání',
  reply: 'Odpověď',
  together: 'Vytvořeno společně',
  alone: 'Z tohoto zadání už nic dalšího nevzniklo.',
  noRequest: 'Tato položka nevznikla na základě vaší zprávy.',
  reuse: 'Použít zadání v novém chatu',
  reuseHint: 'Otevře se koncept, který můžete upravit. Nic se neodešle.',
  reuseNoFiles: 'Původní přílohy se nepřidají.',
  goToMessage: 'Přejít na zprávu',
  jumpFailed: 'Zprávu se nepodařilo najít. Chat zůstal otevřený na původním místě.',
  loading: 'Načítám podrobnosti',
  failed: 'Původní chat se nepodařilo přečíst.',
  missing: 'Tato položka už v původním chatu není.',
  detailsOf: name => `Podrobnosti o položce ${name}`,
  from: (chat, when) => `Z chatu „${chat}“ · ${when}`,
  tool: tool => `Vytvořeno nástrojem ${tool}`
}

const COPY: Record<BundledLocale, LibrarySourceCopy> = { en, fr, de, es, ja, zh, 'zh-hant': zhHant, ru, ar, cs }

export const librarySourceCopy = redesignCopy('librarySource', COPY)

export const useLibrarySourceCopy = (): LibrarySourceCopy => librarySourceCopy(useI18n().locale)
