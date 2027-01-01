import { getRuntimeI18nLocale } from '@/i18n/runtime'
import type { BundledLocale } from '@/i18n/types'
import type { ComposerAttachment } from '@/store/composer'
import { notify } from '@/store/notifications'

/** What the refusal says: a Library file is checked against the revision the user picked right
 *  before it is sent, which a queued message (sent later, or by the owner) cannot promise. */
interface LibraryQueueCopy {
  title: string
  body: (names: string) => string
}

const COPY: Record<BundledLocale, LibraryQueueCopy> = {
  en: {
    title: 'Not queued',
    body: names =>
      `${names} came from the Library and is checked right before sending, so it can't wait in the queue. Your draft is kept: send it once the chat is free.`
  },
  cs: {
    title: 'Zprávu nelze zařadit do fronty',
    body: names =>
      `Přílohy z knihovny je nutné zkontrolovat těsně před odesláním: ${names}. Proto zpráva nemůže čekat ve frontě. Koncept zůstal uložený. Odešlete ho, až bude chat volný.`
  },
  fr: {
    title: 'Non mis en file',
    body: names =>
      `${names} vient de la bibliothèque et est vérifié juste avant l'envoi : il ne peut pas attendre dans la file. Votre brouillon est conservé, envoyez-le quand la discussion est libre.`
  },
  de: {
    title: 'Nicht eingereiht',
    body: names =>
      `${names} stammt aus der Bibliothek und wird direkt vor dem Senden geprüft, daher kann es nicht in der Warteschlange warten. Dein Entwurf bleibt erhalten: Sende ihn, sobald der Chat frei ist.`
  },
  es: {
    title: 'No se puso en cola',
    body: names =>
      `${names} viene de la Biblioteca y se comprueba justo antes de enviarse, así que no puede esperar en la cola. Tu borrador se conserva: envíalo cuando el chat esté libre.`
  },
  ja: {
    title: 'キューに追加されませんでした',
    body: names =>
      `${names} はライブラリのファイルで、送信直前に確認されるため、キューで待機できません。下書きはそのまま残っています。チャットが空いたら送信してください。`
  },
  zh: {
    title: '未加入队列',
    body: names => `${names} 来自资料库，会在发送前一刻核对，因此不能在队列中等待。草稿已保留：请在对话空闲后发送。`
  },
  'zh-hant': {
    title: '未加入佇列',
    body: names => `${names} 來自資料庫，會在傳送前一刻核對，因此不能在佇列中等待。草稿已保留：請在對話空閒後傳送。`
  },
  ru: {
    title: 'Не добавлено в очередь',
    body: names =>
      `${names} из библиотеки проверяется прямо перед отправкой, поэтому не может ждать в очереди. Черновик сохранён: отправьте его, когда чат освободится.`
  },
  ar: {
    title: 'لم تتم الإضافة إلى قائمة الانتظار',
    body: names =>
      `${names} من المكتبة ويُتحقق منه قبل الإرسال مباشرة، لذا لا يمكنه الانتظار في قائمة الانتظار. تم الاحتفاظ بمسودتك: أرسلها عندما تصبح المحادثة متاحة.`
  }
}

const copyFor = (locale: string): LibraryQueueCopy => COPY[locale as BundledLocale] ?? COPY.en

/** The draft's Library chips: files pinned to the revision the user picked (library-attach). */
export const libraryChips = (attachments: readonly (ComposerAttachment | null | undefined)[]) =>
  attachments.filter((a): a is ComposerAttachment => Boolean(a?.libraryRevision))

/**
 * Refuse to put Library chips on any queue (local rows, the owner's FIFO, a queued row's edit).
 * Their revision is rechecked right before a send; a queued message goes later (or from the
 * owner), past that check, so it could send a version nobody picked. Says why and returns true
 * when it refused; the caller leaves the draft as it is.
 */
export function refuseLibraryChipsInQueue(attachments: readonly (ComposerAttachment | null | undefined)[]): boolean {
  const chips = libraryChips(attachments)

  if (chips.length === 0) {
    return false
  }

  const copy = copyFor(getRuntimeI18nLocale())

  notify({
    id: 'library-chip-not-queued',
    kind: 'warning',
    title: copy.title,
    message: copy.body(chips.map(chip => chip.label).join(', '))
  })

  return true
}
