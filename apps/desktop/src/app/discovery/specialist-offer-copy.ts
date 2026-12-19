import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** The optional specialist a newcomer's new chat offers after their first result
 *  (store/specialist-offer.ts). The drafts are what lands in the composer for them to send. */
export interface SpecialistOfferCopy {
  title: string
  line: string
  take: string
  decline: string
  /** The composer draft, carrying the person's first brief. */
  draft: (brief: string) => string
  /** The draft when the first brief could not be read. */
  draftWithoutBrief: string
}

const en: SpecialistOfferCopy = {
  title: 'Want a second pair of eyes?',
  line: 'A specialist can pick up your first brief and build on the result. You won’t need to type it again.',
  take: 'Bring in a specialist',
  decline: 'No thanks',
  draft: brief =>
    `Bring in a specialist subagent to take my earlier brief further. Keep the brief as written, have the specialist review your first result and improve it, then show me what changed.\n\nMy brief:\n${brief}`,
  draftWithoutBrief:
    'Bring in a specialist subagent to take the brief from my first chat further. Have it review your first result and improve it, then show me what changed.'
}

const fr: SpecialistOfferCopy = {
  title: 'Un deuxième regard ?',
  line: 'Un spécialiste peut reprendre votre première demande et améliorer le résultat. Inutile de la retaper.',
  take: 'Faire appel à un spécialiste',
  decline: 'Non merci',
  draft: brief =>
    `Fais appel à un sous-agent spécialiste pour aller plus loin sur ma demande précédente. Garde la demande telle quelle, demande au spécialiste de relire ton premier résultat et de l’améliorer, puis montre-moi ce qui a changé.\n\nMa demande :\n${brief}`,
  draftWithoutBrief:
    'Fais appel à un sous-agent spécialiste pour aller plus loin sur la demande de ma première conversation. Demande-lui de relire ton premier résultat et de l’améliorer, puis montre-moi ce qui a changé.'
}

const de: SpecialistOfferCopy = {
  title: 'Ein zweiter Blick?',
  line: 'Ein Spezialist kann Ihren ersten Auftrag aufgreifen und das Ergebnis verbessern. Sie müssen ihn nicht erneut eingeben.',
  take: 'Spezialisten hinzuziehen',
  decline: 'Nein danke',
  draft: brief =>
    `Ziehe einen spezialisierten Subagenten hinzu, um meinen vorherigen Auftrag weiterzuführen. Lass den Auftrag unverändert, lass den Spezialisten dein erstes Ergebnis prüfen und verbessern und zeig mir dann, was sich geändert hat.\n\nMein Auftrag:\n${brief}`,
  draftWithoutBrief:
    'Ziehe einen spezialisierten Subagenten hinzu, um den Auftrag aus meinem ersten Chat weiterzuführen. Lass ihn dein erstes Ergebnis prüfen und verbessern und zeig mir dann, was sich geändert hat.'
}

const es: SpecialistOfferCopy = {
  title: '¿Otra mirada?',
  line: 'Un especialista puede retomar tu primer encargo y mejorar el resultado. No tendrás que volver a escribirlo.',
  take: 'Llamar a un especialista',
  decline: 'No, gracias',
  draft: brief =>
    `Llama a un subagente especialista para llevar más lejos mi encargo anterior. Mantén el encargo tal cual, pide al especialista que revise tu primer resultado y lo mejore, y luego muéstrame qué cambió.\n\nMi encargo:\n${brief}`,
  draftWithoutBrief:
    'Llama a un subagente especialista para llevar más lejos el encargo de mi primer chat. Pídele que revise tu primer resultado y lo mejore, y luego muéstrame qué cambió.'
}

const ja: SpecialistOfferCopy = {
  title: '別の視点も入れてみますか？',
  line: '専門エージェントが最初の依頼を引き継ぎ、結果を磨き上げます。依頼を入力し直す必要はありません。',
  take: '専門エージェントを呼ぶ',
  decline: '今回はやめておく',
  draft: brief =>
    `前回の依頼をさらに進めるため、専門のサブエージェントを呼んでください。依頼内容はそのままにして、専門エージェントに最初の結果を見直して改善させ、何が変わったかを見せてください。\n\n私の依頼:\n${brief}`,
  draftWithoutBrief:
    '最初のチャットの依頼をさらに進めるため、専門のサブエージェントを呼んでください。最初の結果を見直して改善させ、何が変わったかを見せてください。'
}

const zh: SpecialistOfferCopy = {
  title: '想再请一位帮手看看吗？',
  line: '专家可以接手你的第一个任务并改进结果，无需重新输入。',
  take: '请一位专家',
  decline: '不用了',
  draft: brief =>
    `请调用一个专家子代理，把我之前的任务再推进一步。保持任务原样，让专家审阅你的第一个结果并加以改进，然后告诉我改了什么。\n\n我的任务：\n${brief}`,
  draftWithoutBrief:
    '请调用一个专家子代理，把我第一个对话里的任务再推进一步。让它审阅你的第一个结果并加以改进，然后告诉我改了什么。'
}

const zhHant: SpecialistOfferCopy = {
  title: '想再請一位幫手看看嗎？',
  line: '專家可以接手你的第一個任務並改進結果，無需重新輸入。',
  take: '請一位專家',
  decline: '不用了',
  draft: brief =>
    `請呼叫一個專家子代理，把我之前的任務再推進一步。保持任務原樣，讓專家審閱你的第一個結果並加以改進，然後告訴我改了什麼。\n\n我的任務：\n${brief}`,
  draftWithoutBrief:
    '請呼叫一個專家子代理，把我第一個對話裡的任務再推進一步。讓它審閱你的第一個結果並加以改進，然後告訴我改了什麼。'
}

const ru: SpecialistOfferCopy = {
  title: 'Нужен свежий взгляд?',
  line: 'Специалист может подхватить ваше первое задание и улучшить результат. Вводить его заново не придётся.',
  take: 'Позвать специалиста',
  decline: 'Нет, спасибо',
  draft: brief =>
    `Позови субагента-специалиста, чтобы продвинуть моё прошлое задание дальше. Оставь задание как есть, пусть специалист проверит твой первый результат и улучшит его, а потом покажи, что изменилось.\n\nМоё задание:\n${brief}`,
  draftWithoutBrief:
    'Позови субагента-специалиста, чтобы продвинуть задание из моего первого чата дальше. Пусть он проверит твой первый результат и улучшит его, а потом покажи, что изменилось.'
}

const ar: SpecialistOfferCopy = {
  title: 'هل تريد نظرة ثانية؟',
  line: 'يمكن لمتخصص أن يتابع طلبك الأول ويحسّن النتيجة، دون أن تكتبه من جديد.',
  take: 'استعن بمتخصص',
  decline: 'لا، شكرًا',
  draft: brief =>
    `استعن بوكيل فرعي متخصص للمضي قدمًا في طلبي السابق. أبقِ الطلب كما هو، واجعل المتخصص يراجع نتيجتك الأولى ويحسّنها، ثم أرني ما الذي تغيّر.\n\nطلبي:\n${brief}`,
  draftWithoutBrief:
    'استعن بوكيل فرعي متخصص للمضي قدمًا في الطلب من محادثتي الأولى. اجعله يراجع نتيجتك الأولى ويحسّنها، ثم أرني ما الذي تغيّر.'
}

const COPY: Record<BundledLocale, SpecialistOfferCopy> = { en, fr, de, es, ja, zh, 'zh-hant': zhHant, ru, ar }

export const specialistOfferCopy = redesignCopy('specialistOffer', COPY)

export function useSpecialistOfferCopy(): SpecialistOfferCopy {
  return specialistOfferCopy(useI18n().locale)
}
