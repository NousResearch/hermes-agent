/**
 * The few whole sentences outside English that Voice Chat acts on: the live voice saying it goes and does
 * the work now, and the user calling the running task off.
 *
 * Fixed sentences, compared whole. Do not add patterns, openers or endings, nor a sentence that can mean
 * anything else (a hold, a duration, an ability, an offer): a missed one changes nothing, a wrong one
 * sends or stops work nobody asked for. The English rules are in voice-live-promise.ts and
 * voice-stop-word.ts.
 */

const PROMISES = new Set([
  // German
  'ich schaue nach',
  'ich schau nach',
  'ich schaue kurz nach',
  'ich schau kurz nach',
  'ich schaue mal nach',
  'ich schaue sofort nach',
  'ich gucke mal nach',
  'ich sehe nach',
  'ich sehe kurz nach',
  'ich prüfe das kurz',
  'ich prüfe das jetzt',
  // French
  'je vérifie ça tout de suite',
  'je regarde ça tout de suite',
  'je vais vérifier ça tout de suite',
  "je m'en occupe tout de suite",
  // Spanish
  'lo reviso ahora',
  'lo reviso ahora mismo',
  'lo busco ahora',
  'lo busco ahora mismo',
  'lo compruebo ahora mismo',
  'voy a comprobarlo ahora mismo',
  // Italian
  'controllo subito',
  'lo controllo subito',
  'verifico subito',
  'lo verifico subito',
  // Japanese
  'お調べします',
  '今すぐ調べます',
  '今すぐお調べします',
  '今すぐ確認します',
  // Russian
  'сейчас посмотрю',
  'сейчас проверю',
  'я сейчас посмотрю',
  'я сейчас проверю',
  // Chinese
  '我来查一下',
  '我來查一下',
  '我帮你查一下',
  '我幫你查一下',
  '我帮您查一下',
  '我幫您查一下',
  '我马上查一下',
  '我馬上查一下',
  // Arabic
  'سأتحقق من ذلك الآن',
  'سأبحث عن ذلك الآن'
])

const CANCELS = new Set([
  // German
  'abbrechen',
  'bitte abbrechen',
  'abbrechen bitte',
  'stopp',
  'bitte stopp',
  'stopp bitte',
  // French
  'annule',
  "annule s'il te plaît",
  'annulez',
  "annulez s'il vous plaît",
  // Spanish
  'cancela',
  'cancela por favor',
  // Italian
  'annulla',
  'annulla per favore',
  // Japanese
  'キャンセル',
  'キャンセルして',
  'キャンセルしてください',
  // Russian
  'отмена',
  'отмени',
  'отмени пожалуйста',
  'отмените',
  'отмените пожалуйста',
  'стоп',
  // Chinese
  '取消',
  '请取消',
  '請取消',
  // Arabic
  'إلغاء',
  'إلغاء من فضلك'
])

/** Lowercase, commas as spaces, no full stop or exclamation mark around it. A question mark or a quotation
 *  mark stays, so a question or a quoted word is never one of the sentences. */
const sentence = (text: string) =>
  text
    .normalize('NFC')
    .toLowerCase()
    .replace(/’/g, "'")
    .replace(/[\s,،]+/g, ' ')
    .replace(/^[ ¡]+/, '')
    .replace(/[ .!…。！]+$/, '')

/** The live voice's whole reply says it goes and does the work now. */
export const promisesWorkElsewhere = (reply: string) => PROMISES.has(sentence(reply))

/** The user's whole utterance calls the running task off. */
export const cancelsTaskElsewhere = (said: string) => CANCELS.has(sentence(said))
