/**
 * The words that may stand around an option in a spoken answer that picks it (spoken-choice.ts), in
 * the app's languages and Italian. Everything not listed here makes the answer unclear, so only add
 * words that can never turn an option down, postpone it or put a condition on it.
 */

/** Yes, politeness and hesitation: before or after the option. */
export const EITHER = [
  // English
  'yes|yeah|yep|yup|sure|ok|okay|alright|all right|of course|definitely|absolutely|certainly|go ahead|please|thanks|thank you|thank you very much|hermes|hey',
  "um|uh|er|erm|hmm|well|oh|ah|so|just|actually|let's see|let me see|i think|i guess|i'd say|i would say|then",
  // German
  'ja|jawohl|klar|gut|na gut|also|dann|bitte|danke|danke schön|vielen dank|äh|ähm|gern|gerne|mal|einfach|ich glaube|ich denke',
  // French
  "oui|ouais|d'accord|bon|alors|euh|s'il vous plaît|s'il te plaît|s'il vous plait|s'il te plait|svp|merci|merci beaucoup|je crois|je pense",
  // Spanish
  'sí|si|vale|bueno|claro|pues|eh|por favor|gracias|muchas gracias|creo|entonces',
  // Italian
  'sì|certo|va bene|allora|beh|ehm|per favore|per piacere|grazie|grazie mille|credo',
  // Russian, Arabic
  'да|хорошо|ладно|ок|пожалуйста|спасибо|ну|نعم|حسنا|حسنًا|من فضلك|شكرا|شكرًا'
]

/** Choosing words, and the articles and nouns of "the second option": before the option. */
export const BEFORE = [
  "i want|i want to|i would like|i would like to|i'd like|i'd like to|i prefer|i'd prefer|i would prefer|i'd rather|i would rather",
  "i choose|i pick|i select|i take|i'll take|i will take|i'll choose|i will choose|i'll pick|i will pick|i'll go with|i will go with|i go with",
  "let's go with|let us go with|let's take|let's|go with|go for|let's do|take|pick|choose|select|use|do|give me|make it",
  "can you|could you|would you|you can|my choice is|my answer is|the answer is|it's|that's|go ahead and|the one in|the|option|number|choice|answer",
  'ich nehme|ich möchte|ich will|ich wähle|ich hätte gern|ich hätte gerne|ich würde gern|ich würde gerne|nimm|nehmen wir|nehmen sie|wähle|wählen sie|lieber',
  'die|der|das|den|option|nummer|antwort|auswahl',
  "je veux|je voudrais|j'aimerais|je choisis|je prends|je préfère|on prend|prends|prenez|choisis|choisissez|veuillez|vas y|allez y|va pour|plutôt",
  "le|la|l'|numéro|le numéro|réponse|choix",
  'quiero|quisiera|me gustaría|prefiero|elijo|escojo|elige|escoge|tomo|toma|me quedo con|vamos con|adelante|el|lo|opción|número|respuesta',
  'voglio|vorrei|preferisco|scelgo|scegli|prendo|prendi|facciamo|il|opzione|numero|scelta|risposta',
  'давай|давайте|выбираю|я выбираю|хочу|я хочу|вариант|номер|أريد|أختار|الخيار|رقم'
]

/** What closes a pick: "send IT NOW", "the second ONE", "send IS FINE". */
export const AFTER = [
  'it|that|this|one|option|choice|now|right now|right away|ahead|instead|for me|do it|do that|do that for me|it is|is fine|is good|is great|is best|would be good|would be great|would be fine|sounds good',
  'es|sie|sie es|das|option|jetzt|jetzt gleich|sofort|für mich',
  'le|la|ça|cela|option|choix|maintenant|tout de suite',
  'lo|la|eso|opción|ahora|ahora mismo|ya|opzione|pure|adesso|ora|subito|это|вариант|сейчас|الآن'
]

/** Whole phrases that agree although they hold a refusing word ("Send it, no problem"). */
export const AGREEING = [
  'no problem|no worries|no rush|without delay|kein problem|ohne verzögerung|pas de problème|pas de souci|sans attendre|sans problème',
  'sin demora|sin problema|sin problemas|nessun problema|senza indugio|senza problemi'
]

/** What may follow an option that is itself just "No". */
export const AFTER_NO = [
  'no|way|never|do not|do not do it|do not do that|not that|not at all|absolutely not|auf keinen fall|lieber nicht|bitte nicht|jamais|pas question|nunca|mai'
]

/** Japanese and Chinese, written without spaces. */
export const UNSPACED_EITHER = 'お願いします|お願い|えっと|ええと|じゃあ|では|谢谢|謝謝|嗯|吧|好的|好'
export const UNSPACED_BEFORE =
  'はい|うん|ええ|ぜひ|请|請|麻烦|麻煩|帮我|幫我|是的|对|對|可以|那就|那|就|我要选|我要選|我想要|我想选|我想選|我选择|我選擇|我选|我選|我要|我想|选择|選擇|选|選|要|选项|選項|選択肢|オプション'
export const UNSPACED_AFTER =
  'でお願いします|でお願い|をお願いします|をお願い|してください|して下さい|してほしい|してほしいです|して|します|しましょう|する|にします|にする|にしてください|にして|を選びます|を選んでください|を選んで|を選択します|を選択してください|を選択|がいいです|がいい|でいいです|でいい|です|で|を|に|の選択肢|のもの|のやつ|の方|のほう|のオプション|个|個|一个|一個|项|項|选项|選項|就好|就行|好了|即可|啊|呀|ね|よ|の'

/** Which position an ordinal names (`last` is the last one). Read as whole words. */
export const ORDINALS: ReadonlyArray<readonly [string, 'last' | number]> = [
  ['first|1st|erste[nrs]?|premier|première|primer[ao]?|prim[ao]|перв(?:ый|ая|ое|ую)|الأول|الأولى', 0],
  ['second|2nd|zweite[nrs]?|deuxième|seconde|segund[ao]|second[ao]|втор(?:ой|ая|ое|ую)|الثاني|الثانية', 1],
  ['third|3rd|dritte[nrs]?|troisième|tercer[ao]?|terz[ao]|трет(?:ий|ья|ье|ью)|الثالث|الثالثة', 2],
  ['fourth|4th|vierte[nrs]?|quatrième|cuart[ao]|quart[ao]|четв[её]рт(?:ый|ая|ое|ую)|الرابع|الرابعة', 3],
  ['fifth|5th|fünfte[nrs]?|cinquième|quint[ao]|пят(?:ый|ая|ое|ую)|الخامس|الخامسة', 4],
  ['last|letzte[nrs]?|dernier|dernière|[úu]ltim[ao]|последн(?:ий|яя|ее|юю)|الأخير|الأخيرة', 'last']
]

/** Ordinals written without spaces: "第二个", "二番目", "2つ目". */
export const UNSPACED_ORDINALS: ReadonlyArray<readonly [string, 'last' | number]> = [
  ...['一1', '二2', '三3', '四4', '五5'].map(
    (digits, at) => [`第[${digits}]|[${digits}](?:番目|つ目|個目|番)`, at] as const
  ),
  ['最初', 0],
  ['最后|最後', 'last']
]

export const NUMBERS: ReadonlyArray<readonly [string, number]> = [
  ['1|one|eins|un|uno|один|واحد|一', 0],
  ['2|two|zwei|deux|dos|due|два|اثنان|二', 1],
  ['3|three|drei|trois|tres|tre|три|ثلاثة|三', 2],
  ['4|four|vier|quatre|cuatro|quattro|четыре|أربعة|四', 3],
  ['5|five|fünf|cinq|cinco|cinque|пять|خمسة|五', 4]
]

/** "option 2", "nummer zwei", "选项二": the number is a position for sure. */
export const NUMBERED =
  'option|number|choice|answer|nummer|antwort|numéro|réponse|choix|opción|número|respuesta|opzione|numero|scelta|risposta|вариант|номер|رقم|选项|選項|選択肢|オプション'

/** Words that turn something down. Never needed to refuse an option (any unknown word does): they
 *  tell a bare "no" from an answer of the user's own, and an option that is itself a refusal. */
export const REFUSALS = new Set(
  [
    'no nope nah not never neither nor none nothing without except cancel stop abort refuse reject deny negative wait skip',
    'nein nee nicht nichts nie niemals kein keine keinen keinem keiner keines weder ohne außer statt anstatt abbrechen stopp',
    'non ne pas jamais aucun aucune ni sans sauf annule annuler annulez arrête arrêtez',
    'nunca jamás ningún ninguno ninguna tampoco nada sin salvo excepto cancela cancelar mai niente nessuno annulla annullare',
    'не нет ни никогда нельзя без кроме отмена отмени отменить стоп',
    'لا ليس ليست لن لم بدون إلغاء',
    'não nem niet geen nej inte ikke'
  ]
    .join(' ')
    .split(' ')
)
export const UNSPACED_REFUSAL = /[不别別勿没沒莫]|取消|ない|なく|ません|いいえ|やめ|だめ|ダメ|駄目|違う|嫌|キャンセル/
