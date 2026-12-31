/**
 * Which language a sentence is in, read off its script or its everyday words: no speech engine Voice Chat
 * uses reports it on every route. A guess, only good enough to pick the language of the app's own spoken
 * lines ("One moment."). Never decide with it what is sent, kept, handed off or cancelled.
 */
export type SpokenLanguage = 'ar' | 'de' | 'en' | 'es' | 'fr' | 'it' | 'ja' | 'ru' | 'zh' | 'zh-hant'

const wordSet = (words: string) => new Set(words.split(' '))

/** Everyday words, also the ones other languages share: a word in two lists speaks for neither. Split at
 *  apostrophes ("qu'est" is "qu", "est"). */
const COMMON_WORDS: ReadonlyArray<readonly [SpokenLanguage, ReadonlySet<string>]> = [
  [
    'en',
    wordSet(
      'the a an is are am was were be been i me my mine we us our you your he him his she her it its they them their this that these those what which who when where why how can could will would should must do does did don have has had ll re ve of and or but if then to for from with without about at by on off in into up down out over under near not no yes please there here any some all more much many than now next last today tomorrow tonight yesterday right get give tell show find make turn open close play stop start run send write read call remind set add delete check look let take put need want one two three four five ten new file'
    )
  ],
  [
    'de',
    wordSet(
      'der die das den dem des ein eine einen einem einer eines kein keine keinen ist sind war waren wird werden wurde hat habe haben hast hatte bin bist sein seine kann kannst können könntest soll sollte muss will willst möchte brauche ich du er sie es wir ihr mich mir dich dir uns euch ihm ihn ihnen mein meine meinen meiner meinem dein deine deinen deiner was wer wie wo wann warum wieso welche welcher welches welchen wohin nicht nichts noch nur auch aber und oder wenn dass weil ob als in im ins an am auf aus bei beim bis durch für gegen mit nach ohne über um unter von vom vor zu zum zur zwischen so sehr schon mal bitte danke ja nein heute morgen gestern jetzt hier da dann alle alles diese diesen dieser mehr viel viele etwas gibt gib geht mach mache zeig zeige sag such suche finde stell stelle setz öffne schließe schreib schreibe schick schicke lies spiel spiele starte ruf erinnere lösche hol bestell buche reserviere übersetze erkläre zwei drei vier fünf sechs sieben zehn uhr minuten stunden datei neue neuen letzte letzten wetter nachrichten'
    )
  ],
  [
    'es',
    wordSet(
      'el la los las un una unos unas lo al del de y e o pero que qué quién cuál cuáles cuándo cuánto cuánta cuántos cuántas dónde cómo cuando donde como por para con sin en entre sobre hasta desde es son está están estoy estás ser soy eres hay ha he has han tengo tiene tienes puedo puedes puede podrías quiero quieres necesito me mi mis te tu tus se su sus nos yo tú él ella esto este esta estos estas eso ese esa aquí ahora hoy mañana ayer luego ya no sí si más menos muy mucho todo todos toda todas otra otro algo nada también solo favor gracias a va dame dime haz hazme pon ponme busca abre cierra muestra muéstrame enséñame manda envía escribe lee llama añade borra crea resume explica explícame traduce recuérdame reserva pide apaga cambia dos tres cuatro cinco seis siete diez minutos hora horas archivo último últimos correo día días semana tiempo'
    )
  ],
  [
    'fr',
    wordSet(
      'le la les l un une des du de d au aux et ou mais est es sont suis êtes a ai as avez ont ce cet cette ces c ça il elle on je j tu nous vous ils elles me moi te toi se lui leur mon ma mes ton ta tes son sa ses notre votre qui que qu quoi quel quelle quels quelles où quand comment combien pourquoi dans sur sous avec sans pour par en entre vers chez ne n pas plus moins très bien aussi encore maintenant aujourd hui demain hier ici là si tout tous toute toutes peux peut pouvez pourrais veux voudrais fais fait faire va vais dis donne montre affiche ouvre ferme mets lance relance lis écris envoie ajoute supprime résume cherche trouve explique traduis rappelle réserve commande joue corrige deux trois quatre cinq six sept dix minutes heure heures fichier dernier derniers prochain plaît semaine'
    )
  ],
  [
    'it',
    wordSet(
      'il lo la i gli le l un uno una dei degli delle del dello della dell di d da dal dalla dall in nel nella nell nei su sul sulla sull con per tra fra a al alla ai alle all e ed o ma che chi cosa cos quale quali qual quando quanto quanta quanti quante dove come perché è sono sei era ho hai ha hanno posso puoi può potresti voglio vorrei vuoi devo mi me ti si ci c vi ne mio mia miei mie tuo tua suo sua questo questa questi queste quello quella non no sì se più meno molto anche ancora solo tutto tutti tutte altro altra ora adesso oggi domani ieri stasera qui favore grazie dammi dimmi fammi mostra mostrami apri chiudi cerca trova manda invia scrivi leggi leggimi chiama aggiungi cancella crea riassumi spiega spiegami traduci ricordami prenota metti spegni fai fa due tre quattro cinque sette dieci minuti ore file ultimi ultime prossimo nuovo nuova tempo'
    )
  ]
]

/** Neighbours the app has no lines in: Portuguese, Dutch, Scandinavian, Polish, Turkish, Catalan, Romanian. */
const OTHER_WORDS: ReadonlyArray<ReadonlySet<string>> = [
  wordSet(
    'o a os as um uma do da dos das no na nos nas ao pelo pela de e ou mas que quem qual quais quando quanto quantos onde como por para com sem em é são está estão não sim eu você vocês ele ela me meu minha seu sua isso isto este esta aqui agora hoje amanhã ontem mais muito também tem tenho pode podes quero preciso faz mostra abre apaga procura envia escreve lê liga vai reserva obrigado obrigada favor dois duas três cinco minutos horas que tempo fim semana mensagem'
  ),
  wordSet(
    'de het een en van is zijn niet ik je jij mij mijn wij we hij wat waar hoe wie wanneer waarom welke voor met naar op aan om uit bij te er deze dit dat die der kan kun kunt wil moet heeft hebben gaat doe zet zoek maak stuur open geef toon lees laat vandaag morgen gisteren nu alle over in of me twee drie vijf zeven uur nieuws bericht'
  ),
  wordSet(
    'och og att at det den er är en et ett jag jeg du inte ikke på för for med av af till til hur hvor hvordan vad hvad hva var när når kan min mitt som om i mig meg vem hvem blir ta skicka send läs'
  ),
  wordSet('nie jest się w z na do i co jak kiedy gdzie kto mi mój moje czy dla to tym jutro wczoraj dzisiaj proszę'),
  wordSet('bir ve için bana ne kim nasıl nerede kadar bu şu mı mi mu dün bugün yarın var yok lütfen'),
  wordSet(
    'el la els les l un una de del d i a al en per amb que què quina quin on és hi ha si us plau reserva dos aquest aquesta demà avui envia apaga obre'
  ),
  wordSet('un o la lui cu din de pe și în este ce cine unde când mesaj mâine pentru nu mi te rog')
]

/** Letters none of the languages above that have lines writes. */
const OTHER_LATIN = /[ãõąćęłńśźżğışåøőűřěčďťňșțđ]/u
/** Ukrainian, Belarusian, Serbian, Kazakh letters, and the hard sign where Russian has none. */
const OTHER_CYRILLIC = /[іїєґўјљњћџђѓќәғқңөұүһ]|ъ(?![еёюя])/u
/** Bulgarian and Ukrainian words Russian does not have. */
const OTHER_CYRILLIC_WORDS = wordSet(
  'какво ще съм сме моля това този тази утре днес къде кога колко коя защо няма искам благодаря можеш времето през намери изпрати прочети изгаси преведи разкажи намали извикай добави настрой спечели всички кой седем що хто вчора зараз чи як постав новини'
)
const OTHER_ARABIC = /[پچژگکیےٹڈڑں]/u

/** Characters Chinese never shares with Japanese: a sentence with one is Chinese, whatever came before. */
const ONLY_CHINESE =
  /[你您妳她们們这這吗嗎呢么麼怎哪谁请帮幫给气氣样樣说說对對时间间东车书买卖问见长发发经现动实开关听让从头话电边裡吧啊很把询订预约设闹钟删译单吃赢诉飞写诗测试释较两机票标题错页显]/u
/** Characters only Japanese writes this way. */
const ONLY_JAPANESE = /[気様図売読対円広駅県桜検関変帰実発経価楽覧応]/u
/** Characters only Traditional Chinese has. */
const TRADITIONAL =
  /[這個們來時說對會過還沒麼請幫嗎為國學開關點後裡邊訂聽讓從頭機話電車書買賣東員問間見長發經現樣動當實]/u

/** What it takes to be sure: one word can be a name, a letter can be in one. */
const SURE = 2

const count = (text: string, letters: RegExp) => text.match(letters)?.length ?? 0

function byScript(text: string, last: string): 'other' | null | SpokenLanguage {
  if (/[\p{Script=Hiragana}\p{Script=Katakana}]/u.test(text)) {
    return 'ja'
  }

  if (/\p{Script=Han}/u.test(text)) {
    if (ONLY_JAPANESE.test(text)) {
      return 'ja'
    }

    // "東京" is written the same in both: it goes on with the one spoken so far.
    if (!ONLY_CHINESE.test(text) && /^(?:ja|zh)/.test(last)) {
      return null
    }

    return TRADITIONAL.test(text) ? 'zh-hant' : 'zh'
  }

  if (/\p{Script=Cyrillic}/u.test(text)) {
    const neighbour = text.split(/[^\p{L}]+/u).some(word => OTHER_CYRILLIC_WORDS.has(word))

    return neighbour || OTHER_CYRILLIC.test(text) ? 'other' : 'ru'
  }

  if (/\p{Script=Arabic}/u.test(text)) {
    return OTHER_ARABIC.test(text) ? 'other' : 'ar'
  }

  return 'other'
}

function byWords(text: string, app: string): 'other' | null | SpokenLanguage {
  const words = text.split(/[^\p{L}\p{M}\p{N}]+/u)
  const hits = (known: ReadonlySet<string>) => words.filter(word => known.has(word)).length

  const scores: ['other' | SpokenLanguage, number][] = COMMON_WORDS.map(([language, known]) => [
    language,
    hits(known) + (language === 'es' && /[¿¡]/.test(text) ? SURE : 0)
  ])

  scores.push(['other', Math.max(...OTHER_WORDS.map(hits)) + (OTHER_LATIN.test(text) ? SURE : 0)])
  scores.sort((a, b) => b[1] - a[1])

  const [[language, most], [, next]] = scores

  // One word is enough for the app's own language; a tie says nothing.
  return most > next && (most >= SURE || language === app) ? language : null
}

/** The language of what was said, 'other' for one not listed, null when it does not say ("OK", a name).
 *  `app` is the interface's language, `last` the one spoken so far. */
export function spokenLanguage(said: string, app: string, last: string): 'other' | null | SpokenLanguage {
  const text = said.normalize('NFC').toLowerCase()
  const latin = count(text, /\p{Script=Latin}/gu)
  const foreign = count(text, /\p{L}/gu) - latin

  // A foreign word in a Latin sentence ("What does 猫 mean") does not make it one of that language.
  return foreign > 0 && latin <= 2 * foreign ? byScript(text, last) : byWords(text, app)
}
