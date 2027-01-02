import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

export interface RoutineAskCopy {
  /** The field's accessible name. */
  label: string
  placeholder: string
  /** Under the field, once there is more than one agent it could go to. */
  goesTo: (agent: string) => string
  /** Requests that fill the field, shown while there is no routine yet. */
  examples: readonly [string, string, string]
  noModel: string
  connectModel: string
  offline: (machine: string) => string
  /** The message that is sent: the person's own words after a label. The label must never count as their consent
   *  (approval/smart.py): tests/fixtures/routine_ask_wordings.json holds every language's for that check. */
  request: (text: string) => string
  /** Under the reply that created a routine: opens its page. */
  openRoutine: string
}

const copy: Record<BundledLocale, RoutineAskCopy> = {
  en: {
    label: 'Describe a routine',
    placeholder: 'Describe what should happen and when',
    goesTo: agent => `Opens a chat with ${agent}.`,
    examples: [
      'Every weekday at 8, summarize my unread mail',
      'Every Friday at 4 pm, list what I finished this week',
      'Tomorrow at 9, remind me to call the bank'
    ],
    noModel: 'No model is connected yet, so Hermes cannot read this. Your text stays here.',
    connectModel: 'Connect a model',
    offline: machine => `${machine} is not connected. Your text stays here: press Enter again once it is back.`,
    request: text => `Set up a routine: ${text}`,
    openRoutine: 'Open routine'
  },
  'pt-br': {
    label: 'Descreva uma rotina',
    placeholder: 'Descreva o que deve acontecer e quando',
    goesTo: agent => `Abre um chat com ${agent}.`,
    examples: [
      'Todos os dias úteis às 8, resuma os meus e-mails não lidos',
      'Toda sexta às 16, liste o que eu concluí nesta semana',
      'Amanhã às 9, lembre-me de ligar para o banco'
    ],
    noModel: 'Nenhum modelo está conectado ainda, então o Hermes não consegue ler isto. O seu texto fica aqui.',
    connectModel: 'Conectar um modelo',
    offline: machine => `${machine} não está conectado. O seu texto fica aqui: aperte Enter de novo quando voltar.`,
    request: text => `Configurar uma rotina: ${text}`,
    openRoutine: 'Abrir rotina'
  },
  de: {
    label: 'Routine beschreiben',
    placeholder: 'Beschreibe, was wann passieren soll',
    goesTo: agent => `Öffnet einen Chat mit ${agent}.`,
    examples: [
      'Jeden Werktag um 8 Uhr meine ungelesenen E-Mails zusammenfassen',
      'Jeden Freitag um 16 Uhr auflisten, was ich diese Woche geschafft habe',
      'Morgen um 9 Uhr an den Anruf bei der Bank erinnern'
    ],
    noModel: 'Es ist noch kein Modell verbunden, daher kann Hermes das nicht lesen. Dein Text bleibt hier.',
    connectModel: 'Modell verbinden',
    offline: machine => `${machine} ist nicht verbunden. Dein Text bleibt hier: Drücke erneut die Eingabetaste, sobald die Verbindung wieder da ist.`,
    request: text => `Richte eine Routine ein: ${text}`,
    openRoutine: 'Routine öffnen'
  },
  es: {
    label: 'Describir una rutina',
    placeholder: 'Describe qué debe pasar y cuándo',
    goesTo: agent => `Abre un chat con ${agent}.`,
    examples: [
      'Cada día laborable a las 8, resume mi correo sin leer',
      'Cada viernes a las 16:00, enumera lo que terminé esta semana',
      'Mañana a las 9, recuérdame llamar al banco'
    ],
    noModel: 'Todavía no hay ningún modelo conectado, así que Hermes no puede leer esto. Tu texto se queda aquí.',
    connectModel: 'Conectar un modelo',
    offline: machine => `${machine} no está conectado. Tu texto se queda aquí: pulsa Intro de nuevo cuando vuelva.`,
    request: text => `Configura una rutina: ${text}`,
    openRoutine: 'Abrir rutina'
  },
  fr: {
    label: 'Décrire une routine',
    placeholder: 'Décrivez ce qui doit se passer et quand',
    goesTo: agent => `Ouvre une discussion avec ${agent}.`,
    examples: [
      'Chaque jour de semaine à 8 h, résume mes e-mails non lus',
      'Chaque vendredi à 16 h, liste ce que j’ai terminé cette semaine',
      'Demain à 9 h, rappelle-moi d’appeler la banque'
    ],
    noModel: 'Aucun modèle n’est encore connecté, Hermes ne peut donc pas lire ceci. Votre texte reste ici.',
    connectModel: 'Connecter un modèle',
    offline: machine => `${machine} n’est pas connecté. Votre texte reste ici : appuyez de nouveau sur Entrée une fois la connexion rétablie.`,
    request: text => `Crée une routine : ${text}`,
    openRoutine: 'Ouvrir la routine'
  },
  ja: {
    label: 'ルーティンを説明',
    placeholder: '何をいつ行うかを書いてください',
    goesTo: agent => `${agent}とのチャットを開きます。`,
    examples: [
      '平日の朝8時に未読メールを要約して',
      '毎週金曜の16時に今週終えたことを一覧にして',
      '明日の9時に銀行へ電話するようリマインドして'
    ],
    noModel: 'まだモデルが接続されていないため、Hermes はこれを読めません。入力した内容はここに残ります。',
    connectModel: 'モデルを接続',
    offline: machine => `${machine}に接続されていません。入力した内容はここに残ります。接続が戻ったらもう一度 Enter を押してください。`,
    request: text => `ルーティンを設定して：${text}`,
    openRoutine: 'ルーティンを開く'
  },
  ru: {
    label: 'Описать регулярную задачу',
    placeholder: 'Опишите, что и когда должно происходить',
    goesTo: agent => `Откроется чат с агентом ${agent}.`,
    examples: [
      'Каждый будний день в 8:00 присылай сводку непрочитанной почты',
      'Каждую пятницу в 16:00 перечисляй, что я сделал за неделю',
      'Завтра в 9:00 напомни позвонить в банк'
    ],
    noModel: 'Модель ещё не подключена, поэтому Hermes не может это прочитать. Текст останется здесь.',
    connectModel: 'Подключить модель',
    offline: machine => `${machine}: нет подключения. Текст останется здесь. Нажмите Enter ещё раз, когда связь восстановится.`,
    request: text => `Настрой регулярную задачу: ${text}`,
    openRoutine: 'Открыть задачу'
  },
  zh: {
    label: '描述例行任务',
    placeholder: '描述要做什么、什么时候做',
    goesTo: agent => `将打开与 ${agent} 的对话。`,
    examples: [
      '每个工作日早上 8 点，总结我的未读邮件',
      '每周五下午 4 点，列出我本周完成的事情',
      '明天 9 点，提醒我给银行打电话'
    ],
    noModel: '尚未连接模型，Hermes 无法读取这段文字。你输入的内容会保留在这里。',
    connectModel: '连接模型',
    offline: machine => `${machine} 未连接。你输入的内容会保留在这里，恢复连接后请再按一次 Enter。`,
    request: text => `设置一个例行任务：${text}`,
    openRoutine: '打开例行任务'
  },
  'zh-hant': {
    label: '描述例行任務',
    placeholder: '描述要做什麼、什麼時候做',
    goesTo: agent => `將開啟與 ${agent} 的對話。`,
    examples: [
      '每個工作日早上 8 點，總結我的未讀郵件',
      '每週五下午 4 點，列出我本週完成的事情',
      '明天 9 點，提醒我打電話給銀行'
    ],
    noModel: '尚未連接模型，Hermes 無法讀取這段文字。你輸入的內容會保留在這裡。',
    connectModel: '連接模型',
    offline: machine => `${machine} 未連線。你輸入的內容會保留在這裡，恢復連線後請再按一次 Enter。`,
    request: text => `設定一個例行任務：${text}`,
    openRoutine: '開啟例行任務'
  },
  ar: {
    label: 'وصف مهمة روتينية',
    placeholder: 'صف ما الذي يجب أن يحدث ومتى',
    goesTo: agent => `يفتح محادثة مع ${agent}.`,
    examples: [
      'كل يوم عمل في الساعة 8، لخّص بريدي غير المقروء',
      'كل يوم جمعة في الساعة 4 مساءً، اذكر ما أنجزته هذا الأسبوع',
      'غدًا في الساعة 9، ذكّرني بالاتصال بالبنك'
    ],
    noModel: 'لا يوجد نموذج متصل بعد، لذلك لا يستطيع Hermes قراءة هذا. يبقى نصك هنا.',
    connectModel: 'توصيل نموذج',
    offline: machine => `${machine} غير متصل. يبقى نصك هنا: اضغط Enter مرة أخرى عند عودة الاتصال.`,
    request: text => `أعدّ لي مهمة روتينية: ${text}`,
    openRoutine: 'فتح المهمة الروتينية'
  }
}

export const routineAskCopy = redesignCopy('routineAsk', copy)

export function useRoutineAskCopy(): RoutineAskCopy {
  return routineAskCopy(useI18n().locale)
}
