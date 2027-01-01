import type { BundledLocale } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

const copy = {
  en: {
    chooseModel: 'Choose a model for this chat',
    locked: 'Set by your administrator, so it can’t be changed here.',
    notKept: 'That machine didn’t keep the change. This is its current value.',
    newChatsDefault: 'Change the default for new chats',
    onlyThisChat: 'Only this chat changes.',
    openInSettings: 'Open in Settings'
  },
  fr: {
    chooseModel: 'Choisir un modèle pour cette discussion',
    locked: 'Défini par votre administrateur : non modifiable ici.',
    notKept: 'Cette machine n’a pas conservé la modification. Voici sa valeur actuelle.',
    newChatsDefault: 'Modifier le modèle par défaut des nouvelles discussions',
    onlyThisChat: 'Seule cette discussion change.',
    openInSettings: 'Ouvrir dans Réglages'
  },
  de: {
    chooseModel: 'Modell für diesen Chat wählen',
    locked: 'Von Ihrem Administrator festgelegt und hier nicht änderbar.',
    notKept: 'Dieser Rechner hat die Änderung nicht übernommen. Das ist der aktuelle Wert.',
    newChatsDefault: 'Standard für neue Chats ändern',
    onlyThisChat: 'Nur dieser Chat ändert sich.',
    openInSettings: 'In Einstellungen öffnen'
  },
  es: {
    chooseModel: 'Elegir un modelo para este chat',
    locked: 'Lo define tu administrador, así que no se puede cambiar aquí.',
    notKept: 'Esa máquina no guardó el cambio. Este es su valor actual.',
    newChatsDefault: 'Cambiar el predeterminado de los chats nuevos',
    onlyThisChat: 'Solo cambia este chat.',
    openInSettings: 'Abrir en Ajustes'
  },
  ja: {
    chooseModel: 'このチャットのモデルを選択',
    locked: '管理者が設定しているため、ここでは変更できません。',
    notKept: 'そのマシンでは変更が保存されませんでした。表示されているのは現在の値です。',
    newChatsDefault: '新しいチャットの既定を変更',
    onlyThisChat: '変わるのはこのチャットだけです。',
    openInSettings: '設定で開く'
  },
  zh: {
    chooseModel: '为此对话选择模型',
    locked: '由管理员设定，无法在此更改。',
    notKept: '那台机器没有保留此更改。当前显示的是它的实际值。',
    newChatsDefault: '更改新对话的默认模型',
    onlyThisChat: '仅更改此对话。',
    openInSettings: '在设置中打开'
  },
  'zh-hant': {
    chooseModel: '為此對話選擇模型',
    locked: '由管理員設定，無法在此變更。',
    notKept: '那台機器沒有保留此變更。目前顯示的是它的實際值。',
    newChatsDefault: '變更新對話的預設模型',
    onlyThisChat: '僅變更此對話。',
    openInSettings: '在設定中開啟'
  },
  ru: {
    chooseModel: 'Выбрать модель для этого чата',
    locked: 'Задано администратором, изменить здесь нельзя.',
    notKept: 'Этот компьютер не сохранил изменение. Показано его текущее значение.',
    newChatsDefault: 'Изменить модель по умолчанию для новых чатов',
    onlyThisChat: 'Изменится только этот чат.',
    openInSettings: 'Открыть в настройках'
  },
  'pt-br': {
    chooseModel: 'Escolher um modelo para este chat',
    locked: 'Definido pelo seu administrador, então não pode ser mudado aqui.',
    notKept: 'Esta máquina não manteve a mudança. Este é o valor atual.',
    newChatsDefault: 'Mudar o padrão para novos chats',
    onlyThisChat: 'Apenas este chat muda.',
    openInSettings: 'Abrir nas Configurações'
  },
  ar: {
    chooseModel: 'اختر نموذجًا لهذه المحادثة',
    locked: 'حدّده المسؤول، لذا لا يمكن تغييره هنا.',
    notKept: 'لم يحتفظ ذلك الجهاز بالتغيير. هذه قيمته الحالية.',
    newChatsDefault: 'تغيير النموذج الافتراضي للمحادثات الجديدة',
    onlyThisChat: 'تتغير هذه المحادثة فقط.',
    openInSettings: 'فتح في الإعدادات'
  }
} satisfies Record<BundledLocale, Record<string, string>>

export const settingDirectiveCopy = redesignCopy('settingDirective', copy)
