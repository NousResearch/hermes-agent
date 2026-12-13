import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

interface StatusBarCopy {
  collapse: string
  open: string
  /** The bar's right-click row that puts dragged chips back in their shipped order. */
  resetOrder: string
  /** Read to a screen reader on a focused chip: how to move it with the keyboard. */
  reorderInstructions: string
}

const copy = {
  en: {
    collapse: 'Collapse status bar',
    open: 'Open status bar',
    resetOrder: 'Reset order',
    reorderInstructions:
      'To move this item, press Space or Enter. Use the arrow keys to move it, Space or Enter to drop it, or Escape to cancel.'
  },
  fr: {
    collapse: 'Réduire la barre d’état',
    open: 'Ouvrir la barre d’état',
    resetOrder: 'Réinitialiser l’ordre',
    reorderInstructions:
      'Pour déplacer cet élément, appuyez sur Espace ou Entrée. Utilisez les flèches pour le déplacer, Espace ou Entrée pour le déposer, ou Échap pour annuler.'
  },
  de: {
    collapse: 'Statusleiste einklappen',
    open: 'Statusleiste öffnen',
    resetOrder: 'Reihenfolge zurücksetzen',
    reorderInstructions:
      'Drücken Sie Leertaste oder Eingabe, um dieses Element zu verschieben. Mit den Pfeiltasten verschieben, mit Leertaste oder Eingabe ablegen, mit Escape abbrechen.'
  },
  es: {
    collapse: 'Contraer la barra de estado',
    open: 'Abrir la barra de estado',
    resetOrder: 'Restablecer orden',
    reorderInstructions:
      'Para mover este elemento, pulsa Espacio o Intro. Usa las flechas para moverlo, Espacio o Intro para soltarlo, o Escape para cancelar.'
  },
  ja: {
    collapse: 'ステータスバーを折りたたむ',
    open: 'ステータスバーを開く',
    resetOrder: '並び順をリセット',
    reorderInstructions:
      'この項目を移動するには Space または Enter を押します。矢印キーで移動し、Space または Enter で配置、Escape でキャンセルします。'
  },
  zh: {
    collapse: '收起状态栏',
    open: '打开状态栏',
    resetOrder: '重置顺序',
    reorderInstructions: '按空格键或回车键移动此项。使用方向键移动，按空格键或回车键放下，按 Esc 取消。'
  },
  'zh-hant': {
    collapse: '收合狀態列',
    open: '開啟狀態列',
    resetOrder: '重設順序',
    reorderInstructions: '按空白鍵或 Enter 鍵移動此項目。使用方向鍵移動，按空白鍵或 Enter 鍵放下，按 Esc 取消。'
  },
  ru: {
    collapse: 'Свернуть строку состояния',
    open: 'Открыть строку состояния',
    resetOrder: 'Сбросить порядок',
    reorderInstructions:
      'Чтобы переместить этот элемент, нажмите Пробел или Enter. Перемещайте его стрелками, отпустите Пробелом или Enter, отмените клавишей Escape.'
  },
  ar: {
    collapse: 'طي شريط الحالة',
    open: 'فتح شريط الحالة',
    resetOrder: 'إعادة تعيين الترتيب',
    reorderInstructions:
      'لنقل هذا العنصر، اضغط على مسافة أو Enter. استخدم مفاتيح الأسهم لنقله، ومسافة أو Enter لإفلاته، أو Escape للإلغاء.'
  },
  pl: {
    collapse: 'Zwiń pasek stanu',
    open: 'Otwórz pasek stanu',
    resetOrder: 'Resetuj kolejność',
    reorderInstructions:
      'Aby przenieść tę pozycję, naciśnij Space lub Enter. Używaj klawiszy strzałek, aby ją przesuwać, Space lub Enter, aby upuścić, lub Escape, aby anulować.'
  }
} satisfies Record<BundledLocale, StatusBarCopy>

export const portalStatusBarCopy = redesignCopy('portalStatusBar', copy)

export function usePortalStatusBarCopy(): StatusBarCopy {
  const { locale } = useI18n()

  return portalStatusBarCopy(locale)
}
