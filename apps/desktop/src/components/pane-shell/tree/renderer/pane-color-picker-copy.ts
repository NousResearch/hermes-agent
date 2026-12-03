import { type BundledLocale, isBundledLocale } from '@/i18n'

export interface PaneColorPickerCopy {
  advancedEntryAction: string
  advancedEntryDesc: string
  advancedEntryTitle: string
  customHexLabel: string
  customPickerLabel: string
  followTheme: string
  heading: string
  resetColors: string
  triggerLabel: (paneLabel: string) => string
}

const COPY: Record<BundledLocale, PaneColorPickerCopy> = {
  en: {
    heading: 'Panel colour',
    followTheme: 'Follow theme',
    customPickerLabel: 'Pick custom panel colour',
    customHexLabel: 'Custom panel colour hex',
    resetColors: 'Reset colours',
    triggerLabel: pane => `Panel colour for ${pane}`,
    advancedEntryTitle: 'Advanced: panel colours…',
    advancedEntryDesc: 'Open the layout editor to choose a surface colour for each panel.',
    advancedEntryAction: 'Edit panel colours'
  },
  zh: {
    heading: '面板颜色',
    followTheme: '跟随主题',
    customPickerLabel: '选择自定义面板颜色',
    customHexLabel: '自定义面板颜色十六进制值',
    resetColors: '重置颜色',
    triggerLabel: pane => `${pane} 面板颜色`,
    advancedEntryTitle: '高级：面板颜色…',
    advancedEntryDesc: '打开布局编辑器，为每个面板单独设置表面颜色。',
    advancedEntryAction: '编辑面板颜色'
  },
  'zh-hant': {
    heading: '面板顏色',
    followTheme: '跟隨主題',
    customPickerLabel: '選擇自訂面板顏色',
    customHexLabel: '自訂面板顏色十六進位值',
    resetColors: '重設顏色',
    triggerLabel: pane => `${pane} 面板顏色`,
    advancedEntryTitle: '進階：面板顏色…',
    advancedEntryDesc: '開啟版面編輯器，為每個面板單獨選擇表面顏色。',
    advancedEntryAction: '編輯面板顏色'
  },
  ja: {
    heading: 'パネルカラー',
    followTheme: 'テーマに従う',
    customPickerLabel: 'カスタムパネルカラーを選択',
    customHexLabel: 'カスタムカラー HEX',
    resetColors: 'カラーをリセット',
    triggerLabel: pane => `${pane}のパネルカラー`,
    advancedEntryTitle: '詳細：パネルカラー…',
    advancedEntryDesc: 'レイアウトエディターを開いて各パネルの表面色を設定します。',
    advancedEntryAction: 'パネルカラーを編集'
  },
  ar: {
    heading: 'لون اللوحة',
    followTheme: 'اتباع السمة',
    customPickerLabel: 'اختر لونًا مخصصًا للوحة',
    customHexLabel: 'رمز HEX للون اللوحة',
    resetColors: 'إعادة تعيين الألوان',
    triggerLabel: pane => `لون لوحة ${pane}`,
    advancedEntryTitle: 'متقدم: ألوان اللوحات…',
    advancedEntryDesc: 'افتح محرر التخطيط لاختيار لون سطح لكل لوحة.',
    advancedEntryAction: 'تعديل ألوان اللوحات'
  },
  de: {
    heading: 'Panelfarbe',
    followTheme: 'Theme folgen',
    customPickerLabel: 'Eigene Panelfarbe wählen',
    customHexLabel: 'Hex-Farbcode für Panel',
    resetColors: 'Farben zurücksetzen',
    triggerLabel: pane => `Panelfarbe für ${pane}`,
    advancedEntryTitle: 'Erweitert: Panelfarben…',
    advancedEntryDesc: 'Öffnet den Layout-Editor, um pro Panel eine eigene Oberflächenfarbe zu wählen.',
    advancedEntryAction: 'Panelfarben bearbeiten'
  },
  es: {
    heading: 'Color del panel',
    followTheme: 'Seguir el tema',
    customPickerLabel: 'Elegir color personalizado del panel',
    customHexLabel: 'Código hex del panel',
    resetColors: 'Restablecer colores',
    triggerLabel: pane => `Color del panel ${pane}`,
    advancedEntryTitle: 'Avanzado: colores de paneles…',
    advancedEntryDesc: 'Abre el editor de diseño para elegir un color de superficie para cada panel.',
    advancedEntryAction: 'Editar colores'
  },
  fr: {
    heading: 'Couleur du panneau',
    followTheme: 'Suivre le thème',
    customPickerLabel: 'Choisir une couleur personnalisée',
    customHexLabel: 'Code hexadécimal du panneau',
    resetColors: 'Réinitialiser les couleurs',
    triggerLabel: pane => `Couleur du panneau ${pane}`,
    advancedEntryTitle: 'Avancé : couleurs des panneaux…',
    advancedEntryDesc: 'Ouvre l’éditeur de disposition pour choisir une couleur de surface par panneau.',
    advancedEntryAction: 'Modifier les couleurs'
  },
  ru: {
    heading: 'Цвет панели',
    followTheme: 'Как в теме',
    customPickerLabel: 'Выбрать свой цвет панели',
    customHexLabel: 'HEX-код цвета панели',
    resetColors: 'Сбросить цвета',
    triggerLabel: pane => `Цвет панели «${pane}»`,
    advancedEntryTitle: 'Дополнительно: цвета панелей…',
    advancedEntryDesc: 'Открывает редактор раскладки для выбора цвета поверхности каждой панели.',
    advancedEntryAction: 'Настроить цвета'
  }
}

export function paneColorPickerCopy(locale: string): PaneColorPickerCopy {
  return COPY[isBundledLocale(locale) ? locale : 'en']
}
