import { type BundledLocale, isBundledLocale } from '@/i18n'
import type { DarkVariant } from '@/themes/precision-studio'

export interface PrecisionStudioCopy {
  styleLabel: string
  portalLabel: string
  precisionStudioLabel: string
  darkContrastLabel: string
  variants: Record<DarkVariant, string>
  baseColorLabel: string
  baseColorDesc: string
  customBaseColor: string
  resetBaseColor: string
  swatches: Record<string, string>
}

const COPY: Record<BundledLocale, PrecisionStudioCopy> = {
  en: {
    styleLabel: 'Surface style',
    portalLabel: 'Portal',
    precisionStudioLabel: 'Precision Studio',
    darkContrastLabel: 'Dark contrast',
    variants: { default: 'Default', dimmed: 'Dimmed', 'high-contrast': 'High contrast' },
    baseColorLabel: 'Base colour',
    baseColorDesc: 'Derives neutral surfaces from one colour while keeping elevation and contrast accessible.',
    customBaseColor: 'Custom base colour',
    resetBaseColor: 'Reset',
    swatches: {
      slate: 'Slate',
      graphite: 'Graphite',
      'warm-stone': 'Warm stone',
      pine: 'Pine',
      indigo: 'Indigo',
      plum: 'Plum'
    }
  },
  zh: {
    styleLabel: '界面风格',
    portalLabel: 'Portal',
    precisionStudioLabel: 'Precision Studio',
    darkContrastLabel: '深色对比度',
    variants: { default: '默认', dimmed: '柔和暗色', 'high-contrast': '高对比度' },
    baseColorLabel: '基底色',
    baseColorDesc: '从单一颜色派生中性界面层级，同时保持层次清晰和无障碍对比度。',
    customBaseColor: '自定义基底色',
    resetBaseColor: '重置',
    swatches: {
      slate: '板岩蓝灰',
      graphite: '石墨灰',
      'warm-stone': '暖石灰',
      pine: '松绿灰',
      indigo: '靛蓝灰',
      plum: '梅紫灰'
    }
  },
  'zh-hant': {
    styleLabel: '介面風格',
    portalLabel: 'Portal',
    precisionStudioLabel: 'Precision Studio',
    darkContrastLabel: '深色對比度',
    variants: { default: '預設', dimmed: '柔和暗色', 'high-contrast': '高對比度' },
    baseColorLabel: '基底色',
    baseColorDesc: '從單一顏色派生中性介面層級，同時維持清晰層次與無障礙對比度。',
    customBaseColor: '自訂基底色',
    resetBaseColor: '重設',
    swatches: {
      slate: '板岩藍灰',
      graphite: '石墨灰',
      'warm-stone': '暖石灰',
      pine: '松綠灰',
      indigo: '靛藍灰',
      plum: '梅紫灰'
    }
  },
  ja: {
    styleLabel: 'サーフェススタイル',
    portalLabel: 'Portal',
    precisionStudioLabel: 'Precision Studio',
    darkContrastLabel: 'ダークコントラスト',
    variants: { default: '標準', dimmed: 'ディム', 'high-contrast': 'ハイコントラスト' },
    baseColorLabel: 'ベースカラー',
    baseColorDesc: '1色からニュートラルな階層を生成し、標高とコントラストを自動で保ちます。',
    customBaseColor: 'カスタムベースカラー',
    resetBaseColor: 'リセット',
    swatches: {
      slate: 'スレート',
      graphite: 'グラファイト',
      'warm-stone': 'ウォームストーン',
      pine: 'パイン',
      indigo: 'インディゴ',
      plum: 'プラム'
    }
  },
  ar: {
    styleLabel: 'نمط السطح',
    portalLabel: 'Portal',
    precisionStudioLabel: 'Precision Studio',
    darkContrastLabel: 'تباين الوضع الداكن',
    variants: { default: 'افتراضي', dimmed: 'خافت', 'high-contrast': 'تباين عالٍ' },
    baseColorLabel: 'اللون الأساسي',
    baseColorDesc: 'يشتق تدرج الأسطح المحايدة من لون واحد مع الحفاظ على التباين والوضوح.',
    customBaseColor: 'لون أساسي مخصص',
    resetBaseColor: 'إعادة ضبط',
    swatches: {
      slate: 'أردوازي',
      graphite: 'جرافيت',
      'warm-stone': 'حجر دافئ',
      pine: 'صنوبر',
      indigo: 'نيلي',
      plum: 'برقوقي'
    }
  },
  ru: {
    styleLabel: 'Стиль поверхностей',
    portalLabel: 'Portal',
    precisionStudioLabel: 'Precision Studio',
    darkContrastLabel: 'Контраст тёмной темы',
    variants: { default: 'Обычный', dimmed: 'Приглушённый', 'high-contrast': 'Высокий контраст' },
    baseColorLabel: 'Базовый цвет',
    baseColorDesc: 'Выводит нейтральную палитру из одного цвета, сохраняя иерархию и доступный контраст.',
    customBaseColor: 'Свой базовый цвет',
    resetBaseColor: 'Сбросить',
    swatches: {
      slate: 'Сланец',
      graphite: 'Графит',
      'warm-stone': 'Тёплый камень',
      pine: 'Хвоя',
      indigo: 'Индиго',
      plum: 'Слива'
    }
  },
  fr: {
    styleLabel: 'Style de surface',
    portalLabel: 'Portal',
    precisionStudioLabel: 'Precision Studio',
    darkContrastLabel: 'Contraste sombre',
    variants: { default: 'Par défaut', dimmed: 'Tamisé', 'high-contrast': 'Contraste élevé' },
    baseColorLabel: 'Couleur de base',
    baseColorDesc: 'Dérive les surfaces neutres d’une seule couleur tout en garantissant hiérarchie et contraste.',
    customBaseColor: 'Couleur de base personnalisée',
    resetBaseColor: 'Réinitialiser',
    swatches: {
      slate: 'Ardoise',
      graphite: 'Graphite',
      'warm-stone': 'Pierre chaude',
      pine: 'Pin',
      indigo: 'Indigo',
      plum: 'Prune'
    }
  },
  de: {
    styleLabel: 'Oberflächenstil',
    portalLabel: 'Portal',
    precisionStudioLabel: 'Precision Studio',
    darkContrastLabel: 'Dunkelkontrast',
    variants: { default: 'Standard', dimmed: 'Gedimmt', 'high-contrast': 'Hoher Kontrast' },
    baseColorLabel: 'Basisfarbe',
    baseColorDesc: 'Leitet neutrale Flächen aus einer Farbe ab und hält Höhe und Kontrast barrierefrei.',
    customBaseColor: 'Eigene Basisfarbe',
    resetBaseColor: 'Zurücksetzen',
    swatches: {
      slate: 'Schiefer',
      graphite: 'Graphit',
      'warm-stone': 'Warmer Stein',
      pine: 'Kiefer',
      indigo: 'Indigo',
      plum: 'Pflaume'
    }
  },
  es: {
    styleLabel: 'Estilo de superficie',
    portalLabel: 'Portal',
    precisionStudioLabel: 'Precision Studio',
    darkContrastLabel: 'Contraste oscuro',
    variants: { default: 'Predeterminado', dimmed: 'Atenuado', 'high-contrast': 'Alto contraste' },
    baseColorLabel: 'Color base',
    baseColorDesc: 'Deriva las superficies neutras de un color manteniendo elevación y contraste accesibles.',
    customBaseColor: 'Color base personalizado',
    resetBaseColor: 'Restablecer',
    swatches: {
      slate: 'Pizarra',
      graphite: 'Grafito',
      'warm-stone': 'Piedra cálida',
      pine: 'Pino',
      indigo: 'Índigo',
      plum: 'Ciruela'
    }
  }
}

export function precisionStudioCopy(locale: string): PrecisionStudioCopy {
  return COPY[isBundledLocale(locale) ? locale : 'en']
}
