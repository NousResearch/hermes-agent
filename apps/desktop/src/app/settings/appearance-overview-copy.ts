import type { BundledLocale } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

interface AppearanceOverviewCopy {
  intro: string
  reading: string
  size: string
  sizeDescription: string
  defaultBadge: string
  languageDescription: string
  tips: string
  tipsDescription: string
  artwork: string
  artworkDescription: string
  artworkDisabledNote: string
  switchToPortal: string
  advancedDescription: string
  contrastLowBadge: string
  contrastLowTooltip: string
  contrastUnverifiableBadge: string
  contrastUnverifiableTooltip: string
}

const COPY: Record<BundledLocale, AppearanceOverviewCopy> = {
  en: {
    intro: 'Choose how Hermes looks. The basics are below; everything else lives in Advanced.',
    reading: 'Reading & display',
    size: 'Text size',
    sizeDescription: 'Scales chat text and the composer.',
    defaultBadge: 'Default',
    languageDescription: 'Interface language. Chats stay in whatever language you write.',
    tips: 'Tips & guided tours',
    tipsDescription: 'Occasional hints while you learn the app. Turns off after 30 days.',
    artwork: 'Background artwork',
    artworkDescription: 'Paints an artwork behind the app. Off leaves the plain background and its grain.',
    artworkDisabledNote: 'Background artwork is only available on the default Portal theme.',
    switchToPortal: 'Switch to Portal',
    advancedDescription: 'Themes, scale, fonts, chat details and window layout',
    contrastLowBadge: 'Low contrast',
    contrastLowTooltip: 'Some colors in this custom theme fall below WCAG AA contrast (4.5:1 text / 3:1 UI).',
    contrastUnverifiableBadge: 'Unverified',
    contrastUnverifiableTooltip: 'Includes custom CSS or colors whose contrast cannot be verified automatically.'
  },
  zh: {
    intro: '选择 Hermes 的外观。下方是基本选项，其他设置都在「高级」中。',
    reading: '阅读与显示', size: '文字大小',
    sizeDescription: '调整对话文字和消息输入框的大小。',
    defaultBadge: '默认',
    languageDescription: '界面语言。对话仍使用你输入的语言。',
    tips: '提示与引导导览', tipsDescription: '在熟悉应用时偶尔显示提示。30 天后自动关闭。',
    artwork: '背景图案',
    artworkDescription: '在应用背景中显示图案。关闭后只保留纯色背景和颗粒质感。',
    artworkDisabledNote: '背景图案仅在默认的 Portal 主题中可用。',
    switchToPortal: '切换到 Portal',
    advancedDescription: '主题、缩放、字体、对话细节和窗口布局',
    contrastLowBadge: '低对比度',
    contrastLowTooltip: '此自定义主题中的部分颜色低于 WCAG AA 对比度标准（文本 4.5:1 / 界面 3:1）。',
    contrastUnverifiableBadge: '未验证',
    contrastUnverifiableTooltip: '包含自定义 CSS 或无法自动验证对比度的颜色。'
  },
  'zh-hant': {
    intro: '選擇 Hermes 的外觀。下方是基本選項，其他設定都在「進階」中。',
    reading: '閱讀與顯示', size: '文字大小',
    sizeDescription: '調整對話文字和訊息輸入框的大小。',
    defaultBadge: '預設',
    languageDescription: '介面語言。對話仍使用你輸入的語言。',
    tips: '提示與導覽', tipsDescription: '熟悉應用程式時偶爾顯示提示。30 天後自動關閉。',
    artwork: '背景圖案',
    artworkDescription: '在應用程式背景中顯示圖案。關閉後只保留純色背景和顆粒質感。',
    artworkDisabledNote: '背景圖案僅在預設的 Portal 主題中可用。',
    switchToPortal: '切換到 Portal',
    advancedDescription: '主題、縮放、字型、對話細節和視窗版面配置',
    contrastLowBadge: '低對比度',
    contrastLowTooltip: '此自訂主題中的部分顏色低於 WCAG AA 對比度標準（文字 4.5:1 / 介面 3:1）。',
    contrastUnverifiableBadge: '未驗證',
    contrastUnverifiableTooltip: '包含自訂 CSS 或無法自動驗證對比度的顏色。'
  },
  ja: {
    intro: 'Hermes の外観を選びます。基本設定は以下に、その他の設定は「詳細」にあります。',
    reading: '文字と表示', size: '文字サイズ',
    sizeDescription: 'チャットと入力欄の文字サイズを変更します。',
    defaultBadge: '標準',
    languageDescription: '画面の表示言語です。チャットは入力した言語のままです。',
    tips: 'ヒントとガイドツアー', tipsDescription: 'アプリに慣れるまで、ときどきヒントを表示します。30日後にオフになります。',
    artwork: '背景アートワーク',
    artworkDescription: 'アプリの背景にアートワークを表示します。オフにすると、無地の背景と粒状感だけになります。',
    artworkDisabledNote: '背景アートワークは既定の Portal テーマでのみ利用できます。',
    switchToPortal: 'Portal に切り替える',
    advancedDescription: 'テーマ、拡大率、フォント、チャットの詳細、ウィンドウの配置',
    contrastLowBadge: '低コントラスト',
    contrastLowTooltip: 'このカスタムテーマの一部の色は WCAG AA コントラスト基準（テキスト 4.5:1 / UI 3:1）を下回っています。',
    contrastUnverifiableBadge: '未検証',
    contrastUnverifiableTooltip: 'カスタム CSS またはコントラストを自動検証できない色が含まれています。'
  },
  ar: {
    intro: 'اختر مظهر Hermes. الإعدادات الأساسية أدناه، والباقي ضمن الخيارات المتقدمة.',
    reading: 'القراءة والعرض', size: 'حجم النص',
    sizeDescription: 'يضبط حجم نص المحادثة ومحرر الرسائل.',
    defaultBadge: 'افتراضي',
    languageDescription: 'لغة الواجهة. تبقى المحادثات باللغة التي تكتب بها.',
    tips: 'نصائح وجولات إرشادية', tipsDescription: 'تلميحات من حين لآخر أثناء تعلّم التطبيق. تتوقف بعد 30 يومًا.',
    artwork: 'صورة الخلفية',
    artworkDescription: 'تعرض صورة فنية خلف التطبيق. عند الإيقاف تبقى الخلفية السادة وحبيباتها فقط.',
    artworkDisabledNote: 'صورة الخلفية متاحة فقط في سمة Portal الافتراضية.',
    switchToPortal: 'التبديل إلى Portal',
    advancedDescription: 'السمات والتكبير والخطوط وتفاصيل المحادثة وتخطيط النافذة',
    contrastLowBadge: 'تباين منخفض',
    contrastLowTooltip: 'بعض ألوان هذه السمة المخصصة أقل من معيار تباين WCAG AA ‏(4.5:1 للنص / 3:1 للواجهة).',
    contrastUnverifiableBadge: 'غير مُتحقَّق',
    contrastUnverifiableTooltip: 'تتضمن CSS مخصصًا أو ألوانًا لا يمكن التحقق من تباينها تلقائيًا.'
  },
  ru: {
    intro: 'Выберите внешний вид Hermes. Основные настройки ниже, остальные — в разделе «Дополнительно».',
    reading: 'Чтение и отображение', size: 'Размер текста',
    sizeDescription: 'Изменяет размер текста чата и поля ввода.',
    defaultBadge: 'Стандартный',
    languageDescription: 'Язык интерфейса. Чаты остаются на языке, на котором вы пишете.',
    tips: 'Подсказки и обучающие туры', tipsDescription: 'Редкие подсказки при знакомстве с приложением. Отключаются через 30 дней.',
    artwork: 'Фоновое изображение',
    artworkDescription: 'Показывает изображение за интерфейсом. Если выключить, останутся ровный фон и его зернистость.',
    artworkDisabledNote: 'Фоновое изображение доступно только в стандартной теме Portal.',
    switchToPortal: 'Переключиться на Portal',
    advancedDescription: 'Темы, масштаб, шрифты, детали чата и расположение окон',
    contrastLowBadge: 'Низкий контраст',
    contrastLowTooltip: 'Некоторые цвета этой темы ниже порога контрастности WCAG AA (4.5:1 для текста / 3:1 для интерфейса).',
    contrastUnverifiableBadge: 'Не проверено',
    contrastUnverifiableTooltip: 'Содержит пользовательский CSS или цвета, контрастность которых нельзя проверить автоматически.'
  },
  fr: {
    intro: 'Choisissez l’apparence de Hermes. Les réglages essentiels sont ci-dessous, les autres dans Avancé.',
    reading: 'Lecture et affichage', size: 'Taille du texte',
    sizeDescription: 'Ajuste le texte des conversations et de la saisie.',
    defaultBadge: 'Par défaut',
    languageDescription: 'Langue de l’interface. Les conversations restent dans la langue que vous utilisez.',
    tips: 'Astuces et visites guidées', tipsDescription: 'Des conseils occasionnels pour découvrir l’application. Désactivés après 30 jours.',
    artwork: 'Illustration d’arrière-plan',
    artworkDescription: 'Affiche une illustration derrière l’application. Désactivée, il reste le fond uni et son grain.',
    artworkDisabledNote: 'L’illustration d’arrière-plan n’est disponible que sur le thème Portal par défaut.',
    switchToPortal: 'Passer à Portal',
    advancedDescription: 'Thèmes, échelle, polices, détails des discussions et disposition des fenêtres',
    contrastLowBadge: 'Faible contraste',
    contrastLowTooltip: 'Certaines couleurs de ce thème personnalisé sont sous le seuil WCAG AA (4,5:1 texte / 3:1 interface).',
    contrastUnverifiableBadge: 'Non vérifié',
    contrastUnverifiableTooltip: 'Contient du CSS personnalisé ou des couleurs dont le contraste ne peut pas être vérifié automatiquement.'
  },
  de: {
    intro: 'Wähle das Aussehen von Hermes. Die Grundlagen stehen unten, alles Weitere unter Erweitert.',
    reading: 'Lesen und Anzeige', size: 'Textgröße',
    sizeDescription: 'Skaliert den Chattext und die Nachrichteneingabe.',
    defaultBadge: 'Standard',
    languageDescription: 'Sprache der Oberfläche. Chats bleiben in der Sprache, in der du schreibst.',
    tips: 'Tipps und geführte Touren', tipsDescription: 'Gelegentliche Hinweise zum Kennenlernen der App. Nach 30 Tagen deaktiviert.',
    artwork: 'Hintergrundbild',
    artworkDescription: 'Zeigt ein Bild hinter der App. Ausgeschaltet bleiben der einfarbige Hintergrund und seine Körnung.',
    artworkDisabledNote: 'Das Hintergrundbild ist nur im Standarddesign Portal verfügbar.',
    switchToPortal: 'Zu Portal wechseln',
    advancedDescription: 'Themes, Skalierung, Schriften, Chatdetails und Fensterlayout',
    contrastLowBadge: 'Geringer Kontrast',
    contrastLowTooltip: 'Einige Farben dieses benutzerdefinierten Themes liegen unter WCAG AA (4,5:1 Text / 3:1 UI).',
    contrastUnverifiableBadge: 'Ungeprüft',
    contrastUnverifiableTooltip: 'Enthält eigenes CSS oder Farben, deren Kontrast nicht automatisch geprüft werden kann.'
  },
  es: {
    intro: 'Elige el aspecto de Hermes. Los ajustes básicos están abajo; el resto, en Avanzado.',
    reading: 'Lectura y visualización', size: 'Tamaño del texto',
    sizeDescription: 'Ajusta el texto del chat y del editor de mensajes.',
    defaultBadge: 'Predeterminado',
    languageDescription: 'Idioma de la interfaz. Los chats siguen en el idioma en el que escribas.',
    tips: 'Consejos y recorridos guiados', tipsDescription: 'Consejos ocasionales mientras conoces la app. Se desactivan tras 30 días.',
    artwork: 'Imagen de fondo',
    artworkDescription: 'Muestra una imagen detrás de la app. Desactivada, queda el fondo liso con su grano.',
    artworkDisabledNote: 'La imagen de fondo solo está disponible en el tema Portal predeterminado.',
    switchToPortal: 'Cambiar a Portal',
    advancedDescription: 'Temas, escala, fuentes, detalles del chat y disposición de ventanas',
    contrastLowBadge: 'Bajo contraste',
    contrastLowTooltip: 'Algunos colores de este tema personalizado están por debajo del contraste WCAG AA (4.5:1 texto / 3:1 interfaz).',
    contrastUnverifiableBadge: 'Sin verificar',
    contrastUnverifiableTooltip: 'Incluye CSS personalizado o colores cuyo contraste no se puede verificar automáticamente.'
  }
}

export const appearanceOverviewCopy = redesignCopy('appearanceOverview', COPY)
