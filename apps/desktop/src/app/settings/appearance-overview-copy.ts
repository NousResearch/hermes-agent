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
  followGatewayOrder: string
  followGatewayOrderDescription: string
}

const COPY: Record<BundledLocale, AppearanceOverviewCopy> = {
  en: {
    intro: 'Choose how Hermes looks. Every appearance setting is on this page.',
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
    followGatewayOrder: 'Same agent order on connected machines',
    followGatewayOrderDescription: 'Keeps the order of a remote machine\'s agents, chats, projects and sections on that machine, so this app and its Webapp show the same. Only for the account you are connected with; other accounts keep their own order.'
  },
  zh: {
    intro: '选择 Hermes 的外观。所有外观设置都在此页面上。',
    reading: '阅读与显示', size: '文字大小',
    sizeDescription: '调整对话文字和消息输入框的大小。',
    defaultBadge: '默认',
    languageDescription: '界面语言。对话仍使用你输入的语言。',
    tips: '提示与引导导览', tipsDescription: '在熟悉应用时偶尔显示提示。30 天后自动关闭。',
    artwork: '背景图案',
    artworkDescription: '在应用背景中显示图案。关闭后只保留纯色背景和颗粒质感。',
    artworkDisabledNote: '背景图案仅在默认的 Portal 主题中可用。',
    switchToPortal: '切换到 Portal',
    followGatewayOrder: '已连接的机器使用相同的智能体顺序',
    followGatewayOrderDescription: '将远程机器的智能体、对话、项目和分组顺序保存在该机器上，让本应用与它的网页版显示一致。仅适用于你连接时使用的账户；其他账户保留各自的顺序。'
  },
  'zh-hant': {
    intro: '選擇 Hermes 的外觀。所有外觀設定都在此頁面上。',
    reading: '閱讀與顯示', size: '文字大小',
    sizeDescription: '調整對話文字和訊息輸入框的大小。',
    defaultBadge: '預設',
    languageDescription: '介面語言。對話仍使用你輸入的語言。',
    tips: '提示與導覽', tipsDescription: '熟悉應用程式時偶爾顯示提示。30 天後自動關閉。',
    artwork: '背景圖案',
    artworkDescription: '在應用程式背景中顯示圖案。關閉後只保留純色背景和顆粒質感。',
    artworkDisabledNote: '背景圖案僅在預設的 Portal 主題中可用。',
    switchToPortal: '切換到 Portal',
    followGatewayOrder: '已連線的機器使用相同的代理順序',
    followGatewayOrderDescription: '將遠端機器的代理、對話、專案和分組順序保存在該機器上，讓本應用程式與其網頁版顯示一致。僅適用於你連線時使用的帳號；其他帳號保留各自的順序。'
  },
  ja: {
    intro: 'Hermes の外観を選びます。外観の設定はすべてこのページにあります。',
    reading: '文字と表示', size: '文字サイズ',
    sizeDescription: 'チャットと入力欄の文字サイズを変更します。',
    defaultBadge: '標準',
    languageDescription: '画面の表示言語です。チャットは入力した言語のままです。',
    tips: 'ヒントとガイドツアー', tipsDescription: 'アプリに慣れるまで、ときどきヒントを表示します。30日後にオフになります。',
    artwork: '背景アートワーク',
    artworkDescription: 'アプリの背景にアートワークを表示します。オフにすると、無地の背景と粒状感だけになります。',
    artworkDisabledNote: '背景アートワークは既定の Portal テーマでのみ利用できます。',
    switchToPortal: 'Portal に切り替える',
    followGatewayOrder: '接続先のマシンとエージェントの並び順を揃える',
    followGatewayOrderDescription: 'リモートマシンのエージェント、チャット、プロジェクト、セクションの並び順をそのマシンに保存し、このアプリとその Web アプリで同じ表示にします。接続に使っているアカウントだけに適用され、他のアカウントの並び順はそのままです。'
  },
  ar: {
    intro: 'اختر مظهر Hermes. كل إعدادات المظهر في هذه الصفحة.',
    reading: 'القراءة والعرض', size: 'حجم النص',
    sizeDescription: 'يضبط حجم نص المحادثة ومحرر الرسائل.',
    defaultBadge: 'افتراضي',
    languageDescription: 'لغة الواجهة. تبقى المحادثات باللغة التي تكتب بها.',
    tips: 'نصائح وجولات إرشادية', tipsDescription: 'تلميحات من حين لآخر أثناء تعلّم التطبيق. تتوقف بعد 30 يومًا.',
    artwork: 'صورة الخلفية',
    artworkDescription: 'تعرض صورة فنية خلف التطبيق. عند الإيقاف تبقى الخلفية السادة وحبيباتها فقط.',
    artworkDisabledNote: 'صورة الخلفية متاحة فقط في سمة Portal الافتراضية.',
    switchToPortal: 'التبديل إلى Portal',
    followGatewayOrder: 'ترتيب الوكلاء نفسه على الأجهزة المتصلة',
    followGatewayOrderDescription: 'يحفظ ترتيب وكلاء الجهاز البعيد ومحادثاته ومشاريعه وأقسامه على ذلك الجهاز، فيظهر الترتيب نفسه في هذا التطبيق وفي تطبيق الويب الخاص به. يسري ذلك على الحساب الذي تتصل به فقط، وتحتفظ الحسابات الأخرى بترتيبها.'
  },
  ru: {
    intro: 'Выберите внешний вид Hermes. Все параметры оформления — на этой странице.',
    reading: 'Чтение и отображение', size: 'Размер текста',
    sizeDescription: 'Изменяет размер текста чата и поля ввода.',
    defaultBadge: 'Стандартный',
    languageDescription: 'Язык интерфейса. Чаты остаются на языке, на котором вы пишете.',
    tips: 'Подсказки и обучающие туры', tipsDescription: 'Редкие подсказки при знакомстве с приложением. Отключаются через 30 дней.',
    artwork: 'Фоновое изображение',
    artworkDescription: 'Показывает изображение за интерфейсом. Если выключить, останутся ровный фон и его зернистость.',
    artworkDisabledNote: 'Фоновое изображение доступно только в стандартной теме Portal.',
    switchToPortal: 'Переключиться на Portal',
    followGatewayOrder: 'Одинаковый порядок агентов на подключённых машинах',
    followGatewayOrderDescription: 'Хранит порядок агентов, чатов, проектов и разделов удалённой машины на ней самой, чтобы это приложение и её веб-версия показывали одно и то же. Только для учётной записи, с которой вы подключены; у других остаётся свой порядок.'
  },
  fr: {
    intro: 'Choisissez l’apparence de Hermes. Tous les réglages d’apparence sont sur cette page.',
    reading: 'Lecture et affichage', size: 'Taille du texte',
    sizeDescription: 'Ajuste le texte des conversations et de la saisie.',
    defaultBadge: 'Par défaut',
    languageDescription: 'Langue de l’interface. Les conversations restent dans la langue que vous utilisez.',
    tips: 'Astuces et visites guidées', tipsDescription: 'Des conseils occasionnels pour découvrir l’application. Désactivés après 30 jours.',
    artwork: 'Illustration d’arrière-plan',
    artworkDescription: 'Affiche une illustration derrière l’application. Désactivée, il reste le fond uni et son grain.',
    artworkDisabledNote: 'L’illustration d’arrière-plan n’est disponible que sur le thème Portal par défaut.',
    switchToPortal: 'Passer à Portal',
    followGatewayOrder: 'Même ordre des agents sur les machines connectées',
    followGatewayOrderDescription: 'Conserve l’ordre des agents, chats, projets et sections d’une machine distante sur celle-ci, pour que cette app et sa version web affichent la même chose. Uniquement pour le compte avec lequel vous êtes connecté ; les autres comptes gardent leur ordre.'
  },
  de: {
    intro: 'Wähle das Aussehen von Hermes. Alle Darstellungsoptionen findest du auf dieser Seite.',
    reading: 'Lesen und Anzeige', size: 'Textgröße',
    sizeDescription: 'Skaliert den Chattext und die Nachrichteneingabe.',
    defaultBadge: 'Standard',
    languageDescription: 'Sprache der Oberfläche. Chats bleiben in der Sprache, in der du schreibst.',
    tips: 'Tipps und geführte Touren', tipsDescription: 'Gelegentliche Hinweise zum Kennenlernen der App. Nach 30 Tagen deaktiviert.',
    artwork: 'Hintergrundbild',
    artworkDescription: 'Zeigt ein Bild hinter der App. Ausgeschaltet bleiben der einfarbige Hintergrund und seine Körnung.',
    artworkDisabledNote: 'Das Hintergrundbild ist nur im Standarddesign Portal verfügbar.',
    switchToPortal: 'Zu Portal wechseln',
    followGatewayOrder: 'Gleiche Agenten-Reihenfolge auf verbundenen Rechnern',
    followGatewayOrderDescription: 'Speichert die Reihenfolge der Agenten, Chats, Projekte und Abschnitte eines entfernten Rechners auf diesem Rechner, damit diese App und seine Web-App dasselbe zeigen. Nur für das Konto, mit dem du verbunden bist; andere Konten behalten ihre eigene Reihenfolge.'
  },
  es: {
    intro: 'Elige el aspecto de Hermes. Todos los ajustes de apariencia están en esta página.',
    reading: 'Lectura y visualización', size: 'Tamaño del texto',
    sizeDescription: 'Ajusta el texto del chat y del editor de mensajes.',
    defaultBadge: 'Predeterminado',
    languageDescription: 'Idioma de la interfaz. Los chats siguen en el idioma en el que escribas.',
    tips: 'Consejos y recorridos guiados', tipsDescription: 'Consejos ocasionales mientras conoces la app. Se desactivan tras 30 días.',
    artwork: 'Imagen de fondo',
    artworkDescription: 'Muestra una imagen detrás de la app. Desactivada, queda el fondo liso con su grano.',
    artworkDisabledNote: 'La imagen de fondo solo está disponible en el tema Portal predeterminado.',
    switchToPortal: 'Cambiar a Portal',
    followGatewayOrder: 'Mismo orden de agentes en las máquinas conectadas',
    followGatewayOrderDescription: 'Guarda el orden de los agentes, chats, proyectos y secciones de una máquina remota en esa máquina, para que esta app y su versión web muestren lo mismo. Solo para la cuenta con la que estás conectado; las demás cuentas conservan su propio orden.'
  }
}

export const appearanceOverviewCopy = redesignCopy('appearanceOverview', COPY)
