export interface NativeScreenMessages {
  desktop: string
  window: string
  screen: string
  takeover: string
  decodeError: string
}

export const NATIVE_SCREEN_LOCALES: Record<string, { [K in keyof NativeScreenMessages]: string }> = {
  en: {
    desktop: 'Main macOS desktop · apps use the foreground',
    window: 'macOS window',
    screen: 'macOS screen',
    takeover: 'Background control · opened apps may come forward',
    decodeError: 'Native screen frame could not be decoded'
  },
  ar: {
    desktop: 'سطح مكتب macOS الرئيسي · تعمل التطبيقات في المقدمة',
    window: 'نافذة macOS',
    screen: 'شاشة macOS',
    takeover: 'تحكم في الخلفية · قد تظهر التطبيقات المفتوحة في المقدمة',
    decodeError: 'تعذر عرض إطار شاشة Mac'
  },
  ja: {
    desktop: 'macOS のメインデスクトップ · アプリは前面で動作します',
    window: 'macOS ウインドウ',
    screen: 'macOS 画面',
    takeover: 'バックグラウンド操作 · 開いたアプリが前面に出る場合があります',
    decodeError: 'Mac の画面をデコードできませんでした'
  },
  zh: {
    desktop: 'macOS 主桌面 · 应用在前台运行',
    window: 'macOS 窗口',
    screen: 'macOS 屏幕',
    takeover: '后台控制 · 打开的应用可能出现在前台',
    decodeError: '无法解码 Mac 屏幕画面'
  },
  'zh-hant': {
    desktop: 'macOS 主桌面 · 應用程式在前景執行',
    window: 'macOS 視窗',
    screen: 'macOS 螢幕',
    takeover: '背景控制 · 開啟的應用程式可能出現在前景',
    decodeError: '無法解碼 Mac 螢幕畫面'
  },
  de: {
    desktop: 'macOS-Hauptdesktop · Apps laufen im Vordergrund',
    window: 'macOS-Fenster',
    screen: 'macOS-Bildschirm',
    takeover: 'Hintergrundsteuerung · Geöffnete Apps können in den Vordergrund kommen',
    decodeError: 'Das Mac-Bild konnte nicht dekodiert werden'
  },
  es: {
    desktop: 'Escritorio principal de macOS · Apps en primer plano',
    window: 'Ventana de macOS',
    screen: 'Pantalla de macOS',
    takeover: 'Control en segundo plano · Las apps abiertas pueden pasar al frente',
    decodeError: 'No se pudo decodificar la imagen del Mac'
  },
  fr: {
    desktop: 'Bureau principal macOS · Apps au premier plan',
    window: 'Fenêtre macOS',
    screen: 'Écran macOS',
    takeover: 'Contrôle en arrière-plan · Les apps ouvertes peuvent passer au premier plan',
    decodeError: 'Impossible de décoder l’image du Mac'
  },
  ru: {
    desktop: 'Основной рабочий стол macOS · Приложения на переднем плане',
    window: 'Окно macOS',
    screen: 'Экран macOS',
    takeover: 'Фоновое управление · Открываемые приложения могут выйти на передний план',
    decodeError: 'Не удалось декодировать кадр экрана Mac'
  }
}
