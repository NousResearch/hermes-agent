import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'
import type { OldNameAlias } from '@/lib/old-name-aliases'

/** The redesign's discovery surfaces (notifications tray, rename splash, new-version notice, the
 *  palette's old-word rows). Only the redesign renders them. The new nouns (Chats, Agents, ...)
 *  are the rail's own labels, read from the catalog where the rail reads them; this module holds
 *  only the classic words they replace and the surfaces' own sentences. */
export interface DiscoveryCopy {
  /** The words the classic interface used, as it showed them: the rename splash names them, and
   *  ⌘K matches them in this language. */
  classicNames: Record<OldNameAlias['code'], string>
  tray: {
    /** The bell's accessible name and the tray's heading. */
    title: string
    /** The bell's accessible description while something in the tray is new. */
    unseen: string
    empty: string
    /** Marks every listed notice read. */
    markAllRead: string
    /** A card's ×, in its tooltip. */
    dismissNotification: string
    /** The ×'s accessible name, which names the card it removes. */
    dismissNamed: (headline: string) => string
    /** The header's ×, in its tooltip and accessible name. */
    closeTray: string
    /** Exposed to assistive tech on a card the person has not read yet. */
    unread: string
    /** The footer's undismissed total. */
    notifications: (count: number) => string
    /** The tray's two section headings. */
    appUpdates: string
    fromHermes: string
    /** Announced after an external action's label. */
    opensInNewTab: string
    /** Reopens the welcome screen (the rename splash, or the first-time one for a newcomer). */
    openIntroduction: string
  }
  renameItem: { title: string; description: string; action: string }
  updateItem: { title: string; description: string; action: string }
  /** A routine finished with a result: the card's title is the routine's name, this its line. */
  routineResult: { description: (agent: string, when: string) => string; action: string }
  /** Hermes Mobile is out. The Cloud lines show only to a person on a paid Nous Portal plan. */
  mobileApp: {
    title: string
    description: string
    action: string
    cloudDescription: string
    cloudAction: string
    qrLabel: string
  }
  newVersion: {
    eyebrow: string
    title: string
    description: string
    notice: string
    refresh: string
    /** Puts the notice in the chat away; the tray keeps it. */
    later: string
  }
  renameSplash: {
    eyebrow: string
    title: string
    subtitle: string
    /** The rows' list, for assistive tech. */
    listLabel: string
    /** The row's accessible name, as its arrow shows it. */
    renamed: (classic: string, current: string) => string
    lines: Record<'agents' | 'chats' | 'library' | 'machines' | 'routines', string>
    /** A count with more beyond the loaded page ("128+"). */
    atLeast: (count: string) => string
    footnote: string
    done: string
  }
  /** A ⌘K row's second line for a renamed place, found by its classic word ("Formerly Sessions"). */
  formerlyLine: (classic: string) => string
}

const en: DiscoveryCopy = {
  classicNames: {
    sessions: 'Sessions',
    profiles: 'Profiles',
    artifacts: 'Artifacts',
    cron: 'Cron jobs',
    gateways: 'Gateways'
  },
  tray: {
    title: 'Notifications',
    unseen: 'Something new',
    empty: 'Nothing new right now.',
    markAllRead: 'Mark all read',
    dismissNotification: 'Dismiss notification',
    dismissNamed: headline => `Dismiss notification: ${headline}`,
    closeTray: 'Close tray',
    unread: 'Unread',
    notifications: count => `${count} ${count === 1 ? 'notification' : 'notifications'}`,
    appUpdates: 'App updates',
    fromHermes: 'From Hermes',
    opensInNewTab: 'opens in a new tab',
    openIntroduction: 'Open introduction'
  },
  renameItem: {
    title: 'Hermes got a new look',
    description: 'See the new names and where your work lives',
    action: 'Open'
  },
  updateItem: { title: 'Update available', description: 'Install when you’re ready', action: 'Update' },
  routineResult: { description: (agent, when) => `${agent} · finished ${when}`, action: 'Open' },
  mobileApp: {
    title: 'Hermes on your phone',
    description: 'Scan with your phone camera to get the app for iOS or Android.',
    action: 'Get the app',
    cloudDescription: 'Chat with your agents from your phone. Your plan includes Hermes Cloud: copy your agents there and they’re always on, ready in the app.',
    cloudAction: 'Transfer your agents to Hermes Cloud',
    qrLabel: 'QR code to download the Hermes mobile app'
  },
  newVersion: {
    eyebrow: 'Update ready',
    title: 'A new version of Hermes is ready',
    description: 'It loads when you start a new chat. Nothing you’re doing is lost.',
    notice: 'A new Hermes is ready. It loads when you start a new chat.',
    refresh: 'Refresh now',
    later: 'Later'
  },
  renameSplash: {
    eyebrow: 'Welcome back / What moved',
    title: 'Hermes got a new look',
    subtitle: 'New names, familiar concepts. Select a row to find its new home.',
    listLabel: 'What was renamed',
    renamed: (classic, current) => `${classic}, now ${current}`,
    lines: {
      chats: 'Each chat sits under the agent that ran it',
      agents: 'Your experts, with their settings and memory',
      library: 'Everything your agents make',
      routines: 'Tasks that keep running on a schedule',
      machines: 'Where your agents run'
    },
    atLeast: count => `${count}+`,
    footnote: 'Click a navigation item or press Esc to close. Reopen from Notifications.',
    done: 'Let’s get to work'
  },
  formerlyLine: classic => `Formerly ${classic}`
}

const fr: DiscoveryCopy = {
  classicNames: {
    sessions: 'Sessions',
    profiles: 'Profils',
    artifacts: 'Artefacts',
    cron: 'Tâches cron',
    gateways: 'Gateways'
  },
  tray: {
    title: 'Notifications',
    unseen: 'Du nouveau',
    empty: 'Rien de nouveau pour l’instant.',
    markAllRead: 'Tout marquer comme lu',
    dismissNotification: 'Ignorer la notification',
    dismissNamed: headline => `Ignorer la notification : ${headline}`,
    closeTray: 'Fermer le panneau',
    unread: 'Non lu',
    notifications: count => `${count} notification${count === 1 ? '' : 's'}`,
    appUpdates: 'Mises à jour de l’app',
    fromHermes: 'De Hermes',
    opensInNewTab: 's’ouvre dans un nouvel onglet',
    openIntroduction: 'Ouvrir la présentation'
  },
  renameItem: {
    title: 'Hermes fait peau neuve',
    description: 'Voyez les nouveaux noms et où se trouve votre travail',
    action: 'Ouvrir'
  },
  updateItem: { title: 'Mise à jour disponible', description: 'Installez quand vous voulez', action: 'Mettre à jour' },
  routineResult: { description: (agent, when) => `${agent} · terminé ${when}`, action: 'Ouvrir' },
  mobileApp: {
    title: 'Hermes sur votre téléphone',
    description: 'Scannez avec l’appareil photo de votre téléphone pour obtenir l’app pour iOS ou Android.',
    action: 'Obtenir l’app',
    cloudDescription: 'Discutez avec vos agents depuis votre téléphone. Votre abonnement inclut Hermes Cloud : copiez-y vos agents, ils restent toujours actifs, prêts dans l’app.',
    cloudAction: 'Transférer vos agents vers Hermes Cloud',
    qrLabel: 'Code QR pour télécharger l’app mobile Hermes'
  },
  newVersion: {
    eyebrow: 'Mise à jour prête',
    title: 'Une nouvelle version de Hermes est prête',
    description: 'Elle se charge quand vous lancez une nouvelle discussion. Rien de ce que vous faites n’est perdu.',
    notice: 'Une nouvelle version de Hermes est prête. Elle se charge quand vous lancez une nouvelle discussion.',
    refresh: 'Actualiser',
    later: 'Plus tard'
  },
  renameSplash: {
    eyebrow: 'Bon retour / Ce qui a changé',
    title: 'Hermes fait peau neuve',
    subtitle: 'Nouveaux noms, concepts familiers. Choisissez une ligne pour trouver sa nouvelle place.',
    listLabel: 'Ce qui a été renommé',
    renamed: (classic, current) => `${classic}, désormais ${current}`,
    lines: {
      chats: 'Chaque discussion se range sous l’agent qui l’a menée',
      agents: 'Vos experts, avec leurs réglages et leur mémoire',
      library: 'Tout ce que créent vos agents',
      routines: 'Des tâches qui tournent selon un planning',
      machines: 'Là où tournent vos agents'
    },
    atLeast: count => `${count}+`,
    footnote: 'Cliquez dans la navigation ou appuyez sur Échap pour fermer. Rouvrez depuis les notifications.',
    done: 'Au travail'
  },
  formerlyLine: classic => `Anciennement ${classic}`
}

const de: DiscoveryCopy = {
  classicNames: {
    sessions: 'Sessions',
    profiles: 'Profile',
    artifacts: 'Artefakte',
    cron: 'Cron-Jobs',
    gateways: 'Gateways'
  },
  tray: {
    title: 'Benachrichtigungen',
    unseen: 'Etwas Neues',
    empty: 'Gerade nichts Neues.',
    markAllRead: 'Alle als gelesen markieren',
    dismissNotification: 'Benachrichtigung verwerfen',
    dismissNamed: headline => `Benachrichtigung verwerfen: ${headline}`,
    closeTray: 'Benachrichtigungen schließen',
    unread: 'Ungelesen',
    notifications: count => `${count} Benachrichtigung${count === 1 ? '' : 'en'}`,
    appUpdates: 'App-Updates',
    fromHermes: 'Von Hermes',
    opensInNewTab: 'öffnet in einem neuen Tab',
    openIntroduction: 'Einführung öffnen'
  },
  renameItem: {
    title: 'Hermes sieht jetzt neu aus',
    description: 'Sieh dir die neuen Namen an und wo deine Arbeit liegt',
    action: 'Öffnen'
  },
  updateItem: { title: 'Update verfügbar', description: 'Installier es, wann du willst', action: 'Aktualisieren' },
  routineResult: { description: (agent, when) => `${agent} · fertig ${when}`, action: 'Öffnen' },
  mobileApp: {
    title: 'Hermes auf deinem Handy',
    description: 'Scanne mit der Kamera deines Handys, um die App für iOS oder Android zu holen.',
    action: 'App holen',
    cloudDescription: 'Chatte mit deinen Agenten auf deinem Handy. Dein Tarif enthält Hermes Cloud: Kopiere deine Agenten dorthin, dann sind sie immer an und in der App bereit.',
    cloudAction: 'Agenten in die Hermes Cloud übertragen',
    qrLabel: 'QR-Code zum Herunterladen der Hermes Mobile App'
  },
  newVersion: {
    eyebrow: 'Update bereit',
    title: 'Eine neue Version von Hermes ist bereit',
    description: 'Sie lädt, wenn du einen neuen Chat startest. Nichts, woran du arbeitest, geht verloren.',
    notice: 'Eine neue Version von Hermes ist bereit. Sie lädt, wenn du einen neuen Chat startest.',
    refresh: 'Jetzt neu laden',
    later: 'Später'
  },
  renameSplash: {
    eyebrow: 'Willkommen zurück / Was sich geändert hat',
    title: 'Hermes sieht jetzt neu aus',
    subtitle: 'Neue Namen, vertraute Konzepte. Wähl eine Zeile, um zu sehen, wo sie jetzt liegt.',
    listLabel: 'Was umbenannt wurde',
    renamed: (classic, current) => `${classic}, jetzt ${current}`,
    lines: {
      chats: 'Jeder Chat liegt unter dem Agenten, der ihn geführt hat',
      agents: 'Deine Experten, mit ihren Einstellungen und Erinnerungen',
      library: 'Alles, was deine Agenten erstellen',
      routines: 'Aufgaben, die nach Zeitplan weiterlaufen',
      machines: 'Wo deine Agenten laufen'
    },
    atLeast: count => `${count}+`,
    footnote: 'Klick in die Navigation oder drück Esc, um zu schließen. Unter Benachrichtigungen findest du es wieder.',
    done: 'Los geht’s'
  },
  formerlyLine: classic => `Früher ${classic}`
}

const es: DiscoveryCopy = {
  classicNames: {
    sessions: 'Sesiones',
    profiles: 'Perfiles',
    artifacts: 'Artefactos',
    cron: 'Tareas cron',
    gateways: 'Gateways'
  },
  tray: {
    title: 'Notificaciones',
    unseen: 'Hay novedades',
    empty: 'Nada nuevo por ahora.',
    markAllRead: 'Marcar todo como leído',
    dismissNotification: 'Descartar notificación',
    dismissNamed: headline => `Descartar notificación: ${headline}`,
    closeTray: 'Cerrar el panel',
    unread: 'No leído',
    notifications: count => `${count} ${count === 1 ? 'notificación' : 'notificaciones'}`,
    appUpdates: 'Actualizaciones de la app',
    fromHermes: 'De Hermes',
    opensInNewTab: 'se abre en una pestaña nueva',
    openIntroduction: 'Abrir la presentación'
  },
  renameItem: {
    title: 'Hermes tiene un nuevo aspecto',
    description: 'Mira los nuevos nombres y dónde está tu trabajo',
    action: 'Abrir'
  },
  updateItem: { title: 'Actualización disponible', description: 'Instálala cuando quieras', action: 'Actualizar' },
  routineResult: { description: (agent, when) => `${agent} · terminado ${when}`, action: 'Abrir' },
  mobileApp: {
    title: 'Hermes en tu teléfono',
    description: 'Escanea con la cámara de tu teléfono para obtener la app para iOS o Android.',
    action: 'Obtener la app',
    cloudDescription: 'Chatea con tus agentes desde tu teléfono. Tu plan incluye Hermes Cloud: copia allí tus agentes y estarán siempre activos, listos en la app.',
    cloudAction: 'Transferir tus agentes a Hermes Cloud',
    qrLabel: 'Código QR para descargar la app móvil de Hermes'
  },
  newVersion: {
    eyebrow: 'Actualización lista',
    title: 'Hay una nueva versión de Hermes lista',
    description: 'Se carga cuando empiezas un chat nuevo. No se pierde nada de lo que estás haciendo.',
    notice: 'Hay una nueva versión de Hermes lista. Se carga cuando empiezas un chat nuevo.',
    refresh: 'Actualizar ahora',
    later: 'Más tarde'
  },
  renameSplash: {
    eyebrow: 'Bienvenido de nuevo / Qué ha cambiado',
    title: 'Hermes tiene un nuevo aspecto',
    subtitle: 'Nombres nuevos, conceptos conocidos. Elige una fila para ver dónde está ahora.',
    listLabel: 'Qué cambió de nombre',
    renamed: (classic, current) => `${classic}, ahora ${current}`,
    lines: {
      chats: 'Cada chat está bajo el agente que lo llevó',
      agents: 'Tus expertos, con su configuración y su memoria',
      library: 'Todo lo que crean tus agentes',
      routines: 'Tareas que siguen funcionando según un horario',
      machines: 'Donde funcionan tus agentes'
    },
    atLeast: count => `${count}+`,
    footnote: 'Haz clic en la navegación o pulsa Esc para cerrar. Vuelve a abrirlo desde Notificaciones.',
    done: 'Manos a la obra'
  },
  formerlyLine: classic => `Antes ${classic}`
}

const ptBR: DiscoveryCopy = {
  classicNames: {
    sessions: 'Sessões',
    profiles: 'Perfis',
    artifacts: 'Artefatos',
    cron: 'Tarefas cron',
    gateways: 'Gateways'
  },
  tray: {
    title: 'Notificações',
    unseen: 'Há novidades',
    empty: 'Nada de novo por enquanto.',
    markAllRead: 'Marcar tudo como lido',
    dismissNotification: 'Descartar notificação',
    dismissNamed: headline => `Descartar notificação: ${headline}`,
    closeTray: 'Fechar o painel',
    unread: 'Não lido',
    notifications: count => `${count} ${count === 1 ? 'notificação' : 'notificações'}`,
    appUpdates: 'Atualizações do app',
    fromHermes: 'De Hermes',
    opensInNewTab: 'abre em uma nova aba',
    openIntroduction: 'Abrir a apresentação'
  },
  renameItem: {
    title: 'O Hermes está com um novo visual',
    description: 'Veja os novos nomes e onde fica o seu trabalho',
    action: 'Abrir'
  },
  updateItem: { title: 'Atualização disponível', description: 'Instale quando quiser', action: 'Atualizar' },
  routineResult: { description: (agent, when) => `${agent} · concluído ${when}`, action: 'Abrir' },
  mobileApp: {
    title: 'Hermes no seu celular',
    description: 'Escaneie com a câmera do seu celular para obter o app para iOS ou Android.',
    action: 'Obter o app',
    cloudDescription: 'Converse com seus agentes pelo celular. Seu plano inclui Hermes Cloud: copie seus agentes para lá e eles ficam sempre ligados, prontos no app.',
    cloudAction: 'Transferir seus agentes para o Hermes Cloud',
    qrLabel: 'Código QR para download do app móvel do Hermes'
  },
  newVersion: {
    eyebrow: 'Atualização pronta',
    title: 'Uma nova versão do Hermes está pronta',
    description: 'Ela é carregada quando você inicia um novo chat. Nada do que você está fazendo se perde.',
    notice: 'Um novo Hermes está pronto. Ele é carregado quando você inicia um novo chat.',
    refresh: 'Atualizar agora',
    later: 'Mais tarde'
  },
  renameSplash: {
    eyebrow: 'Bem-vindo de volta / O que mudou',
    title: 'O Hermes está com um novo visual',
    subtitle: 'Nomes novos, conceitos familiares. Selecione uma linha para encontrar o novo lugar dela.',
    listLabel: 'O que foi renomeado',
    renamed: (classic, current) => `${classic}, agora ${current}`,
    lines: {
      chats: 'Cada chat fica sob o agente que o conduziu',
      agents: 'Seus especialistas, com suas configurações e memórias',
      library: 'Tudo o que seus agentes criam',
      routines: 'Tarefas que continuam rodando em um horário',
      machines: 'Onde seus agentes rodam'
    },
    atLeast: count => `${count}+`,
    footnote: 'Clique em um item da navegação ou pressione Esc para fechar. Reabra a partir das Notificações.',
    done: 'Mãos à obra'
  },
  formerlyLine: classic => `Antes ${classic}`
}

const ja: DiscoveryCopy = {
  classicNames: {
    sessions: 'セッション',
    profiles: 'プロファイル',
    artifacts: 'アーティファクト',
    cron: 'Cron ジョブ',
    gateways: 'ゲートウェイ'
  },
  tray: {
    title: '通知',
    unseen: '新着あり',
    empty: '今は新しいお知らせはありません。',
    markAllRead: 'すべて既読にする',
    dismissNotification: '通知を閉じる',
    dismissNamed: headline => `通知を閉じる: ${headline}`,
    closeTray: '通知パネルを閉じる',
    unread: '未読',
    notifications: count => `${count} 件の通知`,
    appUpdates: 'アプリのアップデート',
    fromHermes: 'Hermes から',
    opensInNewTab: '新しいタブで開きます',
    openIntroduction: '紹介を開く'
  },
  renameItem: {
    title: 'Hermes が新しくなりました',
    description: '新しい名前と、作業の置き場所を確認',
    action: '開く'
  },
  updateItem: { title: 'アップデートあり', description: '準備ができたらインストール', action: 'アップデート' },
  routineResult: { description: (agent, when) => `${agent} · ${when} 完了`, action: '開く' },
  mobileApp: {
    title: 'Hermes をスマートフォンで',
    description: 'スマートフォンのカメラでスキャンして、iOS または Android 用のアプリを入手できます。',
    action: 'アプリを入手',
    cloudDescription: 'スマートフォンからエージェントとチャットできます。プランには Hermes Cloud が含まれています。エージェントをコピーすれば常時稼働し、アプリですぐに使えます。',
    cloudAction: 'エージェントを Hermes Cloud に転送',
    qrLabel: 'Hermes モバイルアプリをダウンロードする QR コード'
  },
  newVersion: {
    eyebrow: 'アップデート準備完了',
    title: 'Hermes の新しいバージョンの準備ができました',
    description: '新しいチャットを始めたときに読み込まれます。作業中の内容は失われません。',
    notice: 'Hermes の新しいバージョンの準備ができました。新しいチャットを始めると読み込まれます。',
    refresh: '今すぐ更新',
    later: 'あとで'
  },
  renameSplash: {
    eyebrow: 'おかえりなさい / 変わったところ',
    title: 'Hermes が新しくなりました',
    subtitle: '名前は新しく、考え方はそのまま。行を選ぶと新しい場所がわかります。',
    listLabel: '名前が変わったもの',
    renamed: (classic, current) => `${classic} は ${current} になりました`,
    lines: {
      chats: '各チャットは、それを実行したエージェントの下に並びます',
      agents: '設定とメモリーを持つ、あなたのエキスパート',
      library: 'エージェントが作ったものすべて',
      routines: 'スケジュールに沿って動き続けるタスク',
      machines: 'エージェントが動く場所'
    },
    atLeast: count => `${count}+`,
    footnote: 'ナビゲーションをクリックするか Esc キーで閉じます。通知からもう一度開けます。',
    done: 'さっそく始める'
  },
  formerlyLine: classic => `旧: ${classic}`
}

const zh: DiscoveryCopy = {
  classicNames: {
    sessions: '会话',
    profiles: '配置档案',
    artifacts: '产物',
    cron: 'Cron 任务',
    gateways: '网关'
  },
  tray: {
    title: '通知',
    unseen: '有新内容',
    empty: '暂时没有新内容。',
    markAllRead: '全部标为已读',
    dismissNotification: '忽略通知',
    dismissNamed: headline => `忽略通知：${headline}`,
    closeTray: '关闭通知面板',
    unread: '未读',
    notifications: count => `${count} 条通知`,
    appUpdates: '应用更新',
    fromHermes: '来自 Hermes',
    opensInNewTab: '在新标签页中打开',
    openIntroduction: '打开介绍'
  },
  renameItem: {
    title: 'Hermes 换了新面貌',
    description: '看看新名字，以及你的工作在哪里',
    action: '打开'
  },
  updateItem: { title: '有可用更新', description: '准备好时再安装', action: '更新' },
  routineResult: { description: (agent, when) => `${agent} · ${when} 完成`, action: '打开' },
  mobileApp: {
    title: 'Hermes 就在你手机上',
    description: '用手机相机扫描，获取 iOS 或 Android 应用。',
    action: '获取应用',
    cloudDescription: '在手机上与你的智能体聊天。你的套餐包含 Hermes Cloud：把智能体复制过去，即可始终在线，在应用中随时可用。',
    cloudAction: '将智能体转移到 Hermes Cloud',
    qrLabel: '下载 Hermes 移动应用的二维码'
  },
  newVersion: {
    eyebrow: '更新已就绪',
    title: 'Hermes 新版本已就绪',
    description: '开始新对话时就会加载。你正在做的事不会丢失。',
    notice: 'Hermes 新版本已就绪。开始新对话时就会加载。',
    refresh: '立即刷新',
    later: '稍后'
  },
  renameSplash: {
    eyebrow: '欢迎回来 / 有哪些变化',
    title: 'Hermes 换了新面貌',
    subtitle: '名字是新的，概念还是熟悉的。选择一行，看看它的新位置。',
    listLabel: '改名的内容',
    renamed: (classic, current) => `${classic}，现在叫 ${current}`,
    lines: {
      chats: '每个对话都归在运行它的智能体下面',
      agents: '你的专家，带着各自的设置和记忆',
      library: '智能体做出的一切',
      routines: '按计划持续运行的任务',
      machines: '智能体运行的地方'
    },
    atLeast: count => `${count}+`,
    footnote: '点击导航中的项目或按 Esc 关闭。可从通知中再次打开。',
    done: '开始工作'
  },
  formerlyLine: classic => `原 ${classic}`
}

const zhHant: DiscoveryCopy = {
  classicNames: {
    sessions: '工作階段',
    profiles: '設定檔',
    artifacts: '成品',
    cron: 'Cron 工作',
    gateways: '閘道'
  },
  tray: {
    title: '通知',
    unseen: '有新內容',
    empty: '目前沒有新內容。',
    markAllRead: '全部標為已讀',
    dismissNotification: '忽略通知',
    dismissNamed: headline => `忽略通知：${headline}`,
    closeTray: '關閉通知面板',
    unread: '未讀',
    notifications: count => `${count} 則通知`,
    appUpdates: '應用程式更新',
    fromHermes: '來自 Hermes',
    opensInNewTab: '在新分頁中開啟',
    openIntroduction: '開啟介紹'
  },
  renameItem: {
    title: 'Hermes 換了新面貌',
    description: '看看新名稱，以及你的工作在哪裡',
    action: '開啟'
  },
  updateItem: { title: '有可用更新', description: '準備好時再安裝', action: '更新' },
  routineResult: { description: (agent, when) => `${agent} · ${when} 完成`, action: '開啟' },
  mobileApp: {
    title: 'Hermes 就在你手機上',
    description: '用手機相機掃描，取得 iOS 或 Android 應用程式。',
    action: '取得應用程式',
    cloudDescription: '在手機上與你的代理程式聊天。你的方案包含 Hermes Cloud：把代理程式複製過去，就能隨時在線，在應用程式中隨時可用。',
    cloudAction: '將代理程式轉移到 Hermes Cloud',
    qrLabel: '下載 Hermes 行動應用程式的 QR 碼'
  },
  newVersion: {
    eyebrow: '更新已就緒',
    title: 'Hermes 新版本已就緒',
    description: '開始新對話時就會載入。你正在做的事不會遺失。',
    notice: 'Hermes 新版本已就緒。開始新對話時就會載入。',
    refresh: '立即重新整理',
    later: '稍後'
  },
  renameSplash: {
    eyebrow: '歡迎回來 / 有哪些變化',
    title: 'Hermes 換了新面貌',
    subtitle: '名稱是新的，概念還是熟悉的。選一列，看看它的新位置。',
    listLabel: '改名的內容',
    renamed: (classic, current) => `${classic}，現在叫 ${current}`,
    lines: {
      chats: '每個對話都歸在執行它的智慧體底下',
      agents: '你的專家，帶著各自的設定和記憶',
      library: '智慧體做出的一切',
      routines: '依排程持續執行的工作',
      machines: '智慧體執行的地方'
    },
    atLeast: count => `${count}+`,
    footnote: '點一下導覽列的項目或按 Esc 關閉。可從通知再次開啟。',
    done: '開始工作'
  },
  formerlyLine: classic => `原 ${classic}`
}

const ru: DiscoveryCopy = {
  classicNames: {
    sessions: 'Сеансы',
    profiles: 'Профили',
    artifacts: 'Артефакты',
    cron: 'Задачи cron',
    gateways: 'Шлюзы'
  },
  tray: {
    title: 'Уведомления',
    unseen: 'Есть новое',
    empty: 'Пока ничего нового.',
    markAllRead: 'Отметить всё прочитанным',
    dismissNotification: 'Скрыть уведомление',
    dismissNamed: headline => `Скрыть уведомление: ${headline}`,
    closeTray: 'Закрыть панель',
    unread: 'Непрочитано',
    notifications: count =>
      `${count} ${count === 1 ? 'уведомление' : count >= 2 && count <= 4 ? 'уведомления' : 'уведомлений'}`,
    appUpdates: 'Обновления приложения',
    fromHermes: 'От Hermes',
    opensInNewTab: 'открывается в новой вкладке',
    openIntroduction: 'Открыть знакомство'
  },
  renameItem: {
    title: 'Hermes выглядит по-новому',
    description: 'Новые названия и где теперь ваша работа',
    action: 'Открыть'
  },
  updateItem: { title: 'Доступно обновление', description: 'Установите, когда будете готовы', action: 'Обновить' },
  routineResult: { description: (agent, when) => `${agent} · завершено ${when}`, action: 'Открыть' },
  mobileApp: {
    title: 'Hermes на вашем телефоне',
    description: 'Отсканируйте камерой телефона, чтобы получить приложение для iOS или Android.',
    action: 'Скачать приложение',
    cloudDescription: 'Общайтесь со своими агентами с телефона. Ваш тариф включает Hermes Cloud: скопируйте туда агентов — они всегда будут на связи и готовы в приложении.',
    cloudAction: 'Перенести агентов в Hermes Cloud',
    qrLabel: 'QR-код для загрузки мобильного приложения Hermes'
  },
  newVersion: {
    eyebrow: 'Обновление готово',
    title: 'Новая версия Hermes готова',
    description: 'Она загрузится, когда вы начнёте новый чат. Ничего из того, что вы делаете, не потеряется.',
    notice: 'Новая версия Hermes готова. Она загрузится, когда вы начнёте новый чат.',
    refresh: 'Обновить сейчас',
    later: 'Позже'
  },
  renameSplash: {
    eyebrow: 'С возвращением / Что изменилось',
    title: 'Hermes выглядит по-новому',
    subtitle: 'Новые названия, знакомые понятия. Выберите строку, чтобы найти её новое место.',
    listLabel: 'Что переименовано',
    renamed: (classic, current) => `${classic}, теперь ${current}`,
    lines: {
      chats: 'Каждый чат находится под агентом, который его вёл',
      agents: 'Ваши эксперты, с их настройками и памятью',
      library: 'Всё, что создают ваши агенты',
      routines: 'Задачи, которые работают по расписанию',
      machines: 'Где работают ваши агенты'
    },
    atLeast: count => `${count}+`,
    footnote: 'Нажмите на пункт навигации или Esc, чтобы закрыть. Открыть снова можно из уведомлений.',
    done: 'За работу'
  },
  formerlyLine: classic => `Раньше: ${classic}`
}

const ar: DiscoveryCopy = {
  classicNames: {
    sessions: 'الجلسات',
    profiles: 'الملفات الشخصية',
    artifacts: 'المخرجات',
    cron: 'مهام cron',
    gateways: 'البوابات'
  },
  tray: {
    title: 'الإشعارات',
    unseen: 'يوجد جديد',
    empty: 'لا جديد الآن.',
    markAllRead: 'تعليم الكل كمقروء',
    dismissNotification: 'تجاهل الإشعار',
    dismissNamed: headline => `تجاهل الإشعار: ${headline}`,
    closeTray: 'إغلاق لوحة الإشعارات',
    unread: 'غير مقروء',
    notifications: count => (count === 1 ? 'إشعار واحد' : `${count} إشعارات`),
    appUpdates: 'تحديثات التطبيق',
    fromHermes: 'من Hermes',
    opensInNewTab: 'يفتح في علامة تبويب جديدة',
    openIntroduction: 'فتح التعريف'
  },
  renameItem: {
    title: 'Hermes بشكل جديد',
    description: 'اطّلع على الأسماء الجديدة وأين يوجد عملك',
    action: 'فتح'
  },
  updateItem: { title: 'تحديث متاح', description: 'ثبّته عندما تكون جاهزًا', action: 'تحديث' },
  routineResult: { description: (agent, when) => `${agent} · اكتمل ${when}`, action: 'فتح' },
  mobileApp: {
    title: 'Hermes على هاتفك',
    description: 'امسح بالكاميرا في هاتفك للحصول على تطبيق iOS أو Android.',
    action: 'احصل على التطبيق',
    cloudDescription: 'تحدث مع وكلائك من هاتفك. خطتك تتضمن Hermes Cloud: انسخ وكلاءك إليه ليبقوا يعملون دائمًا وجاهزين في التطبيق.',
    cloudAction: 'انقل وكلاءك إلى Hermes Cloud',
    qrLabel: 'رمز QR لتنزيل تطبيق Hermes للجوال'
  },
  newVersion: {
    eyebrow: 'التحديث جاهز',
    title: 'إصدار جديد من Hermes جاهز',
    description: 'يُحمَّل عندما تبدأ محادثة جديدة. لن يضيع شيء مما تعمل عليه.',
    notice: 'إصدار جديد من Hermes جاهز. يُحمَّل عندما تبدأ محادثة جديدة.',
    refresh: 'التحديث الآن',
    later: 'لاحقًا'
  },
  renameSplash: {
    eyebrow: 'مرحبًا بعودتك / ما الذي تغيّر',
    title: 'Hermes بشكل جديد',
    subtitle: 'أسماء جديدة، ومفاهيم مألوفة. اختر صفًا لتجد مكانه الجديد.',
    listLabel: 'ما الذي تغيّر اسمه',
    renamed: (classic, current) => `${classic}، أصبحت ${current}`,
    lines: {
      chats: 'كل محادثة تحت الوكيل الذي أجراها',
      agents: 'خبراؤك، بإعداداتهم وذاكرتهم',
      library: 'كل ما يصنعه وكلاؤك',
      routines: 'مهام تستمر في العمل وفق جدول',
      machines: 'حيث يعمل وكلاؤك'
    },
    atLeast: count => `${count}+`,
    footnote: 'انقر عنصرًا في شريط التنقل أو اضغط Esc للإغلاق. أعد فتحها من الإشعارات.',
    done: 'لنبدأ العمل'
  },
  formerlyLine: classic => `سابقًا ${classic}`
}

const COPY: Record<BundledLocale, DiscoveryCopy> = { en, fr, de, es, 'pt-br': ptBR, ja, zh, 'zh-hant': zhHant, ru, ar }

export const discoveryCopy = redesignCopy('discovery', COPY)

export function useDiscoveryCopy(): DiscoveryCopy {
  return discoveryCopy(useI18n().locale)
}