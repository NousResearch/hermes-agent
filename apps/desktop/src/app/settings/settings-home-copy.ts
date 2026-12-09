import { type BundledLocale, isBundledLocale, useI18n } from '@/i18n'

/** Every destination row on the full-page Settings home (HADESK-440), keyed by destination. */
export type SettingsHomeRowId =
  | 'billing'
  | 'usage'
  | 'sessions'
  | 'models'
  | 'backup'
  | 'providers'
  | 'appearance'
  | 'notifications'
  | 'keybinds'
  | 'gateway'
  | 'system'
  | 'about'
  | 'documentation'
  | 'plugins'
  | 'advanced'

/**
 * The Settings home's own copy: the page's description (first visit and after the banner is
 * dismissed), the one-time banner, the home's section headings, and one accurate line per row.
 * Labels stay in the existing catalogs; this module only adds what the landing never needed.
 */
export interface SettingsHomeCopy {
  /** The description under the H1, before and after the first-visit banner is dismissed. */
  description: { firstVisit: string; dismissed: string }
  /** The quiet header link that replaced the sidebar menu's Agent settings row. */
  agentSettingsLink: string
  banner: {
    title: string
    body: string
    dismiss: string
    agentSettings: string
  }
  sections: {
    account: { title: string; description: string }
    models: { title: string; description: string }
    look: { title: string; description: string }
    computers: { title: string; description: string }
    help: { title: string; description: string }
  }
  modelsRowLabel: string
  rows: Record<SettingsHomeRowId, string>
}

const COPY: Record<BundledLocale, SettingsHomeCopy> = {
  en: {
    description: {
      firstVisit:
        'How Hermes works for you, across every agent. Settings for a single agent live on that agent’s page.',
      dismissed:
        'These settings apply to all your agents. Each agent has its own settings for the model it uses and the providers it connects to.'
    },
    agentSettingsLink: 'Go to agent settings',
    banner: {
      title: 'These settings apply to every agent',
      body: 'Each agent also has its own settings: its AI model, instructions, tools, and when it asks you first. Change those on the agent’s page.',
      dismiss: 'Got it',
      agentSettings: 'Go to agent settings'
    },
    sections: {
      account: {
        title: 'Your account and data',
        description: 'Who is signed in, your plan, what you have used, and your past chats.'
      },
      models: {
        title: 'Models',
        description: 'Choose the main model, backup fallbacks, subagents, and provider keys.'
      },
      look: {
        title: 'Look and feel',
        description: 'How Hermes looks, and how it gets your attention.'
      },
      computers: {
        title: 'Your computers',
        description: 'Where your agents run, and whether Hermes is running well there.'
      },
      help: {
        title: 'Help and advanced',
        description: 'Updates, guides, and options for power users. Most people never need Advanced.'
      }
    },
    modelsRowLabel: 'Models & fallbacks',
    rows: {
      billing: 'Your Nous account, plan and billing',
      usage: 'How much AI you have used, by model and by agent',
      sessions: 'Archiving old chats, and where new chats start',
      models: 'Main model, fallback chain, subagent delegation, and auxiliary models',
      backup: 'Back up your settings, or move them to another computer',
      providers: 'Manage the accounts and API keys the active agent uses to access AI models.',
      appearance: 'Light or dark, text size, language and background',
      notifications: 'Alerts when Hermes needs you, and its sounds',
      keybinds: 'Keys for common actions, and how to change them',
      gateway: 'Computers your agents run on, and connecting more of them',
      system: 'Check that Hermes is running well on this computer, and fix problems',
      about: 'Your version, and getting the latest one',
      documentation: 'Guides and answers on the Hermes website',
      plugins: 'Settings pages added by your installed plugins',
      advanced: 'Startup, limits, import and export, and other technical options'
    }
  },
  fr: {
    description: {
      firstVisit:
        'Comment Hermes fonctionne pour vous, pour tous vos agents. Les réglages d’un seul agent se trouvent sur sa page.',
      dismissed:
        'Ces réglages s’appliquent à tous vos agents. Chaque agent a ses propres réglages pour le modèle qu’il utilise et les fournisseurs auxquels il se connecte.'
    },
    agentSettingsLink: 'Aller aux réglages de l’agent',
    banner: {
      title: 'Ces réglages s’appliquent à tous les agents',
      body: 'Chaque agent a aussi ses propres réglages : son modèle d’IA, ses instructions, ses outils et quand il vous demande confirmation. Modifiez-les sur la page de l’agent.',
      dismiss: 'Compris',
      agentSettings: 'Aller aux réglages de l’agent'
    },
    sections: {
      account: {
        title: 'Votre compte et vos données',
        description: 'Qui est connecté, votre forfait, ce que vous avez utilisé et vos conversations passées.'
      },
      models: {
        title: 'Modèles',
        description: 'Choisissez le modèle principal, les secours, les sous-agents et les clés.'
      },
      look: {
        title: 'Apparence et alertes',
        description: 'L’aspect de Hermes et la façon dont il attire votre attention.'
      },
      computers: {
        title: 'Vos ordinateurs',
        description: 'Où vos agents s’exécutent et si Hermes y fonctionne bien.'
      },
      help: {
        title: 'Aide et options avancées',
        description:
          'Mises à jour, guides et options pour les utilisateurs avancés. La plupart des gens n’ont jamais besoin des options avancées.'
      }
    },
    modelsRowLabel: 'Modèles et secours',
    rows: {
      billing: 'Votre compte Nous, votre forfait et votre facturation',
      usage: 'La quantité d’IA utilisée, par modèle et par agent',
      sessions: 'L’archivage des anciennes conversations et le point de départ des nouvelles',
      models: 'Modèle principal, chaîne de secours, délégation et modèles auxiliaires',
      backup: 'Sauvegardez vos réglages ou transférez-les vers un autre ordinateur',
      providers: 'Gérez les comptes et les clés API que l’agent actif utilise pour accéder aux modèles d’IA.',
      appearance: 'Clair ou sombre, taille du texte, langue et arrière-plan',
      notifications: 'Les alertes quand Hermes a besoin de vous, et ses sons',
      keybinds: 'Les raccourcis des actions courantes et comment les modifier',
      gateway: 'Les ordinateurs sur lesquels vos agents s’exécutent, et comment en connecter d’autres',
      system: 'Vérifiez que Hermes fonctionne bien sur cet ordinateur et corrigez les problèmes',
      about: 'Votre version et comment obtenir la dernière',
      documentation: 'Guides et réponses sur le site de Hermes',
      plugins: 'Les pages de réglages ajoutées par vos plugins installés',
      advanced: 'Démarrage, limites, import et export, et autres options techniques'
    }
  },
  de: {
    description: {
      firstVisit:
        'Wie Hermes für dich arbeitet – über alle Agenten hinweg. Einstellungen für einen einzelnen Agenten findest du auf dessen Seite.',
      dismissed:
        'Diese Einstellungen gelten für alle deine Agenten. Jeder Agent hat eigene Einstellungen für sein Modell und die Anbieter, mit denen er verbunden ist.'
    },
    agentSettingsLink: 'Zu den Agent-Einstellungen',
    banner: {
      title: 'Diese Einstellungen gelten für alle Agenten',
      body: 'Jeder Agent hat auch eigene Einstellungen: sein KI-Modell, seine Anweisungen, seine Werkzeuge und ob er vorher nachfragt. Ändere sie auf der Seite des Agenten.',
      dismiss: 'Verstanden',
      agentSettings: 'Zu den Agent-Einstellungen'
    },
    sections: {
      account: {
        title: 'Dein Konto und deine Daten',
        description: 'Wer angemeldet ist, dein Tarif, deine Nutzung und deine bisherigen Chats.'
      },
      models: {
        title: 'Modelle',
        description: 'Wähle Hauptmodell, Fallbacks, Subagenten und Anbieter-Schlüssel.'
      },
      look: {
        title: 'Aussehen und Hinweise',
        description: 'Wie Hermes aussieht und wie es dich auf sich aufmerksam macht.'
      },
      computers: {
        title: 'Deine Computer',
        description: 'Wo deine Agenten laufen und ob Hermes dort gut funktioniert.'
      },
      help: {
        title: 'Hilfe und Erweitert',
        description: 'Updates, Anleitungen und Optionen für Power-User. Die meisten brauchen „Erweitert“ nie.'
      }
    },
    modelsRowLabel: 'Modelle & Fallbacks',
    rows: {
      billing: 'Dein Nous-Konto, Tarif und Abrechnung',
      usage: 'Wie viel KI du genutzt hast, nach Modell und Agent',
      sessions: 'Alte Chats archivieren und wo neue Chats beginnen',
      models: 'Hauptmodell, Fallback-Kette, Subagenten-Delegation und Hilfsmodelle',
      backup: 'Sichere deine Einstellungen oder übertrage sie auf einen anderen Computer',
      providers:
        'Verwalte die Konten und API-Schlüssel, die der aktive Agent für den Zugriff auf KI-Modelle verwendet.',
      appearance: 'Hell oder dunkel, Textgröße, Sprache und Hintergrund',
      notifications: 'Hinweise, wenn Hermes dich braucht, und ihre Töne',
      keybinds: 'Tasten für häufige Aktionen und wie du sie änderst',
      gateway: 'Computer, auf denen deine Agenten laufen, und wie du weitere verbindest',
      system: 'Prüfe, ob Hermes auf diesem Computer gut läuft, und behebe Probleme',
      about: 'Deine Version und wie du die neueste bekommst',
      documentation: 'Anleitungen und Antworten auf der Hermes-Website',
      plugins: 'Einstellungsseiten, die deine installierten Plugins hinzufügen',
      advanced: 'Start, Limits, Import und Export sowie weitere technische Optionen'
    }
  },
  es: {
    description: {
      firstVisit:
        'Cómo funciona Hermes para ti, con todos tus agentes. Los ajustes de un agente individual están en su página.',
      dismissed:
        'Estos ajustes se aplican a todos tus agentes. Cada agente tiene sus propios ajustes para el modelo que usa y los proveedores a los que se conecta.'
    },
    agentSettingsLink: 'Ir a los ajustes del agente',
    banner: {
      title: 'Estos ajustes se aplican a todos los agentes',
      body: 'Cada agente también tiene sus propios ajustes: su modelo de IA, sus instrucciones, sus herramientas y cuándo te pregunta primero. Cámbialos en la página del agente.',
      dismiss: 'Entendido',
      agentSettings: 'Ir a los ajustes del agente'
    },
    sections: {
      account: {
        title: 'Tu cuenta y tus datos',
        description: 'Quién ha iniciado sesión, tu plan, lo que has usado y tus chats anteriores.'
      },
      models: {
        title: 'Modelos',
        description: 'Elige el modelo principal, respaldos, subagentes y claves de proveedores.'
      },
      look: {
        title: 'Aspecto y avisos',
        description: 'Cómo se ve Hermes y cómo llama tu atención.'
      },
      computers: {
        title: 'Tus ordenadores',
        description: 'Dónde se ejecutan tus agentes y si Hermes funciona bien allí.'
      },
      help: {
        title: 'Ayuda y opciones avanzadas',
        description:
          'Actualizaciones, guías y opciones para usuarios avanzados. La mayoría nunca necesita las opciones avanzadas.'
      }
    },
    modelsRowLabel: 'Modelos y respaldos',
    rows: {
      billing: 'Tu cuenta Nous, tu plan y tu facturación',
      usage: 'Cuánta IA has usado, por modelo y por agente',
      sessions: 'Archivar chats antiguos y dónde empiezan los nuevos',
      models: 'Modelo principal, cadena de respaldo, delegación y modelos auxiliares',
      backup: 'Haz copia de seguridad de tus ajustes o muévelos a otro ordenador',
      providers: 'Gestiona las cuentas y claves API que el agente activo usa para acceder a los modelos de IA.',
      appearance: 'Claro u oscuro, tamaño del texto, idioma y fondo',
      notifications: 'Avisos cuando Hermes te necesita, y sus sonidos',
      keybinds: 'Teclas para acciones comunes y cómo cambiarlas',
      gateway: 'Ordenadores donde se ejecutan tus agentes y cómo conectar más',
      system: 'Comprueba que Hermes funciona bien en este ordenador y corrige problemas',
      about: 'Tu versión y cómo obtener la última',
      documentation: 'Guías y respuestas en el sitio de Hermes',
      plugins: 'Páginas de ajustes añadidas por tus complementos instalados',
      advanced: 'Inicio, límites, importación y exportación, y otras opciones técnicas'
    }
  },
  ja: {
    description: {
      firstVisit:
        'すべてのエージェントに共通する Hermes の動作です。個々のエージェントの設定は、そのエージェントのページにあります。',
      dismissed:
        'これらの設定はすべてのエージェントに適用されます。各エージェントには、使用するモデルや接続するプロバイダーの個別設定があります。'
    },
    agentSettingsLink: 'エージェント設定へ',
    banner: {
      title: 'これらの設定はすべてのエージェントに適用されます',
      body: '各エージェントにも独自の設定があります。AI モデル、指示、ツール、確認を求めるタイミングなどです。エージェントのページで変更できます。',
      dismiss: '了解',
      agentSettings: 'エージェント設定へ'
    },
    sections: {
      account: {
        title: 'アカウントとデータ',
        description: 'サインインしているユーザー、プラン、使用量、過去のチャット。'
      },
      models: {
        title: 'モデル',
        description: 'メインモデル、フォールバック、サブエージェント、プロバイダーキーを設定します。'
      },
      look: {
        title: '外観と通知',
        description: 'Hermes の見た目と、注意を引く方法。'
      },
      computers: {
        title: 'コンピューター',
        description: 'エージェントが動作する場所と、そこで Hermes が正常に動いているか。'
      },
      help: {
        title: 'ヘルプと詳細設定',
        description: '更新、ガイド、パワーユーザー向けのオプション。ほとんどの人に詳細設定は不要です。'
      }
    },
    modelsRowLabel: 'モデルとフォールバック',
    rows: {
      billing: 'Nous アカウント、プラン、請求',
      usage: 'モデル別・エージェント別の AI 使用量',
      sessions: '古いチャットのアーカイブと、新しいチャットの開始場所',
      models: 'メインモデル、フォールバック順序、サブエージェント、補助モデル',
      backup: '設定をバックアップしたり、別のコンピューターに移行できます',
      providers: 'アクティブなエージェントが AI モデルへのアクセスに使うアカウントと API キーを管理します。',
      appearance: 'ライトまたはダーク、文字サイズ、言語、背景',
      notifications: 'Hermes があなたを必要とするときの通知とサウンド',
      keybinds: 'よく使う操作のキーと、その変更方法',
      gateway: 'エージェントが動作するコンピューターと、さらに接続する方法',
      system: 'このコンピューターで Hermes が正常に動いているか確認し、問題を修正',
      about: 'バージョンと最新版の入手方法',
      documentation: 'Hermes のウェブサイトにあるガイドと回答',
      plugins: 'インストールしたプラグインが追加する設定ページ',
      advanced: '起動、制限、インポートとエクスポート、その他の技術的なオプション'
    }
  },
  zh: {
    description: {
      firstVisit: 'Hermes 如何为你服务，适用于所有智能体。单个智能体的设置位于该智能体页面。',
      dismissed: '这些设置适用于你的所有智能体。每个智能体都有自己的设置，用于其使用的模型和连接的提供商。'
    },
    agentSettingsLink: '前往智能体设置',
    banner: {
      title: '这些设置适用于所有智能体',
      body: '每个智能体也有自己的设置：AI 模型、指令、工具，以及何时先询问你。请在该智能体页面中更改。',
      dismiss: '知道了',
      agentSettings: '前往智能体设置'
    },
    sections: {
      account: {
        title: '你的账户与数据',
        description: '谁已登录、你的套餐、你的用量，以及过去的对话。'
      },
      models: {
        title: '模型',
        description: '配置主模型、备用回退、子智能体和提供商密钥。'
      },
      look: {
        title: '外观与提醒',
        description: 'Hermes 的外观，以及它如何引起你的注意。'
      },
      computers: {
        title: '你的计算机',
        description: '你的智能体在哪里运行，以及 Hermes 在那里是否运行良好。'
      },
      help: {
        title: '帮助与高级选项',
        description: '更新、指南和面向高级用户的选项。大多数人永远不需要高级选项。'
      }
    },
    modelsRowLabel: '模型与备用回退',
    rows: {
      billing: '你的 Nous 账户、套餐和账单',
      usage: '你已使用的 AI 用量，按模型和智能体划分',
      sessions: '归档旧对话，以及新对话的起始位置',
      models: '主模型、回退链、子智能体委派与辅助模型',
      backup: '备份你的设置，或将其迁移到另一台计算机',
      providers: '管理当前智能体用于访问 AI 模型的账户和 API 密钥。',
      appearance: '浅色或深色、文字大小、语言和背景',
      notifications: 'Hermes 需要你时的提醒，以及提示音',
      keybinds: '常用操作的按键，以及如何更改它们',
      gateway: '智能体运行的计算机，以及如何连接更多',
      system: '检查 Hermes 在此计算机上是否运行良好，并修复问题',
      about: '你的版本，以及如何获取最新版本',
      documentation: 'Hermes 网站上的指南和解答',
      plugins: '已安装插件添加的设置页面',
      advanced: '启动、限制、导入导出和其他技术选项'
    }
  },
  'zh-hant': {
    description: {
      firstVisit: 'Hermes 如何為你服務，適用於所有智慧體。單一智慧體的設定位於該智慧體頁面。',
      dismissed: '這些設定適用於你的所有智慧體。每個智慧體都有自己的設定，用於其使用的模型和連線的供應商。'
    },
    agentSettingsLink: '前往智慧體設定',
    banner: {
      title: '這些設定適用於所有智慧體',
      body: '每個智慧體也有自己的設定：AI 模型、指示、工具，以及何時先詢問你。請在該智慧體頁面中變更。',
      dismiss: '知道了',
      agentSettings: '前往智慧體設定'
    },
    sections: {
      account: {
        title: '你的帳戶與資料',
        description: '誰已登入、你的方案、你的用量，以及過去的對話。'
      },
      models: {
        title: '模型',
        description: '設定主模型、備用回退、子智慧體與供應商金鑰。'
      },
      look: {
        title: '外觀與提醒',
        description: 'Hermes 的外觀，以及它如何引起你的注意。'
      },
      computers: {
        title: '你的電腦',
        description: '你的智慧體在哪裡執行，以及 Hermes 在那裡是否運作良好。'
      },
      help: {
        title: '說明與進階選項',
        description: '更新、指南和適用於進階使用者的選項。大多數人永遠不需要進階選項。'
      }
    },
    modelsRowLabel: '模型與備用回退',
    rows: {
      billing: '你的 Nous 帳戶、方案和帳單',
      usage: '你已使用的 AI 用量，依模型和智慧體劃分',
      sessions: '封存舊對話，以及新對話的起始位置',
      models: '主模型、回退鏈、子智慧體委派與輔助模型',
      backup: '備份你的設定，或將其移轉到另一台電腦',
      providers: '管理目前智慧體用於存取 AI 模型的帳戶和 API 金鑰。',
      appearance: '淺色或深色、文字大小、語言和背景',
      notifications: 'Hermes 需要你時的提醒，以及提示音',
      keybinds: '常用操作的按鍵，以及如何變更它們',
      gateway: '智慧體執行的電腦，以及如何連線更多',
      system: '檢查 Hermes 在這台電腦上是否運作良好，並修正問題',
      about: '你的版本，以及如何取得最新版本',
      documentation: 'Hermes 網站上的指南和解答',
      plugins: '已安裝外掛新增的設定頁面',
      advanced: '啟動、限制、匯入匯出和其他技術選項'
    }
  },
  ru: {
    description: {
      firstVisit:
        'Как Hermes работает для вас — со всеми агентами. Настройки отдельного агента находятся на его странице.',
      dismissed:
        'Эти настройки применяются ко всем вашим агентам. У каждого агента есть свои настройки для используемой модели и подключённых провайдеров.'
    },
    agentSettingsLink: 'Перейти к настройкам агента',
    banner: {
      title: 'Эти настройки применяются ко всем агентам',
      body: 'У каждого агента также есть свои настройки: модель ИИ, инструкции, инструменты и когда он сначала спрашивает вас. Измените их на странице агента.',
      dismiss: 'Понятно',
      agentSettings: 'Перейти к настройкам агента'
    },
    sections: {
      account: {
        title: 'Аккаунт и данные',
        description: 'Кто вошёл, ваш тариф, что вы использовали и прошлые чаты.'
      },
      models: {
        title: 'Модели',
        description: 'Выберите основную модель, резервные модели, субагентов и ключи провайдеров.'
      },
      look: {
        title: 'Внешний вид и уведомления',
        description: 'Как выглядит Hermes и как он привлекает ваше внимание.'
      },
      computers: {
        title: 'Ваши компьютеры',
        description: 'Где работают ваши агенты и хорошо ли там работает Hermes.'
      },
      help: {
        title: 'Справка и дополнительные параметры',
        description:
          'Обновления, руководства и параметры для опытных пользователей. Большинству дополнительные параметры не нужны.'
      }
    },
    modelsRowLabel: 'Модели и резервы',
    rows: {
      billing: 'Ваш аккаунт Nous, тариф и оплата',
      usage: 'Сколько ИИ вы использовали, по моделям и агентам',
      sessions: 'Архивирование старых чатов и место начала новых',
      models: 'Основная модель, цепочка резервов, делегирование и вспомогательные модели',
      backup: 'Создайте резервную копию настроек или перенесите их на другой компьютер',
      providers: 'Управляйте аккаунтами и ключами API, которые активный агент использует для доступа к моделям ИИ.',
      appearance: 'Светлая или тёмная тема, размер текста, язык и фон',
      notifications: 'Уведомления, когда Hermes нужен вам, и их звуки',
      keybinds: 'Клавиши для частых действий и способы их изменения',
      gateway: 'Компьютеры, на которых работают ваши агенты, и подключение новых',
      system: 'Проверьте, что Hermes хорошо работает на этом компьютере, и устраните проблемы',
      about: 'Ваша версия и способ получить последнюю',
      documentation: 'Руководства и ответы на сайте Hermes',
      plugins: 'Страницы настроек, добавленные установленными плагинами',
      advanced: 'Запуск, лимиты, импорт и экспорт, а также другие технические параметры'
    }
  },
  ar: {
    description: {
      firstVisit: 'كيف يعمل Hermes من أجلك، عبر كل الوكلاء. توجد إعدادات الوكيل الواحد في صفحة ذلك الوكيل.',
      dismissed:
        'تنطبق هذه الإعدادات على كل وكلائك. لكل وكيل إعداداته الخاصة للنموذج الذي يستخدمه والمزوّدين الذين يتصل بهم.'
    },
    agentSettingsLink: 'الانتقال إلى إعدادات الوكيل',
    banner: {
      title: 'تنطبق هذه الإعدادات على كل وكيل',
      body: 'لكل وكيل أيضًا إعداداته الخاصة: نموذج الذكاء الاصطناعي والتعليمات والأدوات ومتى يسألك أولًا. غيّرها في صفحة الوكيل.',
      dismiss: 'حسنًا',
      agentSettings: 'الانتقال إلى إعدادات الوكيل'
    },
    sections: {
      account: {
        title: 'حسابك وبياناتك',
        description: 'من سجّل الدخول، وخطتك، وما استخدمته، ومحادثاتك السابقة.'
      },
      models: {
        title: 'النماذج',
        description: 'اختر النموذج الرئيسي والنماذج البديلة والوكلاء الفرعيين ومفاتيح المزوّدين.'
      },
      look: {
        title: 'المظهر والتنبيهات',
        description: 'كيف يبدو Hermes وكيف يلفت انتباهك.'
      },
      computers: {
        title: 'أجهزة الكمبيوتر',
        description: 'أين يعمل وكلاؤك، وما إذا كان Hermes يعمل جيدًا هناك.'
      },
      help: {
        title: 'المساعدة والخيارات المتقدمة',
        description:
          'التحديثات والأدلة والخيارات للمستخدمين المتقدمين. معظم الناس لا يحتاجون إلى الخيارات المتقدمة أبدًا.'
      }
    },
    modelsRowLabel: 'النماذج والبدائل',
    rows: {
      billing: 'حساب Nous وخطتك وفوترتك',
      usage: 'مقدار الذكاء الاصطناعي الذي استخدمته، حسب النموذج والوكيل',
      sessions: 'أرشفة المحادثات القديمة وأين تبدأ المحادثات الجديدة',
      models: 'النموذج الرئيسي وسلسلة البدائل وتفويض الوكلاء الفرعيين والنماذج المساعدة',
      backup: 'احتفظ بنسخة احتياطية من إعداداتك أو انقلها إلى حاسوب آخر',
      providers: 'إدارة الحسابات ومفاتيح API التي يستخدمها الوكيل النشط للوصول إلى نماذج الذكاء الاصطناعي.',
      appearance: 'فاتح أو داكن، وحجم النص، واللغة، والخلفية',
      notifications: 'التنبيهات عندما يحتاجك Hermes، وأصواتها',
      keybinds: 'مفاتيح الإجراءات الشائعة وكيفية تغييرها',
      gateway: 'أجهزة الكمبيوتر التي يعمل عليها وكلاؤك، وكيفية توصيل المزيد منها',
      system: 'تحقق من أن Hermes يعمل جيدًا على هذا الكمبيوتر، وأصلح المشكلات',
      about: 'إصدارك وكيفية الحصول على أحدث إصدار',
      documentation: 'الأدلة والإجابات على موقع Hermes',
      plugins: 'صفحات الإعدادات التي تضيفها الإضافات المثبّتة',
      advanced: 'بدء التشغيل والحدود والاستيراد والتصدير وخيارات تقنية أخرى'
    }
  }
}

const tr: SettingsHomeCopy = {
  description: {
    firstVisit:
      'Hermes’in sizin için her ajanınızda nasıl çalıştığı. Tek bir ajana ilişkin ayarlar o ajanın sayfasındadır.',
    dismissed:
      'Bu ayarlar bütün ajanlarınız için geçerlidir. Her ajanın kullandığı model ve bağlandığı sağlayıcılar için kendi ayarları vardır.'
  },
  agentSettingsLink: 'Ajan ayarlarına git',
  banner: {
    title: 'Bu ayarlar her ajan için geçerlidir',
    body: 'Her ajanın ayrıca kendi ayarları vardır: yapay zekâ modeli, yönergeleri, araçları ve sizden ne zaman izin isteyeceği. Bunları ajanın sayfasından değiştirin.',
    dismiss: 'Anlaşıldı',
    agentSettings: 'Ajan ayarlarına git'
  },
  sections: {
    account: {
      title: 'Hesabınız ve verileriniz',
      description: 'Kimle oturum açıldığı, planınız, ne kadar kullandığınız ve geçmiş sohbetleriniz.'
    },
    models: {
      title: 'Yapay zekâ modelleri',
      description: 'Bu ajanın yapay zekâ modellerine erişmek için kullandığı hesaplar ve anahtarlar.'
    },
    look: {
      title: 'Görünüm',
      description: 'Hermes’in görünümü ve dikkatinizi nasıl çektiği.'
    },
    computers: {
      title: 'Bilgisayarlarınız',
      description: 'Ajanlarınızın nerede çalıştığı ve Hermes’in orada sorunsuz çalışıp çalışmadığı.'
    },
    help: {
      title: 'Yardım ve gelişmiş',
      description: 'Güncellemeler, kılavuzlar ve ileri düzey seçenekler. Çoğu kullanıcıya Gelişmiş bölümü hiç gerekmez.'
    }
  },
  modelsRowLabel: 'Modeller ve yedekler',
  rows: {
    billing: 'Nous hesabınız, planınız ve faturalandırma',
    usage: 'Model ve ajan bazında ne kadar yapay zekâ kullandığınız',
    sessions: 'Eski sohbetleri arşivleme ve yeni sohbetlerin nerede başlatılacağı',
    models: 'Ana model, yedek model zinciri, alt ajan devri ve yardımcı modeller',
    backup: 'Ayarlarınızı yedekleyin veya başka bir bilgisayara taşıyın',
    providers: 'Etkin ajanın yapay zekâ modellerine erişmek için kullandığı hesapları ve API anahtarlarını yönetin.',
    appearance: 'Açık veya koyu tema, metin boyutu, dil ve arka plan',
    notifications: 'Hermes’in size ihtiyacı olduğunda uyarılar ve sesleri',
    keybinds: 'Ortak eylemler için kısayol tuşları ve bunların değiştirilmesi',
    gateway: 'Ajanlarınızın çalıştığı bilgisayarlar ve daha fazlasını bağlama',
    system: 'Hermes’in bu bilgisayarda sorunsuz çalıştığını denetleyin ve sorunları giderin',
    about: 'Sürümünüz ve en güncel sürümü edinme',
    documentation: 'Hermes web sitesinde kılavuzlar ve yanıtlar',
    plugins: 'Kurduğunuz eklentilerin eklediği ayar sayfaları',
    advanced: 'Başlatma, sınırlar, içe ve dışa aktarma ve diğer teknik seçenekler'
  }
}

export function settingsHomeCopy(locale: string): SettingsHomeCopy {
  return locale === 'tr' ? tr : COPY[isBundledLocale(locale) ? locale : 'en']
}

export function useSettingsHomeCopy(): SettingsHomeCopy {
  const { locale } = useI18n()

  return settingsHomeCopy(locale)
}
