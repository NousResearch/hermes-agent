import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

interface AgentDirectoryCopy {
  addSection: string
  /** The card's button; `chatWith` is what a screen reader hears, starting with the same word. */
  chat: string
  chatWith: (agent: string) => string
  createAgent: string
  importAgent: string
  /** Under "AI accounts & keys". */
  providersMeta: string
  sectionDialog: {
    create: string
    helper: string
    name: string
    title: string
  }
}

const COPY: Record<BundledLocale, AgentDirectoryCopy> = {
  en: {
    providersMeta: 'Each agent has its own keys and custom endpoints. Choose the agent in Settings.',
    addSection: 'Add section',
    chat: 'Chat',
    chatWith: agent => `Chat with ${agent}`,
    importAgent: 'Import agent from file…',
    createAgent: 'Create agent',
    sectionDialog: {
      title: 'Add section',
      name: 'Section name',
      create: 'Create section',
      helper: "Organize agents under a heading, like Clients. After you create it, use an agent's menu to move it here."
    }
  },
  fr: {
    providersMeta:
      'Chaque agent a ses propres clés et points de terminaison personnalisés. Choisissez l’agent dans les réglages.',
    addSection: 'Ajouter une section',
    chat: 'Discuter',
    chatWith: agent => `Discuter avec ${agent}`,
    importAgent: 'Importer un agent depuis un fichier…',
    createAgent: 'Créer un agent',
    sectionDialog: {
      title: 'Ajouter une section',
      name: 'Nom de la section',
      create: 'Créer la section',
      helper:
        'Organisez les agents sous un titre, comme Clients. Une fois la section créée, utilisez le menu d’un agent pour l’y déplacer.'
    }
  },
  de: {
    providersMeta: 'Jeder Agent hat eigene Schlüssel und eigene Endpunkte. Wähle den Agenten in den Einstellungen.',
    addSection: 'Abschnitt hinzufügen',
    chat: 'Chatten',
    chatWith: agent => `Chatten mit ${agent}`,
    importAgent: 'Agent aus Datei importieren…',
    createAgent: 'Agent erstellen',
    sectionDialog: {
      title: 'Abschnitt hinzufügen',
      name: 'Name des Abschnitts',
      create: 'Abschnitt erstellen',
      helper:
        'Ordne Agenten unter einer Überschrift wie Kunden an. Nachdem du den Abschnitt erstellt hast, kannst du einen Agenten über sein Menü hierher verschieben.'
    }
  },
  es: {
    providersMeta: 'Cada agente tiene sus propias claves y endpoints personalizados. Elige el agente en Ajustes.',
    addSection: 'Añadir sección',
    chat: 'Chatear',
    chatWith: agent => `Chatear con ${agent}`,
    importAgent: 'Importar agente desde archivo…',
    createAgent: 'Crear agente',
    sectionDialog: {
      title: 'Añadir sección',
      name: 'Nombre de la sección',
      create: 'Crear sección',
      helper:
        'Organiza agentes bajo un encabezado, como Clientes. Después de crearla, usa el menú de un agente para moverlo aquí.'
    }
  },
  'pt-br': {
    providersMeta: 'Cada agente tem as próprias chaves e endpoints personalizados. Escolha o agente nas Configurações.',
    addSection: 'Adicionar seção',
    chat: 'Conversar',
    chatWith: agent => `Conversar com ${agent}`,
    importAgent: 'Importar agente de um arquivo…',
    createAgent: 'Criar agente',
    sectionDialog: {
      title: 'Adicionar seção',
      name: 'Nome da seção',
      create: 'Criar seção',
      helper:
        'Organize agentes sob um título, como Clientes. Depois de criar a seção, use o menu de um agente para movê-lo para cá.'
    }
  },
  ja: {
    providersMeta: 'キーとカスタムエンドポイントはエージェントごとに異なります。設定でエージェントを選んでください。',
    addSection: 'セクションを追加',
    chat: 'チャット',
    chatWith: agent => `チャット: ${agent}`,
    importAgent: 'ファイルからエージェントを読み込む…',
    createAgent: 'エージェントを作成',
    sectionDialog: {
      title: 'セクションを追加',
      name: 'セクション名',
      create: 'セクションを作成',
      helper:
        '「クライアント」のような見出しの下にエージェントを整理します。作成後は、エージェントのメニューからここへ移動できます。'
    }
  },
  zh: {
    providersMeta: '每个智能体都有自己的密钥和自定义端点。请在设置中选择智能体。',
    addSection: '添加分区',
    chat: '聊天',
    chatWith: agent => `聊天：${agent}`,
    importAgent: '从文件导入智能体…',
    createAgent: '创建智能体',
    sectionDialog: {
      title: '添加分区',
      name: '分区名称',
      create: '创建分区',
      helper: '在“客户”这样的标题下整理智能体。创建后，使用智能体的菜单将其移到这里。'
    }
  },
  'zh-hant': {
    providersMeta: '每個智慧體都有自己的金鑰和自訂端點。請在設定中選擇智慧體。',
    addSection: '新增分區',
    chat: '聊天',
    chatWith: agent => `聊天：${agent}`,
    importAgent: '從檔案匯入智慧體…',
    createAgent: '建立智慧體',
    sectionDialog: {
      title: '新增分區',
      name: '分區名稱',
      create: '建立分區',
      helper: '在「客戶」這樣的標題下整理智慧體。建立後，使用智慧體的選單將其移到這裡。'
    }
  },
  ru: {
    providersMeta: 'У каждого агента свои ключи и эндпоинты. Выберите агента в настройках.',
    addSection: 'Добавить раздел',
    chat: 'Чат',
    chatWith: agent => `Чат с агентом ${agent}`,
    importAgent: 'Импортировать агента из файла…',
    createAgent: 'Создать агента',
    sectionDialog: {
      title: 'Добавить раздел',
      name: 'Название раздела',
      create: 'Создать раздел',
      helper:
        'Соберите агентов под заголовком, например «Клиенты». После создания используйте меню агента, чтобы переместить его сюда.'
    }
  },
  ar: {
    providersMeta: 'لكل وكيل مفاتيحه ونقاط نهايته المخصصة. اختر الوكيل من الإعدادات.',
    addSection: 'إضافة قسم',
    chat: 'دردشة',
    chatWith: agent => `دردشة مع ${agent}`,
    importAgent: 'استيراد وكيل من ملف…',
    createAgent: 'إنشاء وكيل',
    sectionDialog: {
      title: 'إضافة قسم',
      name: 'اسم القسم',
      create: 'إنشاء قسم',
      helper: 'نظّم الوكلاء تحت عنوان مثل العملاء. بعد إنشائه، استخدم قائمة الوكيل لنقله إلى هنا.'
    }
  }
}

export const agentDirectoryCopy = redesignCopy('agentDirectory', COPY)

export function useAgentDirectoryCopy() {
  const { locale } = useI18n()

  return agentDirectoryCopy(locale)
}
