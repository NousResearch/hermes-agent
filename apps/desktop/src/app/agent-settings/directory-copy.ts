import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

interface AgentDirectoryCopy {
  addSection: string
  createAgent: string
  importAgent: string
  sectionDialog: {
    create: string
    helper: string
    name: string
    title: string
  }
  yourAgents?: string
  allAgents?: string
  aiAccountsKeys?: string
  sharedByAllAgents?: string
  openInSettings?: string
}

const COPY: { en: AgentDirectoryCopy } & Partial<Record<BundledLocale, AgentDirectoryCopy>> = {
  en: {
    addSection: 'Add section',
    importAgent: 'Import agent from file…',
    createAgent: 'Create agent',
    sectionDialog: {
      title: 'Add section',
      name: 'Section name',
      create: 'Create section',
      helper:
        "Organize agents under a heading, like Clients. After you create it, use an agent's menu to move it here."
    },
    yourAgents: 'Your agents',
    allAgents: 'All agents',
    aiAccountsKeys: 'AI accounts & keys',
    sharedByAllAgents: 'Shared by all your agents. Managed in Settings.',
    openInSettings: 'Open in Settings'
  },
  fr: {
    addSection: 'Ajouter une section',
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
    addSection: 'Abschnitt hinzufügen',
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
    addSection: 'Añadir sección',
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
  ja: {
    addSection: 'セクションを追加',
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
    addSection: '添加分区',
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
    addSection: '新增分區',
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
    addSection: 'Добавить раздел',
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
    addSection: 'إضافة قسم',
    importAgent: 'استيراد وكيل من ملف…',
    createAgent: 'إنشاء وكيل',
    sectionDialog: {
      title: 'إضافة قسم',
      name: 'اسم القسم',
      create: 'إنشاء قسم',
      helper: 'نظّم الوكلاء تحت عنوان مثل العملاء. بعد إنشائه، استخدم قائمة الوكيل لنقله إلى هنا.'
    }
  },
  tr: {
    addSection: 'Bölüm ekle',
    importAgent: 'Ajanı dosyadan içe aktar…',
    createAgent: 'Ajan oluştur',
    sectionDialog: {
      title: 'Bölüm ekle',
      name: 'Bölüm adı',
      create: 'Bölüm oluştur',
      helper:
        'Ajanları “Müşteriler” gibi bir başlık altına yerleştirin. Oluşturduktan sonra bir ajanın menüsünden buraya taşıyabilirsiniz.'
    },
    yourAgents: 'Ajanlarınız',
    allAgents: 'Tüm ajanlar',
    aiAccountsKeys: 'Yapay zeka hesapları ve anahtarları',
    sharedByAllAgents: "Tüm ajanlarınız tarafından paylaşılır. Ayarlar'dan yönetilir.",
    openInSettings: "Ayarlar'da aç"
  }
}

export const agentDirectoryCopy = redesignCopy('agentDirectory', COPY)

export function useAgentDirectoryCopy() {
  const { locale } = useI18n()

  return agentDirectoryCopy(locale)
}
