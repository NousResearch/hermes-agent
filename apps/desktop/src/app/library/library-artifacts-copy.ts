import type { HostedAudience } from '@/api/hosted-artifacts'
import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

export type ArtifactScope = 'all' | 'mine' | 'shared'
export type ArtifactSort = 'created' | 'title' | 'updated'

/** The words of the Library's hosted artifacts: its shelf, its tab, and an open artifact. */
export interface LibraryArtifactsCopy {
  scopeLabel: string
  scope: Record<ArtifactScope, string>
  accessLabel: string
  anyAccess: string
  access: Record<HostedAudience, string>
  /** The signed-in link's name in the few letters a card has room for. */
  linkShort: string
  sort: Record<ArtifactSort, string>
  sharedBy: (name: string) => string
  invited: (count: number) => string
  suspended: string
  share: string
  openInPortal: string
  delete: string
  actions: (title: string) => string
  /** The Artifacts service could not be asked; the kept list is shown. */
  offline: string
  noMatches: string
  opening: (title: string) => string
  failed: string
  retry: string
  signedOut: string
}

const en: LibraryArtifactsCopy = {
  scopeLabel: 'Whose artifacts',
  scope: { all: 'All artifacts', mine: 'Mine', shared: 'Shared with me' },
  accessLabel: 'Access',
  anyAccess: 'Any access',
  access: {
    private: 'Private',
    team: 'Team',
    emails: 'Invited',
    link: 'Signed-in link',
    public: 'Public'
  },
  linkShort: 'Link',
  sort: { updated: 'Last updated', created: 'Newest', title: 'Title' },
  sharedBy: name => `Shared by ${name}`,
  invited: count => `Invited ${count}`,
  suspended: 'Suspended',
  share: 'Share',
  openInPortal: 'Open in Portal',
  delete: 'Delete',
  actions: title => `Actions for ${title}`,
  offline: 'Nous Portal could not be reached. This is the last list it gave.',
  noMatches: 'No matching artifacts',
  opening: title => `Opening ${title}`,
  failed: 'This artifact could not be opened.',
  retry: 'Try again',
  signedOut: 'Hermes is not signed in to Nous Portal on this machine.'
}

const fr: LibraryArtifactsCopy = {
  scopeLabel: 'Artefacts de qui',
  scope: { all: 'Tous les artefacts', mine: 'Les miens', shared: 'Partagés avec moi' },
  accessLabel: 'Accès',
  anyAccess: 'Tout accès',
  access: {
    private: 'Privé',
    team: 'Équipe',
    emails: 'Sur invitation',
    link: 'Lien avec connexion',
    public: 'Public'
  },
  linkShort: 'Lien',
  sort: { updated: 'Dernière mise à jour', created: 'Plus récents', title: 'Titre' },
  sharedBy: name => `Partagé par ${name}`,
  invited: count => `${count} invités`,
  suspended: 'Suspendu',
  share: 'Partager',
  openInPortal: 'Ouvrir dans Portal',
  delete: 'Supprimer',
  actions: title => `Actions pour ${title}`,
  offline: 'Nous Portal est injoignable. Voici la dernière liste reçue.',
  noMatches: 'Aucun artefact correspondant',
  opening: title => `Ouverture de ${title}`,
  failed: 'Impossible d’ouvrir cet artefact.',
  retry: 'Réessayer',
  signedOut: 'Hermes n’est pas connecté à Nous Portal sur cette machine.'
}

const de: LibraryArtifactsCopy = {
  scopeLabel: 'Wessen Artefakte',
  scope: { all: 'Alle Artefakte', mine: 'Meine', shared: 'Mit mir geteilt' },
  accessLabel: 'Zugriff',
  anyAccess: 'Jeder Zugriff',
  access: {
    private: 'Privat',
    team: 'Team',
    emails: 'Eingeladen',
    link: 'Link mit Anmeldung',
    public: 'Öffentlich'
  },
  linkShort: 'Link',
  sort: { updated: 'Zuletzt aktualisiert', created: 'Neueste', title: 'Titel' },
  sharedBy: name => `Geteilt von ${name}`,
  invited: count => `${count} eingeladen`,
  suspended: 'Gesperrt',
  share: 'Teilen',
  openInPortal: 'In Portal öffnen',
  delete: 'Löschen',
  actions: title => `Aktionen für ${title}`,
  offline: 'Nous Portal ist nicht erreichbar. Dies ist die zuletzt erhaltene Liste.',
  noMatches: 'Keine passenden Artefakte',
  opening: title => `${title} wird geöffnet`,
  failed: 'Dieses Artefakt konnte nicht geöffnet werden.',
  retry: 'Erneut versuchen',
  signedOut: 'Hermes ist auf diesem Rechner nicht bei Nous Portal angemeldet.'
}

const es: LibraryArtifactsCopy = {
  scopeLabel: 'De quién',
  scope: { all: 'Todos los artefactos', mine: 'Míos', shared: 'Compartidos conmigo' },
  accessLabel: 'Acceso',
  anyAccess: 'Cualquier acceso',
  access: {
    private: 'Privado',
    team: 'Equipo',
    emails: 'Invitados',
    link: 'Enlace con sesión',
    public: 'Público'
  },
  linkShort: 'Enlace',
  sort: { updated: 'Última actualización', created: 'Más recientes', title: 'Título' },
  sharedBy: name => `Compartido por ${name}`,
  invited: count => `${count} invitados`,
  suspended: 'Suspendido',
  share: 'Compartir',
  openInPortal: 'Abrir en Portal',
  delete: 'Eliminar',
  actions: title => `Acciones de ${title}`,
  offline: 'No se pudo contactar con Nous Portal. Esta es la última lista recibida.',
  noMatches: 'Ningún artefacto coincide',
  opening: title => `Abriendo ${title}`,
  failed: 'No se pudo abrir este artefacto.',
  retry: 'Reintentar',
  signedOut: 'Hermes no ha iniciado sesión en Nous Portal en esta máquina.'
}

const ja: LibraryArtifactsCopy = {
  scopeLabel: '対象',
  scope: { all: 'すべてのアーティファクト', mine: '自分のもの', shared: '共有されたもの' },
  accessLabel: 'アクセス',
  anyAccess: 'すべてのアクセス',
  access: {
    private: '非公開',
    team: 'チーム',
    emails: '招待',
    link: 'サインイン必須リンク',
    public: '公開'
  },
  linkShort: 'リンク',
  sort: { updated: '更新日', created: '新しい順', title: 'タイトル' },
  sharedBy: name => `${name} が共有`,
  invited: count => `${count} 人を招待`,
  suspended: '停止中',
  share: '共有',
  openInPortal: 'Portal で開く',
  delete: '削除',
  actions: title => `${title} の操作`,
  offline: 'Nous Portal に接続できません。前回取得した一覧を表示しています。',
  noMatches: '一致するアーティファクトはありません',
  opening: title => `${title} を開いています`,
  failed: 'このアーティファクトを開けませんでした。',
  retry: '再試行',
  signedOut: 'このマシンの Hermes は Nous Portal にサインインしていません。'
}

const zh: LibraryArtifactsCopy = {
  scopeLabel: '范围',
  scope: { all: '全部工件', mine: '我的', shared: '与我共享' },
  accessLabel: '访问权限',
  anyAccess: '任何访问权限',
  access: {
    private: '私密',
    team: '团队',
    emails: '受邀',
    link: '登录后可用的链接',
    public: '公开'
  },
  linkShort: '链接',
  sort: { updated: '最近更新', created: '最新', title: '标题' },
  sharedBy: name => `由 ${name} 共享`,
  invited: count => `已邀请 ${count} 人`,
  suspended: '已停用',
  share: '共享',
  openInPortal: '在 Portal 中打开',
  delete: '删除',
  actions: title => `${title} 的操作`,
  offline: '无法连接 Nous Portal。这是上次获取的列表。',
  noMatches: '没有匹配的工件',
  opening: title => `正在打开 ${title}`,
  failed: '无法打开此工件。',
  retry: '重试',
  signedOut: '这台机器上的 Hermes 尚未登录 Nous Portal。'
}

const zhHant: LibraryArtifactsCopy = {
  scopeLabel: '範圍',
  scope: { all: '全部成品', mine: '我的', shared: '與我共用' },
  accessLabel: '存取權限',
  anyAccess: '任何存取權限',
  access: {
    private: '私人',
    team: '團隊',
    emails: '受邀',
    link: '登入後可用的連結',
    public: '公開'
  },
  linkShort: '連結',
  sort: { updated: '最近更新', created: '最新', title: '標題' },
  sharedBy: name => `由 ${name} 共用`,
  invited: count => `已邀請 ${count} 人`,
  suspended: '已停用',
  share: '共用',
  openInPortal: '在 Portal 中開啟',
  delete: '刪除',
  actions: title => `${title} 的操作`,
  offline: '無法連線到 Nous Portal。這是上次取得的清單。',
  noMatches: '沒有相符的成品',
  opening: title => `正在開啟 ${title}`,
  failed: '無法開啟此成品。',
  retry: '重試',
  signedOut: '這台機器上的 Hermes 尚未登入 Nous Portal。'
}

const ru: LibraryArtifactsCopy = {
  scopeLabel: 'Чьи артефакты',
  scope: { all: 'Все артефакты', mine: 'Мои', shared: 'Доступные мне' },
  accessLabel: 'Доступ',
  anyAccess: 'Любой доступ',
  access: {
    private: 'Личный',
    team: 'Команда',
    emails: 'По приглашению',
    link: 'Ссылка со входом',
    public: 'Публичный'
  },
  linkShort: 'Ссылка',
  sort: { updated: 'Последнее обновление', created: 'Сначала новые', title: 'Название' },
  sharedBy: name => `Поделился: ${name}`,
  invited: count => `Приглашено: ${count}`,
  suspended: 'Приостановлен',
  share: 'Поделиться',
  openInPortal: 'Открыть в Portal',
  delete: 'Удалить',
  actions: title => `Действия: ${title}`,
  offline: 'Не удалось связаться с Nous Portal. Показан последний полученный список.',
  noMatches: 'Подходящих артефактов нет',
  opening: title => `Открывается: ${title}`,
  failed: 'Не удалось открыть этот артефакт.',
  retry: 'Повторить',
  signedOut: 'Hermes на этом компьютере не вошёл в Nous Portal.'
}

const ar: LibraryArtifactsCopy = {
  scopeLabel: 'منشورات من',
  scope: { all: 'كل المنشورات', mine: 'منشوراتي', shared: 'المشتركة معي' },
  accessLabel: 'الوصول',
  anyAccess: 'أي وصول',
  access: {
    private: 'خاص',
    team: 'الفريق',
    emails: 'مدعوون',
    link: 'رابط بتسجيل الدخول',
    public: 'عام'
  },
  linkShort: 'رابط',
  sort: { updated: 'آخر تحديث', created: 'الأحدث', title: 'العنوان' },
  sharedBy: name => `شاركه ${name}`,
  invited: count => `${count} مدعوين`,
  suspended: 'موقوف',
  share: 'مشاركة',
  openInPortal: 'فتح في Portal',
  delete: 'حذف',
  actions: title => `إجراءات ${title}`,
  offline: 'تعذّر الوصول إلى Nous Portal. هذه آخر قائمة وردت منه.',
  noMatches: 'لا توجد منشورات مطابقة',
  opening: title => `جارٍ فتح ${title}`,
  failed: 'تعذّر فتح هذا المنشور.',
  retry: 'إعادة المحاولة',
  signedOut: 'لم يسجّل Hermes الدخول إلى Nous Portal على هذا الجهاز.'
}

const COPY: Record<BundledLocale, LibraryArtifactsCopy> = { en, fr, de, es, ja, zh, 'zh-hant': zhHant, ru, ar }

export const libraryArtifactsCopy = redesignCopy('libraryArtifacts', COPY)

export function useLibraryArtifactsCopy(): LibraryArtifactsCopy {
  return libraryArtifactsCopy(useI18n().locale)
}
