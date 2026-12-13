interface SettlementCopy {
  settle: string
  settled: string
  restore: string
  undo: string
  protected: string
  failed: string
  inactivity: string
  inactivityHint: string
  never: string
}
const en: SettlementCopy = {
  settle: 'Settle',
  settled: 'Settled',
  restore: 'Return to Active',
  undo: 'Undo',
  protected: 'Read new results and resolve active work or requests before settling.',
  failed: 'Could not update settlement. Refresh and try again.',
  inactivity: 'Settle inactive chats',
  inactivityHint:
    'Opt in to settle read, idle chats while Desktop is open. Archive always takes precedence, including a seven-day archive rule.',
  never: 'Never'
}
const copies: Record<string, SettlementCopy> = {
  en,
  ru: {
    settle: 'Отметить разобранным',
    settled: 'Разобранные',
    restore: 'Вернуть в активные',
    undo: 'Отменить',
    protected: 'Прочитайте новые результаты и завершите активную работу или запросы.',
    failed: 'Не удалось обновить состояние. Обновите и повторите.',
    inactivity: 'Разбирать неактивные чаты',
    inactivityHint:
      'По желанию отмечать прочитанные неактивные чаты, пока Desktop открыт. Архивация имеет приоритет, включая правило семи дней.',
    never: 'Никогда'
  },
  de: {
    settle: 'Erledigt markieren',
    settled: 'Erledigt',
    restore: 'Zurück zu Aktiv',
    undo: 'Rückgängig',
    protected: 'Neue Ergebnisse lesen und aktive Arbeit oder Anfragen zuerst klären.',
    failed: 'Status konnte nicht aktualisiert werden. Neu laden und erneut versuchen.',
    inactivity: 'Inaktive Chats erledigt markieren',
    inactivityHint:
      'Optional gelesene, ruhende Chats markieren, während Desktop geöffnet ist. Archivierung hat Vorrang, auch die Sieben-Tage-Regel.',
    never: 'Nie'
  },
  es: {
    settle: 'Resolver',
    settled: 'Resueltos',
    restore: 'Volver a Activos',
    undo: 'Deshacer',
    protected: 'Lee los resultados nuevos y resuelve el trabajo o las solicitudes pendientes.',
    failed: 'No se pudo actualizar el estado. Actualiza e inténtalo de nuevo.',
    inactivity: 'Resolver chats inactivos',
    inactivityHint:
      'Opción para chats leídos e inactivos con Desktop abierto. El archivado tiene prioridad, incluida la regla de siete días.',
    never: 'Nunca'
  },
  fr: {
    settle: 'Classer comme traité',
    settled: 'Traités',
    restore: 'Rendre actif',
    undo: 'Annuler',
    protected: 'Lisez les nouveaux résultats et résolvez les tâches ou demandes en cours.',
    failed: 'Impossible de modifier cet état. Actualisez et réessayez.',
    inactivity: 'Classer les discussions inactives',
    inactivityHint:
      'Option pour les discussions lues et inactives lorsque Desktop est ouvert. L’archivage reste prioritaire, y compris après sept jours.',
    never: 'Jamais'
  },
  ja: {
    settle: '対応済みにする',
    settled: '対応済み',
    restore: 'アクティブに戻す',
    undo: '元に戻す',
    protected: '新しい結果を読み、実行中の作業やリクエストに対応してください。',
    failed: '状態を更新できませんでした。再読み込みしてやり直してください。',
    inactivity: '未使用のチャットを対応済みにする',
    inactivityHint:
      'Desktop 起動中に既読で待機中のチャットを自動整理します。7日間の設定を含め、アーカイブが優先されます。',
    never: 'しない'
  },
  zh: {
    settle: '设为已处理',
    settled: '已处理',
    restore: '恢复活跃',
    undo: '撤销',
    protected: '请先阅读新结果并处理正在运行的工作或请求。',
    failed: '无法更新状态。请刷新后重试。',
    inactivity: '整理闲置聊天',
    inactivityHint: '可选：Desktop 打开时整理已读且空闲的聊天。归档优先，包括七天归档规则。',
    never: '从不'
  },
  'zh-hant': {
    settle: '設為已處理',
    settled: '已處理',
    restore: '恢復活躍',
    undo: '復原',
    protected: '請先閱讀新結果並處理執行中的工作或請求。',
    failed: '無法更新狀態。請重新整理後再試。',
    inactivity: '整理閒置聊天',
    inactivityHint: '選用：Desktop 開啟時整理已讀且閒置的聊天。封存優先，包括七天封存規則。',
    never: '永不'
  },
  ar: {
    settle: 'وضع علامة تمت المعالجة',
    settled: 'تمت المعالجة',
    restore: 'إعادة إلى النشط',
    undo: 'تراجع',
    protected: 'اقرأ النتائج الجديدة وعالج العمل أو الطلبات النشطة أولاً.',
    failed: 'تعذر تحديث الحالة. حدّث وحاول مجددًا.',
    inactivity: 'معالجة المحادثات غير النشطة',
    inactivityHint: 'خيار للمحادثات المقروءة والخاملة أثناء فتح التطبيق. للأرشفة الأولوية، بما فيها قاعدة السبعة أيام.',
    never: 'أبدًا'
  }
}
export const settlementCopy = (locale: string): SettlementCopy => copies[locale] ?? en
