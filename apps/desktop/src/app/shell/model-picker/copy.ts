export type ModelPickerLocale = 'ar' | 'de' | 'en' | 'es' | 'fr' | 'ja' | 'ko' | 'pt' | 'ru' | 'zh-CN' | 'zh-TW'

export interface ModelPickerCopy {
  allProviders: string
  alphabetical: string
  bestFor: string
  codingTasks: string
  everydayTasks: string
  favoritesOnly: string
  filter: string
  filterMenuLabel: string
  filterResults: string
  mostRecentlyUsed: string
  opensInNewTab: string
  providerFilterActive: string
  providerFilterAll: string
  providerMenuLabel: string
  show: string
  sortBy: string
  taskFilterFavorites: string
  taskFilterFavoritesAndSort: string
  taskFilterNone: string
  taskFilterSort: string
  aboutTaskRankings: string
  taskRankingsBody: string
  viewBench: string
}

const copy: Record<ModelPickerLocale, ModelPickerCopy> = {
  en: {
    aboutTaskRankings: 'About task rankings',
    allProviders: 'All providers',
    alphabetical: 'Alphabetical order',
    bestFor: 'Best for',
    codingTasks: 'Coding tasks',
    everydayTasks: 'Everyday tasks',
    favoritesOnly: 'Favorites only',
    filter: 'Filter',
    filterMenuLabel: 'Filter models',
    filterResults: 'Filter results',
    mostRecentlyUsed: 'Most recently used',
    opensInNewTab: ' (opens in a new tab)',
    providerFilterActive: 'Provider filter: {provider}',
    providerFilterAll: 'Provider filter: all providers',
    providerMenuLabel: 'Choose a provider',
    show: 'Show',
    sortBy: 'Sort by',
    taskFilterFavorites: 'Task filter: favorites only',
    taskFilterFavoritesAndSort: 'Task filter: favorites only, sorted by {sort}',
    taskFilterNone: 'Task filter: none',
    taskFilterSort: 'Task filter: sorted by {sort}',
    taskRankingsBody: 'Sorted by benchmark scores. Results may vary by task.',
    viewBench: 'View Hermes Bench'
  },
  ar: {
    aboutTaskRankings: 'حول ترتيب المهام',
    allProviders: 'كل المزوّدين',
    alphabetical: 'الترتيب الأبجدي',
    bestFor: 'الأنسب لـ',
    codingTasks: 'مهام البرمجة',
    everydayTasks: 'المهام اليومية',
    favoritesOnly: 'المفضلة فقط',
    filter: 'تصفية',
    filterMenuLabel: 'تصفية النماذج',
    filterResults: 'نتائج التصفية',
    mostRecentlyUsed: 'الأحدث استخدامًا',
    opensInNewTab: ' (يفتح في علامة تبويب جديدة)',
    providerFilterActive: 'عامل تصفية المزوّد: {provider}',
    providerFilterAll: 'عامل تصفية المزوّد: كل المزوّدين',
    providerMenuLabel: 'اختيار مزوّد',
    show: 'إظهار',
    sortBy: 'الترتيب حسب',
    taskFilterFavorites: 'عامل تصفية المهام: المفضلة فقط',
    taskFilterFavoritesAndSort: 'عامل تصفية المهام: المفضلة فقط، مرتبة حسب {sort}',
    taskFilterNone: 'عامل تصفية المهام: لا يوجد',
    taskFilterSort: 'عامل تصفية المهام: مرتبة حسب {sort}',
    taskRankingsBody: 'مرتبة حسب درجات المعايير. قد تختلف النتائج حسب المهمة.',
    viewBench: 'عرض Hermes Bench'
  },
  de: {
    aboutTaskRankings: 'Über Aufgaben-Rankings',
    allProviders: 'Alle Anbieter',
    alphabetical: 'Alphabetische Reihenfolge',
    bestFor: 'Am besten für',
    codingTasks: 'Programmieraufgaben',
    everydayTasks: 'Alltagsaufgaben',
    favoritesOnly: 'Nur Favoriten',
    filter: 'Filter',
    filterMenuLabel: 'Modelle filtern',
    filterResults: 'Filterergebnisse',
    mostRecentlyUsed: 'Zuletzt verwendet',
    opensInNewTab: ' (öffnet in einem neuen Tab)',
    providerFilterActive: 'Anbieterfilter: {provider}',
    providerFilterAll: 'Anbieterfilter: alle Anbieter',
    providerMenuLabel: 'Anbieter auswählen',
    show: 'Anzeigen',
    sortBy: 'Sortieren nach',
    taskFilterFavorites: 'Aufgabenfilter: nur Favoriten',
    taskFilterFavoritesAndSort: 'Aufgabenfilter: nur Favoriten, sortiert nach {sort}',
    taskFilterNone: 'Aufgabenfilter: keiner',
    taskFilterSort: 'Aufgabenfilter: sortiert nach {sort}',
    taskRankingsBody: 'Nach Benchmark-Ergebnissen sortiert. Die Ergebnisse können je nach Aufgabe variieren.',
    viewBench: 'Hermes Bench ansehen'
  },
  es: {
    aboutTaskRankings: 'Acerca de las clasificaciones de tareas',
    allProviders: 'Todos los proveedores',
    alphabetical: 'Orden alfabético',
    bestFor: 'Mejor para',
    codingTasks: 'Tareas de programación',
    everydayTasks: 'Tareas cotidianas',
    favoritesOnly: 'Solo favoritos',
    filter: 'Filtrar',
    filterMenuLabel: 'Filtrar modelos',
    filterResults: 'Resultados del filtro',
    mostRecentlyUsed: 'Usados recientemente',
    opensInNewTab: ' (se abre en una pestaña nueva)',
    providerFilterActive: 'Filtro de proveedor: {provider}',
    providerFilterAll: 'Filtro de proveedor: todos los proveedores',
    providerMenuLabel: 'Elegir un proveedor',
    show: 'Mostrar',
    sortBy: 'Ordenar por',
    taskFilterFavorites: 'Filtro de tareas: solo favoritos',
    taskFilterFavoritesAndSort: 'Filtro de tareas: solo favoritos, ordenados por {sort}',
    taskFilterNone: 'Filtro de tareas: ninguno',
    taskFilterSort: 'Filtro de tareas: ordenados por {sort}',
    taskRankingsBody: 'Ordenados por puntuaciones de benchmark. Los resultados pueden variar según la tarea.',
    viewBench: 'Ver Hermes Bench'
  },
  fr: {
    aboutTaskRankings: 'À propos des classements de tâches',
    allProviders: 'Tous les fournisseurs',
    alphabetical: 'Ordre alphabétique',
    bestFor: 'Idéal pour',
    codingTasks: 'Tâches de programmation',
    everydayTasks: 'Tâches quotidiennes',
    favoritesOnly: 'Favoris uniquement',
    filter: 'Filtrer',
    filterMenuLabel: 'Filtrer les modèles',
    filterResults: 'Résultats du filtre',
    mostRecentlyUsed: 'Utilisés récemment',
    opensInNewTab: ' (s’ouvre dans un nouvel onglet)',
    providerFilterActive: 'Filtre de fournisseur : {provider}',
    providerFilterAll: 'Filtre de fournisseur : tous les fournisseurs',
    providerMenuLabel: 'Choisir un fournisseur',
    show: 'Afficher',
    sortBy: 'Trier par',
    taskFilterFavorites: 'Filtre de tâches : favoris uniquement',
    taskFilterFavoritesAndSort: 'Filtre de tâches : favoris uniquement, triés par {sort}',
    taskFilterNone: 'Filtre de tâches : aucun',
    taskFilterSort: 'Filtre de tâches : triés par {sort}',
    taskRankingsBody: 'Triés par scores de benchmark. Les résultats peuvent varier selon la tâche.',
    viewBench: 'Voir Hermes Bench'
  },
  ja: {
    aboutTaskRankings: 'タスクランキングについて',
    allProviders: 'すべてのプロバイダー',
    alphabetical: 'アルファベット順',
    bestFor: '適したタスク',
    codingTasks: 'コーディング',
    everydayTasks: '日常的なタスク',
    favoritesOnly: 'お気に入りのみ',
    filter: 'フィルター',
    filterMenuLabel: 'モデルを絞り込む',
    filterResults: '絞り込み結果',
    mostRecentlyUsed: '最近使用した順',
    opensInNewTab: '（新しいタブで開きます）',
    providerFilterActive: 'プロバイダーフィルター: {provider}',
    providerFilterAll: 'プロバイダーフィルター: すべてのプロバイダー',
    providerMenuLabel: 'プロバイダーを選択',
    show: '表示',
    sortBy: '並べ替え',
    taskFilterFavorites: 'タスクフィルター: お気に入りのみ',
    taskFilterFavoritesAndSort: 'タスクフィルター: お気に入りのみ、{sort}',
    taskFilterNone: 'タスクフィルター: なし',
    taskFilterSort: 'タスクフィルター: {sort}',
    taskRankingsBody: 'ベンチマークスコアで並べ替えています。結果はタスクによって異なる場合があります。',
    viewBench: 'Hermes Bench を見る'
  },
  ko: {
    aboutTaskRankings: '작업 순위 정보',
    allProviders: '모든 제공자',
    alphabetical: '알파벳순',
    bestFor: '적합한 작업',
    codingTasks: '코딩 작업',
    everydayTasks: '일상 작업',
    favoritesOnly: '즐겨찾기만',
    filter: '필터',
    filterMenuLabel: '모델 필터',
    filterResults: '필터 결과',
    mostRecentlyUsed: '최근 사용순',
    opensInNewTab: ' (새 탭에서 열림)',
    providerFilterActive: '제공자 필터: {provider}',
    providerFilterAll: '제공자 필터: 모든 제공자',
    providerMenuLabel: '제공자 선택',
    show: '표시',
    sortBy: '정렬 기준',
    taskFilterFavorites: '작업 필터: 즐겨찾기만',
    taskFilterFavoritesAndSort: '작업 필터: 즐겨찾기만, {sort}',
    taskFilterNone: '작업 필터: 없음',
    taskFilterSort: '작업 필터: {sort}',
    taskRankingsBody: '벤치마크 점수로 정렬됩니다. 결과는 작업에 따라 달라질 수 있습니다.',
    viewBench: 'Hermes Bench 보기'
  },
  pt: {
    aboutTaskRankings: 'Sobre as classificações de tarefas',
    allProviders: 'Todos os provedores',
    alphabetical: 'Ordem alfabética',
    bestFor: 'Melhor para',
    codingTasks: 'Tarefas de programação',
    everydayTasks: 'Tarefas do dia a dia',
    favoritesOnly: 'Somente favoritos',
    filter: 'Filtrar',
    filterMenuLabel: 'Filtrar modelos',
    filterResults: 'Resultados do filtro',
    mostRecentlyUsed: 'Usados recentemente',
    opensInNewTab: ' (abre em uma nova aba)',
    providerFilterActive: 'Filtro de provedor: {provider}',
    providerFilterAll: 'Filtro de provedor: todos os provedores',
    providerMenuLabel: 'Escolher um provedor',
    show: 'Mostrar',
    sortBy: 'Ordenar por',
    taskFilterFavorites: 'Filtro de tarefas: somente favoritos',
    taskFilterFavoritesAndSort: 'Filtro de tarefas: somente favoritos, ordenados por {sort}',
    taskFilterNone: 'Filtro de tarefas: nenhum',
    taskFilterSort: 'Filtro de tarefas: ordenados por {sort}',
    taskRankingsBody: 'Ordenados por pontuações de benchmark. Os resultados podem variar conforme a tarefa.',
    viewBench: 'Ver Hermes Bench'
  },
  ru: {
    aboutTaskRankings: 'О рейтингах задач',
    allProviders: 'Все провайдеры',
    alphabetical: 'По алфавиту',
    bestFor: 'Лучше всего для',
    codingTasks: 'Задачи программирования',
    everydayTasks: 'Повседневные задачи',
    favoritesOnly: 'Только избранные',
    filter: 'Фильтр',
    filterMenuLabel: 'Фильтр моделей',
    filterResults: 'Результаты фильтра',
    mostRecentlyUsed: 'Недавно использованные',
    opensInNewTab: ' (открывается в новой вкладке)',
    providerFilterActive: 'Фильтр провайдера: {provider}',
    providerFilterAll: 'Фильтр провайдера: все провайдеры',
    providerMenuLabel: 'Выбрать провайдера',
    show: 'Показать',
    sortBy: 'Сортировать по',
    taskFilterFavorites: 'Фильтр задач: только избранные',
    taskFilterFavoritesAndSort: 'Фильтр задач: только избранные, сортировка по {sort}',
    taskFilterNone: 'Фильтр задач: нет',
    taskFilterSort: 'Фильтр задач: сортировка по {sort}',
    taskRankingsBody: 'Сортировка по результатам тестов. Результаты могут зависеть от задачи.',
    viewBench: 'Открыть Hermes Bench'
  },
  'zh-CN': {
    aboutTaskRankings: '关于任务排名',
    allProviders: '所有提供商',
    alphabetical: '按字母顺序',
    bestFor: '最适合',
    codingTasks: '编程任务',
    everydayTasks: '日常任务',
    favoritesOnly: '仅收藏',
    filter: '筛选',
    filterMenuLabel: '筛选模型',
    filterResults: '筛选结果',
    mostRecentlyUsed: '最近使用',
    opensInNewTab: '（在新标签页中打开）',
    providerFilterActive: '提供商筛选：{provider}',
    providerFilterAll: '提供商筛选：所有提供商',
    providerMenuLabel: '选择提供商',
    show: '显示',
    sortBy: '排序方式',
    taskFilterFavorites: '任务筛选：仅收藏',
    taskFilterFavoritesAndSort: '任务筛选：仅收藏，按{sort}排序',
    taskFilterNone: '任务筛选：无',
    taskFilterSort: '任务筛选：按{sort}排序',
    taskRankingsBody: '按基准分数排序。结果可能因任务而异。',
    viewBench: '查看 Hermes Bench'
  },
  'zh-TW': {
    aboutTaskRankings: '關於任務排名',
    allProviders: '所有供應商',
    alphabetical: '依字母順序',
    bestFor: '最適合',
    codingTasks: '程式設計任務',
    everydayTasks: '日常任務',
    favoritesOnly: '僅收藏',
    filter: '篩選',
    filterMenuLabel: '篩選模型',
    filterResults: '篩選結果',
    mostRecentlyUsed: '最近使用',
    opensInNewTab: '（在新分頁中開啟）',
    providerFilterActive: '供應商篩選：{provider}',
    providerFilterAll: '供應商篩選：所有供應商',
    providerMenuLabel: '選擇供應商',
    show: '顯示',
    sortBy: '排序方式',
    taskFilterFavorites: '任務篩選：僅收藏',
    taskFilterFavoritesAndSort: '任務篩選：僅收藏，依{sort}排序',
    taskFilterNone: '任務篩選：無',
    taskFilterSort: '任務篩選：依{sort}排序',
    taskRankingsBody: '依基準分數排序。結果可能因任務而異。',
    viewBench: '查看 Hermes Bench'
  }
}

const aliases: Record<string, ModelPickerLocale> = {
  ar: 'ar',
  'ar-ae': 'ar',
  'ar-eg': 'ar',
  'ar-sa': 'ar',
  de: 'de',
  'de-at': 'de',
  'de-ch': 'de',
  en: 'en',
  'en-gb': 'en',
  'en-us': 'en',
  es: 'es',
  'es-419': 'es',
  'es-es': 'es',
  'es-mx': 'es',
  fr: 'fr',
  'fr-ca': 'fr',
  'fr-fr': 'fr',
  ja: 'ja',
  'ja-jp': 'ja',
  ko: 'ko',
  'ko-kr': 'ko',
  pt: 'pt',
  ru: 'ru',
  'ru-ru': 'ru',
  'pt-br': 'pt',
  'pt-pt': 'pt',
  zh: 'zh-CN',
  'zh-cn': 'zh-CN',
  'zh-hans': 'zh-CN',
  'zh-sg': 'zh-CN',
  'zh-hant': 'zh-TW',
  'zh-tw': 'zh-TW'
}

/** Resolve any app locale to the copy table this surface ships. Unknown locales
 *  read English, never an empty table. */
export function modelPickerCopy(locale: string): ModelPickerCopy {
  const key = locale.trim().toLowerCase().replace(/_/g, '-')

  return copy[aliases[key] ?? aliases[key.split('-')[0]] ?? 'en']
}

/** Fill `{name}` placeholders without ever interpolating user content. */
export function formatModelPickerCopy(template: string, values: Record<string, string>): string {
  return template.replace(/\{(\w+)\}/g, (match, name: string) => values[name] ?? match)
}
