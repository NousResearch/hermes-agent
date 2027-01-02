/**
 * Skills category taxonomy for the filters menu.
 *
 * Raw skill categories come straight from the feed: case variants ("Ai Agents"),
 * slug variants ("ai-agents") and near-slugs ("ecommerce" / "e-commerce") all
 * describe the same category. This module folds those into one display entry
 * per category, remembers every raw key it folded, and files each entry under
 * one of the eleven parent groups. Anything the table does not know lands in
 * "Other", last.
 */
export type CategoryCheckState = 'checked' | 'mixed' | 'unchecked'

export interface SkillCategory {
  /** Canonical lower-case key shared by every raw variant. */
  key: string
  label: string
  /** Parent group label; `Other` for categories absent from the table. */
  parent: string
  /** Raw `entry.category` values folded into this entry. */
  values: string[]
  count: number
}

export interface SkillCategoryGroup {
  label: string
  categories: SkillCategory[]
  count: number
  /** Every raw key under the parent; toggling the parent toggles this set. */
  values: string[]
}

export interface SkillCategoryGrouping {
  /** Parents, largest first; `Other` always last when present. */
  groups: SkillCategoryGroup[]
  /** Every canonical category, parent order then count. */
  categories: SkillCategory[]
  /** Canonical option count; the grouped menu engages above ten. */
  total: number
}

export const OTHER_CATEGORY_PARENT = 'Other'

/**
 * The categorisation table. Raw names are display forms or slugs; matching
 * normalises both sides, so `Simulation and Modeling` also matches
 * `simulation-and-modeling`.
 */
export const SKILLS_CATEGORY_PARENTS: ReadonlyArray<readonly [string, readonly string[]]> = [
  [
    'Science & research',
    [
      'science',
      'Simulation and Modeling',
      'Data Science',
      'Robotics',
      'research',
      'Robotics Simulation',
      'Quantum Computing',
      'reference',
      'AV Simulation',
      'In-Vehicle Computing',
      'photonics',
      'industrial-automation',
      'archives',
      'knowledge',
      'geoscience',
      'open-data',
      'knowledge-graph',
      'astronomy'
    ]
  ],
  [
    'AI',
    [
      'Training AI',
      'Vision AI',
      'GPU Development',
      'Inference AI',
      'Physical AI',
      'Agentic AI',
      'Conversational AI',
      'AI Factory',
      'Decision Optimization',
      'AI Storage',
      'Digital Twins',
      'ml-platforms',
      'ai-models',
      'ai-agents',
      'ai-content-generation',
      'image-generation',
      'ai-tooling',
      'prompt-engineering'
    ]
  ],
  [
    'Developer tools',
    [
      'Networking',
      'Infrastructure',
      'browser',
      'developer-tools',
      'Cybersecurity',
      'developer-docs',
      'search',
      'testing',
      'telecom',
      'content-monitoring',
      'web-monitoring',
      'app-builders',
      'domains',
      'site-navigation',
      'document-intelligence',
      'personal-site',
      'media-monitoring',
      'documentation',
      'security-compliance',
      'data-scraping',
      'data-extraction'
    ]
  ],
  [
    'Travel & places',
    [
      'real-estate',
      'travel',
      'logistics',
      'automotive',
      'transportation',
      'weather',
      'directory',
      'events',
      'tickets',
      'vacation-rentals',
      'car-rental',
      'home-services',
      'ev-charging',
      'transit',
      'local-business',
      'ticketing',
      'aviation',
      'navigation',
      'appointments',
      'lodging',
      'pets',
      'repair'
    ]
  ],
  [
    'Shopping',
    [
      'marketplace',
      'ecommerce',
      'shopping',
      'retail',
      'grocery',
      'luxury-retail',
      'procurement',
      'e-commerce',
      'auctions',
      'ecommerce-tools',
      'ecommerce-marketplace',
      'groceries',
      'shopping-research',
      'ecommerce-electronics',
      'cause-commerce',
      'electronics-sourcing',
      'ecommerce-procurement',
      'jewelry',
      'reviews',
      'electronics-distribution',
      'product-discovery',
      'b2b-marketplace',
      'wholesale-ordering',
      'agent-commerce',
      'agent-marketplace',
      'product-search',
      'quick-commerce',
      'wholesale',
      'product-research'
    ]
  ],
  [
    'Money & business',
    [
      'finance',
      'legal',
      'lead-generation',
      'account-management',
      'analytics',
      'licensing-verification',
      'personal-finance',
      'compliance',
      'payments',
      'support',
      'seo-aeo',
      'advertising',
      'credit-cards',
      'insurance',
      'corporate-data',
      'tech-support',
      'crypto-data',
      'business-intelligence',
      'smb-finance',
      'accounting',
      'legal-research',
      'trading',
      'prediction-markets',
      'trade-data',
      'author-marketing',
      'economic-data',
      'trade-shows',
      'business-data',
      'market-research',
      'financial-news',
      'fintech',
      'crypto',
      'investing',
      'licensing',
      'banking'
    ]
  ],
  [
    'Entertainment',
    [
      'sports',
      'news',
      'entertainment',
      'Gaming',
      'media',
      'music',
      'outdoors',
      'content',
      'social',
      'publishing',
      'social-media',
      'hunting-and-wildlife',
      'streaming',
      'pinball',
      'video',
      'books',
      'communications',
      'news-aggregator',
      'photo-editing',
      'games',
      'community',
      'architecture',
      'chess',
      'news-blog',
      'climbing',
      'outdoor-recreation',
      'recreation'
    ]
  ],
  [
    'Government',
    [
      'government',
      'government-grants',
      'government-benefits',
      'veterans-services',
      'government-records',
      'government-forms',
      'government-directory',
      'volunteering',
      'civic',
      'government-trade',
      'civic-data',
      'government-data'
    ]
  ],
  [
    'Food & dining',
    [
      'restaurants',
      'food-delivery',
      'food-recipes',
      'food-and-drink',
      'food-ordering',
      'food-and-cooking',
      'recipes',
      'food'
    ]
  ],
  [
    'Jobs & learning',
    [
      'jobs',
      'productivity',
      'careers',
      'education',
      'job-search',
      'career-assessment',
      'employer-reviews',
      'ats',
      'freelancing',
      'educacion'
    ]
  ],
  [
    'Health & fitness',
    ['healthcare', 'fitness', 'health', 'fitness-wellness', 'health-benefits', 'wellness', 'health-recovery']
  ]
]

const PARENT_ORDER = new Map(SKILLS_CATEGORY_PARENTS.map(([parent], index) => [parent, index]))

/** Feed keys that normalise differently but mean the same category. */
const KEY_ALIASES: Record<string, string> = {
  educacion: 'education'
}

/** Acronyms and phrases the feed's raw casing gets wrong. */
const ACRONYM_WORDS = new Map(
  [
    'aeo',
    'ai',
    'api',
    'ats',
    'av',
    'b2b',
    'cms',
    'crm',
    'erp',
    'ev',
    'gpu',
    'http',
    'json',
    'llm',
    'ml',
    'ocr',
    'saas',
    'seo',
    'smb',
    'sms',
    'sql',
    'tts',
    'ui',
    'url',
    'ux'
  ].map(word => [word, word.toUpperCase()])
)

const LABEL_OVERRIDES: Record<string, string> = {
  ai: 'AI',
  'ai agents': 'AI Agents',
  'ai content generation': 'AI Content Generation',
  'ai models': 'AI Models',
  'ai tooling': 'AI Tooling',
  ats: 'ATS',
  'av simulation': 'AV Simulation',
  'b2b marketplace': 'B2B Marketplace',
  'e commerce': 'E-commerce',
  'e commerce electronics': 'E-commerce Electronics',
  'e commerce marketplace': 'E-commerce Marketplace',
  'e commerce procurement': 'E-commerce Procurement',
  'e commerce tools': 'E-commerce Tools',
  'ev charging': 'EV Charging',
  'gpu development': 'GPU Development',
  'ml platforms': 'ML Platforms',
  'seo aeo': 'SEO & AEO',
  'smb finance': 'SMB Finance'
}

/** Matching key: case, punctuation and separator insensitive. */
export function categoryKey(value: string): string {
  const normalized = value
    .normalize('NFD')
    .replace(/\p{Diacritic}/gu, '')
    .toLowerCase()
    .replace(/&/g, ' and ')
    .replace(/[^a-z0-9]+/g, ' ')
    .replace(/\becommerce\b/g, 'e commerce')
    .replace(/\s+/g, ' ')
    .trim()

  return KEY_ALIASES[normalized] ?? normalized
}

/** Display label for a category, with known acronym fixes. */
export function categoryLabel(value: string): string {
  const key = categoryKey(value)

  if (LABEL_OVERRIDES[key]) {
    return LABEL_OVERRIDES[key]
  }

  // Feed labels that already carry capitals ("AI Factory", "Gaming") are kept;
  // slugs and all-lower-case names are title-cased like the old chip label.
  const label =
    /[A-Z]/.test(value) && !/^[a-z0-9]+(?:[-_][a-z0-9]+)+$/.test(value)
      ? value.replace(/[-_]+/g, ' ').replace(/\s+/g, ' ').trim()
      : value
          .replace(/[-_]+/g, ' ')
          .replace(/\s+/g, ' ')
          .trim()
          .replace(/\b\w/g, character => character.toUpperCase())

  return label
    .split(' ')
    .map(word => ACRONYM_WORDS.get(word.toLowerCase().replace(/[^a-z0-9]/g, '')) ?? word)
    .join(' ')
}

/** Lookup entry for a raw name: its parent and canonical display label. */
interface TaxonomyEntry {
  parent: string
  label: string
}

const TAXONOMY = new Map<string, TaxonomyEntry>()
for (const [parent, names] of SKILLS_CATEGORY_PARENTS) {
  for (const name of names) {
    const key = categoryKey(name)
    if (!TAXONOMY.has(key)) {
      TAXONOMY.set(key, { parent, label: categoryLabel(name) })
    }
  }
}

/**
 * Fold raw facet rows into canonical categories and their parent groups.
 * Raw counts are summed per canonical category, so a variant split across the
 * feed reads once with its true total.
 */
export function skillCategoryGrouping(
  rows: ReadonlyArray<readonly [string, { readonly label: string; readonly count: number }]>
): SkillCategoryGrouping {
  const categories = new Map<string, SkillCategory>()

  for (const [value, meta] of rows) {
    const key = categoryKey(meta.label || value)
    const existing = categories.get(key)

    if (existing) {
      existing.count += meta.count
      if (!existing.values.includes(value)) {
        existing.values.push(value)
      }
      continue
    }

    const taxonomy = TAXONOMY.get(key)
    categories.set(key, {
      key,
      label: taxonomy?.label ?? categoryLabel(meta.label || value),
      parent: taxonomy?.parent ?? OTHER_CATEGORY_PARENT,
      values: [value],
      count: meta.count
    })
  }

  const byParent = new Map<string, SkillCategory[]>()
  for (const category of categories.values()) {
    const list = byParent.get(category.parent)
    if (list) {
      list.push(category)
    } else {
      byParent.set(category.parent, [category])
    }
  }

  const groups: SkillCategoryGroup[] = [...byParent]
    .map(([label, list]) => {
      const sorted = list.sort((a, b) => a.label.localeCompare(b.label))
      return {
        label,
        categories: [...list].sort((a, b) => b.count - a.count || a.label.localeCompare(b.label)),
        count: sorted.reduce((sum, category) => sum + category.count, 0),
        values: sorted.flatMap(category => category.values)
      }
    })
    .sort((a, b) => {
      if (a.label === OTHER_CATEGORY_PARENT) {
        return 1
      }
      if (b.label === OTHER_CATEGORY_PARENT) {
        return -1
      }

      return (
        b.count - a.count ||
        (PARENT_ORDER.get(a.label) ?? Number.MAX_SAFE_INTEGER) -
          (PARENT_ORDER.get(b.label) ?? Number.MAX_SAFE_INTEGER)
      )
    })

  return {
    groups,
    categories: groups.flatMap(group => group.categories),
    total: categories.size
  }
}

/** `checked` only when every raw value under the parent is selected. */
export function categoryCheckState(values: readonly string[], selected: readonly string[]): CategoryCheckState {
  const selectedSet = new Set(selected)
  const picked = values.reduce((count, value) => count + Number(selectedSet.has(value)), 0)

  return picked === 0 ? 'unchecked' : picked === values.length ? 'checked' : 'mixed'
}

/** Distinct canonical categories behind a raw selection; one merged pick counts once. */
export function distinctCategoryCount(
  values: readonly string[],
  grouping: SkillCategoryGrouping | null = null
): number {
  return new Set(
    values.map(
      value =>
        grouping?.categories.find(category => category.values.includes(value) || category.key === categoryKey(value))
          ?.key ?? categoryKey(value)
    )
  ).size
}

/** Every raw feed key folded into the canonical category behind `value`. */
export function categoryValues(value: string, grouping: SkillCategoryGrouping): string[] {
  const key = categoryKey(value)
  return (
    grouping.categories.find(category => category.values.includes(value) || category.key === key)?.values ?? [value]
  )
}
