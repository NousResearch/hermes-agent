import type { AgentCatalogRow } from '@/api/profiles'

export const paper = {
  name: 'daily-newspaper',
  title: 'Daily Newspaper',
  tier: 'official',
  bundled: true,
  category: 'everyday',
  maintainer: 'NousResearch',
  description: 'Read a short morning briefing.',
  instructions: 'Summarize the news and link to each source.',
  toolsets: ['web', 'memory', 'session_search', 'skills', 'cronjob'],
  starters: [{ label: 'Morning briefing', prompt: 'Review today’s top stories.' }],
  featured: 2
} satisfies AgentCatalogRow

export const tutor = {
  name: 'methods-tutor',
  title: 'Research Methods Tutor',
  tier: 'community',
  category: 'learning',
  maintainer: '@learnlab',
  description: 'Practice designing a study.',
  repo: 'https://github.com/learnlab/tutor',
  sha: 'a89bcdef0123456789abcdef0123456789abcdef',
  shaShort: 'a89bcde',
  docsUrl: 'https://learnlab.example/docs',
  image: 'https://raw.githubusercontent.com/learnlab/tutor/main/cover.webp',
  toolsets: ['clarify', 'vision', 'study_notes'],
  featured: 1
} satisfies AgentCatalogRow

export const rows: AgentCatalogRow[] = [
  paper,
  tutor,
  {
    ...tutor,
    name: 'research-desk',
    title: 'Research Desk',
    category: 'research',
    tier: 'verified',
    maintainer: '@desk',
    featured: undefined
  }
]
