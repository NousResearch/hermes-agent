/** Example asks reviewed with the app, for first-party skills and connector apps. They ship in this
 *  bundle on purpose: a skill feed, a hub listing or a connector service never supplies the text, so
 *  nothing remote can put words in a user's composer. Each one only becomes an editable draft. */

type StarterLibrary = Readonly<Record<string, readonly string[]>>

const SKILL_STARTERS: StarterLibrary = Object.freeze({
  arxiv: ['Find three recent arXiv papers on retrieval-augmented generation and summarize each in two lines'],
  github: ['List the open pull requests in this repository that are waiting on my review'],
  pdf: ['Pull the tables out of the PDF I attach next into a spreadsheet'],
  'systematic-debugging': ['Help me find the root cause of the failing test I paste next, one hypothesis at a time'],
  'weekly-review-planning': ['Run my weekly review: what I finished, what stalled and what to plan next week']
})

const CONNECTOR_STARTERS: StarterLibrary = Object.freeze({
  github: ['Summarize the issues opened on my main repository this week'],
  gmail: ['Draft a polite reply to the most recent email in my inbox, without sending it'],
  linear: ['List my open Linear issues by priority'],
  notion: ['Find my Notion pages edited this week and list their titles'],
  slack: ['Summarize the unread messages in my most active Slack channel']
})

const lookup = (library: StarterLibrary, key: string): string[] =>
  Object.hasOwn(library, key) ? [...library[key]] : []

/** Starters for a skill catalog entry. Only first-party rows get them: community feeds reuse popular
 *  names for unrelated skills. */
export const curatedSkillStarters = (entry: { name: string; source: string }): string[] =>
  entry.source === 'built-in' || entry.source === 'official' ? lookup(SKILL_STARTERS, entry.name) : []

/** Starters for a connector app, by its catalog slug. */
export const curatedConnectorStarters = (slug: string): string[] => lookup(CONNECTOR_STARTERS, slug)
