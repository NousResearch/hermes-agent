export interface SimplifiedAgentsCopy {
  title: string
  description: string
  chats: string
  agents: string
  settings: string
  library: string
  /** The open Chats rail destination toggles the chat sidebar (Figma 1057:8047 / 1057:8049). */
  hideChats: string
  showChats: string
  /** The open Agents, Schedules or Settings destination toggles its page panel the same way. */
  hidePanel: string
  showPanel: string
  /** An agent card's second line when nothing else describes it. */
  noChats: string
  chatCount: (count: number) => string
  /** The same line when more chats exist than the list has loaded: a floor ("100+ chats"). */
  chatCountAtLeast: (count: number) => string
  /** Under an agent's most recent chats: reveal the rest ("Show all (15)") or fold them back. */
  showAllChats: (count: number) => string
  showMoreChats: string
  switchBackToClassic: string
  showFewerChats: string
  /** An agent card's disclosure while a search holds it open: why it does not fold. */
  clearSearchToCollapse: string
  feedbackTitle: string
  feedbackPlaceholder: string
  feedbackThanks: string
  feedbackReasons: {
    missing_chats: string
    hard_to_navigate: string
    missing_features: string
    prefer_classic: string
    performance: string
    other: string
  }
}

/** English only: other languages' copy is their language pack's `simplifiedAgents.*` strings. */
export const simplifiedAgentsEn: SimplifiedAgentsCopy = {
  title: 'Redesigned interface',
  description: 'Use the new navigation, sidebar, and chat layout. Turn off to restore the classic interface.',
  chats: 'Chats',
  agents: 'Agents',
  settings: 'Agent settings',
  library: 'Library',
  hideChats: 'Hide chats',
  showChats: 'Show chats',
  hidePanel: 'Hide panel',
  showPanel: 'Show panel',
  noChats: 'No chats yet',
  chatCount: n => (n === 1 ? '1 chat' : `${n} chats`),
  chatCountAtLeast: n => `${n}+ chats`,
  showAllChats: n => `Show all (${n})`,
  showMoreChats: 'Show more',
  switchBackToClassic: 'Switch back to classic',
  showFewerChats: 'Show less',
  clearSearchToCollapse: 'Clear search to collapse chats',
  feedbackTitle: 'Why switch back? (optional)',
  feedbackPlaceholder: 'Choose a reason',
  feedbackThanks: 'Thanks for the feedback.',
  feedbackReasons: {
    missing_chats: 'I couldn’t find my chats',
    hard_to_navigate: 'It was harder to navigate',
    missing_features: 'A feature I need was missing',
    prefer_classic: 'I prefer the classic interface',
    performance: 'It felt slow or buggy',
    other: 'Something else'
  }
}
