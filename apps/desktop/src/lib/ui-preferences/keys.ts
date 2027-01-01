/**
 * Which persisted keys are machine-level UI preferences (#145213).
 *
 * Only these leave localStorage for the machine's shared store, so native
 * Desktop and every browser that opens this machine's Webapp show the same
 * choices. Scoped families keep their scope inside the key name (a
 * `….profile.<name>` or per-connection suffix): only the location changes.
 *
 * Deliberately NOT here (they stay in this browser/window):
 * - credentials, grants and connection config: gateway registry, custom model
 *   endpoints, plugin decisions and preview-script grants, embed permissions;
 * - per-window or per-device runtime state: layout tree, open tiles and tabs,
 *   last route/session, scroll, zoom, pet and popout geometry, keep-awake;
 * - drafts, queues, journals and caches: composer queue, in-flight turns,
 *   pending/prepared submissions, previews, pricing, backend skin cache, the
 *   "provider configured" onboarding cache (each backend answers that itself);
 * - one-off notices: butterbar, update and real-profile prompts.
 */

const SHARED_KEYS: ReadonlySet<string> = new Set([
  // Appearance.
  'hermes-desktop-theme-v2',
  'hermes-desktop-mode-v1',
  'hermes-desktop-profile-themes-v1',
  'hermes-desktop-profile-modes-v1',
  'hermes-desktop-user-themes-v1',
  'hermes.desktop.backdrop.v1',
  'hermes.desktop.chat-text-scale.v1',
  'hermes.desktop.edgeHoverReveal.v1',
  'hermes.desktop.interfaceMode.v1',
  'hermes.desktop.portalAccent.v1',
  'hermes.desktop.portalArtwork.v1',
  'hermes.desktop.portalDensity.v1',
  'hermes.desktop.portalReadingWidth.v1',
  'hermes.desktop.portalSidebarStyle.v1',
  'hermes.desktop.textDirection',
  'hermes.desktop.translucency.v2',
  'hermes.desktop.user-bubble-transparency.v1',
  // Sessions sidebar and profile rail.
  'hermes.desktop.agentShell.v1',
  'hermes.desktop.agentsGroupedByWorkspace',
  // Agents hidden from the chat list; each entry names its connection and profile.
  'hermes.desktop.hiddenSidebarAgents.v1',
  // Hand-made order of the redesigned sidebar: machines, agents, their chats and projects, and the user's sections.
  'hermes.desktop.portalSidebar.agentChatOrder.v1',
  'hermes.desktop.portalSidebar.agentOrderByMachine.v1',
  'hermes.desktop.portalSidebar.followGatewayOrder.v1',
  'hermes.desktop.portalSidebar.machineOrder.v1',
  'hermes.desktop.portalSidebar.projectOrderByAgent.v1',
  'hermes.desktop.portalSidebar.sectionOrder.v1',
  'hermes.desktop.profileColors',
  'hermes.desktop.profileOrder',
  'hermes.desktop.profileRailVisible',
  'hermes.desktop.sessionListDensity',
  'hermes.desktop.sessionOrder',
  'hermes.desktop.sessionOrder.manual',
  'hermes.desktop.showAllProfiles',
  'hermes.desktop.sidebarAgentsGrouped.allProfiles',
  'hermes.desktop.sidebarCardRows',
  'hermes.desktop.sidebarGrouping',
  'hermes.desktop.sidebarGrouping.allProfiles',
  'hermes.desktop.sidebarHideMessaging',
  'hermes.desktop.sidebarRowMeta',
  'hermes.desktop.sidebarShowAllSessions',
  'hermes.desktop.sidebarShowArchived',
  'hermes.desktop.sidebarSortKey',
  // Status bar.
  'hermes.desktop.statusbarHidden.v2',
  'hermes.desktop.statusbarOrder.v1',
  'hermes.desktop.statusbarVisible.v2',
  // Transcript and tools.
  'hermes.desktop.hideThreadTimeline',
  'hermes.desktop.reasoning.collapsedByDefault',
  'hermes.desktop.toolView.hideCodeDiffs',
  'hermes.desktop.toolView.technical',
  'hermes.desktop.turnWorkFold.v1',
  // Shell, panes and behaviour.
  'hermes.desktop.alwaysExternalLinks.v1',
  'hermes.desktop.capabilities.catalogCardView',
  'hermes.desktop.composerAutopredict.v1',
  'hermes.desktop.composerPopout.enabled',
  'hermes.desktop.composerPopout.gesturesEnabled',
  'hermes.desktop.files.showIgnored',
  'hermes.desktop.keybinds',
  'hermes.desktop.layoutPresets.v2',
  'hermes.desktop.panesFlipped',
  'hermes.desktop.tabStripDefault',
  'hermes.desktop.titlebarAppActions',
  // Guidance: what the user already skipped, saw or dismissed does not come
  // back in every new browser or origin (#145600).
  'hermes-onboarding-skipped-v1',
  'hermes.desktop.guidance.v1',
  'hermes.desktop.tips.last.v1',
  'hermes.desktop.tips.next.v1',
  'hermes.desktop.tips.retired.v1',
  'hermes.desktop.tips.rotation.v1',
  'hermes.desktop.tips.shownAt.v1',
  'hermes.desktop.tours.v1',
  // Failed routine runs the user dismissed (machine, agent and run are in each entry).
  'hermes.desktop.routines.dismissedRuns.v1',
  // Sound and media.
  'hermes.desktop.autoSpeakReplies',
  'hermes.desktop.completionSoundVariantId',
  'hermes.desktop.completionSoundVolume',
  'hermes.desktop.hapticsMuted',
  'hermes.desktop.videoPlaybackSpeed',
  // Model picker.
  'hermes.desktop.collapsed-providers',
  'hermes.desktop.favorite-models',
  // visible-models is a diff against known-models: they only make sense together.
  'hermes.desktop.known-models',
  'hermes.desktop.model-presets',
  'hermes.desktop.modelPicker.filters.v1',
  'hermes.desktop.modelPicker.sort.v1',
  'hermes.desktop.visible-models'
])

/** Families whose scope rides in the key suffix (gateway aliases/order/collapsed). */
const SHARED_PREFIXES: readonly string[] = ['hermes.desktop.sidebar.gatewayGroups.v1.']

/** Became shared after browsers had joined the store with values of their own, so a store that lacks
 *  one never received it. Its atom must store its empty value: removing the key would bring a value back. */
export const LATE_SHARED_KEYS: readonly string[] = [
  'hermes.desktop.hiddenSidebarAgents.v1',
  'hermes.desktop.portalSidebar.agentChatOrder.v1',
  'hermes.desktop.portalSidebar.agentOrderByMachine.v1',
  'hermes.desktop.portalSidebar.machineOrder.v1',
  'hermes.desktop.portalSidebar.projectOrderByAgent.v1'
]

export function isSharedPreferenceKey(key: string): boolean {
  return SHARED_KEYS.has(key) || SHARED_PREFIXES.some(prefix => key.startsWith(prefix))
}
