import type { ThreadScrollState } from '@/store/thread-scroll'

// Whether a backfill step may record its distance-from-bottom anchor. A
// settled load has a position the user chose. An UNSETTLED load only has one
// when it is pinned to the bottom: the settle loop rewrites scrollTop to the
// bottom every frame, so the measured distance is the truth and the restore
// effect re-pins in the same commit the taller tree lands in. An unsettled
// OFFSET load is still being applied — recording it would clobber the
// remembered offset with a way-point (#99920 regressed exactly this way).
export const shouldAnchorBeforePrepend = (settled: boolean, target: ThreadScrollState): boolean =>
  settled || target.kind === 'bottom'

// Where a prepend lands, as distance from the bottom. The prepend commits
// frames after its anchor was recorded (a transition); a reader who scrolled
// in between lands where they scrolled. Their scroll events were measured on
// the pre-prepend tree, so the live state is their distance from the bottom
// now. Landing on the recorded "bottom" snapped a reader who scrolled up while
// a chat was opening back down. A parked restore offset (an unsettled offset
// load) is not a reader position and keeps its recorded value.
export function prependLandingFromBottom(
  anchored: number | null,
  reader: ThreadScrollState,
  clientHeight: number,
  load: { settled: boolean; target: ThreadScrollState }
): number | null {
  if (anchored == null || !shouldAnchorBeforePrepend(load.settled, load.target)) {
    return anchored
  }

  return (reader.kind === 'bottom' ? 0 : reader.fromBottom) + clientHeight
}
