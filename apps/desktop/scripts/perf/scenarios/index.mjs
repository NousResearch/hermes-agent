// Scenario registry. Add a scenario module here and it's automatically
// available to the runner, the default suite (tier 'ci'), and the baseline gate.

import busyWorkspace from './busy-workspace.mjs'
import coldStart from './cold-start.mjs'
import firstProgress from './first-progress.mjs'
import firstToken from './first-token.mjs'
import idleBurn from './idle-burn.mjs'
import idleCost from './idle-cost.mjs'
import idlePoll from './idle-poll.mjs'
import keystroke from './keystroke.mjs'
import liveWindow from './live-window.mjs'
import multitab from './multitab.mjs'
import navSurfaces from './nav-surfaces.mjs'
import profileSwitch from './profile-switch.mjs'
import renderChurn from './render-churn.mjs'
import rightPane from './right-pane.mjs'
import scroll from './scroll.mjs'
import sessionLoad from './session-load.mjs'
import sessionSwitch from './session-switch.mjs'
import stream from './stream.mjs'
import streamHistory from './stream-history.mjs'
import submit from './submit.mjs'
import transcript from './transcript.mjs'

export const SCENARIOS = {
  [stream.name]: stream,
  [streamHistory.name]: streamHistory,
  [keystroke.name]: keystroke,
  [transcript.name]: transcript,
  [multitab.name]: multitab,
  [navSurfaces.name]: navSurfaces,
  [liveWindow.name]: liveWindow,
  [renderChurn.name]: renderChurn,
  [rightPane.name]: rightPane,
  [idleCost.name]: idleCost,
  [idlePoll.name]: idlePoll,
  [scroll.name]: scroll,
  [idleBurn.name]: idleBurn,
  [coldStart.name]: coldStart,
  [firstToken.name]: firstToken,
  [firstProgress.name]: firstProgress,
  [submit.name]: submit,
  [sessionLoad.name]: sessionLoad,
  [sessionSwitch.name]: sessionSwitch,
  [profileSwitch.name]: profileSwitch,
  [busyWorkspace.name]: busyWorkspace
}

/** Scenarios safe to run with no LLM credits / no live backend — the default suite. */
export const CI_SCENARIOS = Object.values(SCENARIOS)
  .filter(s => s.tier === 'ci')
  .map(s => s.name)
