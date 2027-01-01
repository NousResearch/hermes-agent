import { beforeEach, describe, expect, it } from 'vitest'

import {
  $goalDialogDrafts,
  $goalDialogPresenters,
  claimGoalDialogPresenter,
  finishGoalDialogDraft,
  moveGoalDialogDrafts,
  releaseGoalDialogPresenter,
  setGoalCriterionDraft
} from './goal-editor-drafts'

const round = { createdAt: 10, title: 'Ship' }

describe('goal dialog drafts', () => {
  beforeEach(() => {
    $goalDialogDrafts.set({})
    $goalDialogPresenters.set({})
  })

  it('finishes a save by draft identity after a rekey and never removes a newer draft', () => {
    setGoalCriterionDraft('tip', { id: 'first', round, text: 'Docs' })
    moveGoalDialogDrafts('tip', 'root')
    finishGoalDialogDraft('criterion', 'first')
    expect($goalDialogDrafts.get()).toEqual({})

    setGoalCriterionDraft('root', { id: 'newer', round, text: 'Tests' })
    finishGoalDialogDraft('criterion', 'first')
    expect($goalDialogDrafts.get().root?.criterion?.id).toBe('newer')
  })

  it('lets one host present an owner and hands it over only when that host lets go', () => {
    claimGoalDialogPresenter('owner', 'pane-a')
    claimGoalDialogPresenter('owner', 'pane-b')
    expect($goalDialogPresenters.get().owner).toBe('pane-a')
    releaseGoalDialogPresenter('owner', 'pane-b')
    expect($goalDialogPresenters.get().owner).toBe('pane-a')
    releaseGoalDialogPresenter('owner', 'pane-a')
    claimGoalDialogPresenter('owner', 'pane-b')
    expect($goalDialogPresenters.get().owner).toBe('pane-b')
  })
})
