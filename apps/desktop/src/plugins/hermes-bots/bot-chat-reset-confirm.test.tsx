/**
 * The /new confirmation dialog for a canonical Bot Chat (#160991).
 *
 * The middleware used to silently rewrite /new to /compact; now it pauses
 * the send on this dialog. These tests drive the dialog itself: it offers
 * exactly the three ways out — Archive & Start Fresh, Compact instead,
 * Cancel — and each resolves the waiting choice (and clears the dialog).
 */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $botChatResetRequest, BotChatResetConfirm, requestBotChatReset } from './bot-chat-reset-confirm'
import { translateBotsIn } from './i18n-test-helper'

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return {
    ...sdk,
    host: { ...sdk.host },
    // The plugin bundle normally lands via `ctx.i18n.register` at load, so
    // without this every localized label in the dialog renders empty.
    usePluginI18n: () => translateBotsIn('en')
  }
})

function openDialog() {
  const choice = requestBotChatReset({ botTitle: 'Ops', storedSessionId: 'forever-chat' })
  render(<BotChatResetConfirm />)
  // The dialog opens focused on Confirm; the choice promise resolves on click.
  // NOTE: this must stay synchronous — awaiting the returned promise here
  // would wait for a click that has not happened yet.
  expect(screen.getByText('Start fresh with Ops?')).toBeTruthy()
  return choice
}

describe('BotChatResetConfirm', () => {
  beforeEach(() => {
    $botChatResetRequest.set(null)
  })

  it('renders nothing when no reset is requested', () => {
    render(<BotChatResetConfirm />)
    expect(screen.queryByText(/Start fresh with/)).toBeNull()
  })

  it('offers Fresh, Compact and Cancel', async () => {
    openDialog()
    expect(screen.getByText('Archive & Start Fresh')).toBeTruthy()
    expect(screen.getByText('Compact instead')).toBeTruthy()
    expect(screen.getByText('Cancel')).toBeTruthy()
    expect(screen.getByText(/archived — kept for search/)).toBeTruthy()
  })

  it('resolves fresh when Archive & Start Fresh is clicked', async () => {
    const choice = openDialog()
    await act(async () => {
      fireEvent.click(screen.getByText('Archive & Start Fresh'))
    })
    await expect(choice).resolves.toBe('fresh')
    expect($botChatResetRequest.get()).toBeNull()
  })

  it('resolves compact when Compact instead is clicked', async () => {
    const choice = openDialog()
    await act(async () => {
      fireEvent.click(screen.getByText('Compact instead'))
    })
    await expect(choice).resolves.toBe('compact')
    expect($botChatResetRequest.get()).toBeNull()
  })

  it('resolves cancel when Cancel is clicked', async () => {
    const choice = openDialog()
    await act(async () => {
      fireEvent.click(screen.getByText('Cancel'))
    })
    await expect(choice).resolves.toBe('cancel')
    expect($botChatResetRequest.get()).toBeNull()
  })
})
