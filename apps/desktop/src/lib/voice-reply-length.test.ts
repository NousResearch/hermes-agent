import { describe, expect, it } from 'vitest'

import { capSpokenReply, cutReplyClosing, LONG_REPLY_WORDS } from './voice-reply-length'

const sentence = (n: number) => `Sentence number ${n} has exactly seven words.`

// A live Grok Voice reply (state.db) whose cut fell just before its question: the call then sat silent.
const RESTAURANTS =
  'Three good downtown Austin options for Saturday dinner are:\n\nHestia — contemporary American, live-fire cooking; a standout choice for an elevated, chef-driven experience.\n\nLa Condesa — upscale Mexican; lively, creative food in the heart of downtown, with dinner reservations available nightly.\n\nRoaring Fork — wood-fired American and Southwestern cuisine; a warm, polished spot known for bold flavors and an energetic atmosphere.\n\nWhich one would you like to choose?'

const spoken = (raw: string) => {
  const capped = capSpokenReply(raw)

  return capped.cut ? `${capped.text} ${cutReplyClosing(capped, 'The full answer is in the chat.')}` : capped.text
}

describe('capSpokenReply', () => {
  it('reads a short answer whole', () => {
    const text = 'Lisbon is warmest at 24 degrees. Madrid is 12 and Rome is 22.'

    expect(capSpokenReply(text)).toEqual({ ask: '', cut: false, options: [], remainingItems: 0, text })
  })

  it.each([0, null])('keeps every reply intact without a separate closing when maxWords is %s', maxWords => {
    const long = Array.from({ length: 15 }, (_, i) => sentence(i)).join(' ')

    for (const body of [long, '- Red\n- Blue', '| Color | Price |\n| --- | --- |\n| Red | 5 |', '```\nprint(1)\n```']) {
      const text = `Here you go.\n${body}\nWhich do you prefer?\n`
      const whole = { ask: '', cut: false, options: [], remainingItems: 0, text }

      expect(capSpokenReply(text, { maxWords, streaming: true })).toEqual(whole)
      expect(capSpokenReply(text, { maxWords })).toEqual(whole)
    }
  })

  it('holds a stream at the configured sentence boundary and allows slack only when finished', () => {
    const prefix = `${sentence(1)} ${sentence(2)}`
    const brief = `${prefix} Any questions?`
    const long = `${brief} ${sentence(3)}`

    expect(capSpokenReply(brief, { maxWords: 12, streaming: true })).toMatchObject({ cut: true, text: prefix })
    expect(capSpokenReply(brief, { maxWords: 12 })).toMatchObject({ cut: false, text: brief })
    expect(capSpokenReply(long, { maxWords: 12 })).toMatchObject({ cut: true, text: prefix })
    expect(capSpokenReply('- Red\n- Blue', { maxWords: 120 }).text).toBe('- Red')
  })

  it('uses the default word budget for malformed values', () => {
    const long = Array.from({ length: 15 }, (_, i) => sentence(i)).join(' ')

    for (const maxWords of [false, '0', -1, 1.5]) {
      expect(capSpokenReply(long, { maxWords })).toEqual(capSpokenReply(long))
    }
  })

  it('cuts a long answer at the sentence that reaches the budget, and the cut never moves as text streams in', () => {
    const long = Array.from({ length: 20 }, (_, i) => sentence(i + 1)).join(' ')
    const capped = capSpokenReply(long)

    expect(capped.cut).toBe(true)
    expect(capped.text.endsWith('.')).toBe(true)
    expect(capped.text.split(/\s+/).length).toBeGreaterThanOrEqual(LONG_REPLY_WORDS)
    expect(capped.text.split(/\s+/).length).toBeLessThan(LONG_REPLY_WORDS + 7)
    expect(capSpokenReply(`${long} ${sentence(21)}`).text).toBe(capped.text)
  })

  it('speaks a list as its intro and first item, counting the items left for the chat', () => {
    const list = [
      'I compared the five tents you asked about, and the cheapest one that sleeps two is clear.',
      '1. REI Half Dome at 229 dollars, the best value overall.',
      '2. Big Agnes Copper Spur at 449 dollars.',
      '3. Nemo Dagger at 399 dollars.',
      '4. MSR Hubba Hubba at 479 dollars.'
    ].join('\n')
    const capped = capSpokenReply(list)

    expect(capped).toEqual({
      ask: '',
      cut: true,
      options: [],
      remainingItems: 3,
      text: `${list.split('\n')[0]}\n${list.split('\n')[1]}`
    })
  })

  it('a reply only a little past the cap is spoken whole, question included', () => {
    expect(capSpokenReply(RESTAURANTS)).toMatchObject({ cut: false, text: RESTAURANTS })
  })

  it('a cut answer still ends on the question it asks the user, after the pointer to the chat', () => {
    const long = RESTAURANTS.replace(
      '\n\nWhich one',
      ' All three are busy on Saturdays, so book early, and each has a bar that takes walk-ins if the dining room is full. ' +
        'Hestia is the priciest of the three, La Condesa the liveliest, and Roaring Fork the easiest for a big group.\n\nWhich one'
    )
    const said = spoken(long)

    expect(capSpokenReply(long).cut).toBe(true)
    for (const name of ['Hestia', 'La Condesa', 'Roaring Fork']) {
      expect(said).toContain(name)
    }
    expect(said.endsWith('The full answer is in the chat. Which one would you like to choose?')).toBe(true)
  })

  it('options the user must pick from are each named, even the ones past the cut', () => {
    const list = RESTAURANTS.replace(/\n\n(Hestia|La Condesa|Roaring Fork)/g, '\n1. **$1**')

    expect(spoken(list)).toBe(
      'Three good downtown Austin options for Saturday dinner are:\n' +
        '1. **Hestia** — contemporary American, live-fire cooking; a standout choice for an elevated, chef-driven experience. ' +
        'La Condesa, upscale Mexican. Roaring Fork, wood-fired American and Southwestern cuisine. ' +
        'The full answer is in the chat. Which one would you like to choose?'
    )
  })

  it('what streaming speaks only ever grows: every step extends the last, through the final closing', () => {
    const sentences = [...Array.from({ length: 14 }, (_, i) => sentence(i + 1)), 'Which one do you want?']
    let said = ''

    for (let k = 1; k <= sentences.length; k += 1) {
      const next = capSpokenReply(sentences.slice(0, k).join(' '), { streaming: true }).text

      expect(next.startsWith(said)).toBe(true)
      said = next
    }

    const final = spoken(sentences.join(' '))

    expect(final.startsWith(said)).toBe(true)
    expect(final.endsWith('Which one do you want?')).toBe(true)
  })

  it('a finished reply a little past the cap is spoken whole even though streaming held it at the cap', () => {
    const raw = Array.from({ length: 11 }, (_, i) => sentence(i + 1)).join(' ')

    expect(capSpokenReply(raw, { streaming: true }).cut).toBe(true)
    expect(spoken(raw)).toBe(raw)
  })

  it('keeps a full-width closing question of a cut CJK answer', () => {
    const raw = '这里有三家餐厅：\n\n- 甲餐厅：川菜。\n- 乙餐厅：粤菜。\n- 丙餐厅：湘菜。\n\n你想选哪一家？'

    expect(capSpokenReply(raw).ask).toBe('你想选哪一家？')
  })

  it('a long answer that asks nothing is cut as before', () => {
    const long = Array.from({ length: 20 }, (_, i) => sentence(i + 1)).join(' ')

    expect(capSpokenReply(long)).toMatchObject({ ask: '', options: [] })
    expect(spoken(long)).toBe(`${capSpokenReply(long).text} The full answer is in the chat.`)
  })
})
