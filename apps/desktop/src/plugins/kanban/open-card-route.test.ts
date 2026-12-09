import { describe, expect, it } from 'vitest'

import { readOpenCardRequest, stripOpenCardRequest } from './open-card-route'

describe('readOpenCardRequest', () => {
  it('reads board and task from the kanban hash route', () => {
    expect(readOpenCardRequest('#/kanban?board=devbox&task=t_3bb0137c')).toEqual({
      board: 'devbox',
      task: 't_3bb0137c'
    })
  })

  it('accepts a task without a board (keeps the shown board)', () => {
    expect(readOpenCardRequest('#/kanban?task=t_1')).toEqual({ board: '', task: 't_1' })
  })

  it('ignores other pages, a bare /kanban and missing or malformed ids', () => {
    expect(readOpenCardRequest('#/settings?task=t_1')).toBeNull()
    expect(readOpenCardRequest('#/kanban')).toBeNull()
    expect(readOpenCardRequest('#/kanban?board=devbox')).toBeNull()
    expect(readOpenCardRequest('#/kanban?board=../x&task=t_1')).toBeNull()
    expect(readOpenCardRequest('#/kanban?board=devbox&task=a%20b')).toBeNull()
  })
})

describe('stripOpenCardRequest', () => {
  it('drops only the request params', () => {
    expect(stripOpenCardRequest('#/kanban?board=devbox&task=t_1')).toBe('#/kanban')
    expect(stripOpenCardRequest('#/kanban?board=devbox&task=t_1&x=1')).toBe('#/kanban?x=1')
  })
})
