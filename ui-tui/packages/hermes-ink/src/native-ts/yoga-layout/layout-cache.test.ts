import { describe, expect, it } from 'vitest'

import Yoga, { FlexDirection, getYogaCounters, MeasureMode, type Node } from './index.js'

// A leaf that wraps `cells` of text into whatever width it is offered.
const text = (cells: number): Node => {
  const node = Yoga.Node.create()

  node.setMeasureFunc((width, widthMode) => {
    const w = widthMode === MeasureMode.Undefined ? cells : Math.max(1, Math.min(cells, Math.floor(width)))

    return { height: Math.ceil(cells / w), width: w }
  })

  return node
}

const box = (direction: FlexDirection, kids: Node[], style: (node: Node) => void = () => {}): Node => {
  const node = Yoga.Node.create()
  node.setFlexDirection(direction)
  style(node)
  kids.forEach((kid, index) => node.insertChild(kid, index))

  return node
}

// A transcript row: a gutter cell beside a shrinking body nested `depth` boxes deep.
const row = (depth: number): Node => {
  let body = text(400)

  for (let level = 0; level < depth; level++) {
    body = box(FlexDirection.Column, [body, text(30)], node => node.setFlexShrink(1))
  }

  return box(FlexDirection.Row, [text(2), body])
}

const visitsForOneSpinnerTick = (depth: number): number => {
  const spinner = text(1)
  const rows = Array.from({ length: 20 }, () => row(depth))
  const transcript = box(FlexDirection.Column, [...rows, box(FlexDirection.Row, [text(2), spinner])])
  const pane = box(FlexDirection.Row, [box(FlexDirection.Column, [transcript], node => node.setFlexGrow(1)), text(1)])

  const root = box(FlexDirection.Column, [pane, text(150)], node => {
    node.setWidth(160)
    node.setHeight(50)
  })

  root.calculateLayout(160, 50)
  spinner.markDirty()
  root.calculateLayout(160, 50)

  return getYogaCounters().visited
}

describe('layout cache', () => {
  it('a ticking leaf never re-enters clean rows, however deep they are', () => {
    const [shallow, ...deeper] = [1, 2, 4, 6].map(visitsForOneSpinnerTick)

    expect(deeper).toEqual(deeper.map(() => shallow))
  })
})
