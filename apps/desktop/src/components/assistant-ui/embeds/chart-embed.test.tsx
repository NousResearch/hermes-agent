import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import ChartRenderer from './chart-embed'

afterEach(cleanup)

const TASKS = '{"type":"bar","title":"Weekly tasks","x":["Mon","Tue"],"series":[{"name":"Tasks","values":[4,7]}]}'

const hits = (container: HTMLElement) => [...container.querySelectorAll<SVGElement>('[data-slot="chart-hit"]')]

const marks = (container: HTMLElement) => [...container.querySelectorAll<SVGElement>('[data-slot="chart-mark"]')]

describe('ChartRenderer', () => {
  it('draws one bar per value, sized by value and colored from the app theme', () => {
    const { container } = render(<ChartRenderer code={TASKS} />)

    expect(screen.getByRole('img', { name: 'Weekly tasks' })).toBeTruthy()

    const [mon, tue] = marks(container)
    const height = (bar?: SVGElement) => Number(bar?.getAttribute('height'))

    expect(marks(container)).toHaveLength(2)
    expect(height(tue) / height(mon)).toBeCloseTo(7 / 4)
    expect(mon?.getAttribute('fill')).toBe('var(--ui-blue)')
  })
  it('shows the raw source while the message streams, even once the JSON is complete', () => {
    const { container } = render(<ChartRenderer code={TASKS} streaming />)

    expect(container.querySelector('pre')?.textContent).toBe(TASKS)
    expect(container.querySelector('svg')).toBeNull()
  })

  it.each([
    ['invalid JSON', '{"type":"bar","x":['],
    ['an unsupported chart type', '{"type":"pie","x":["a"],"series":[{"values":[1]}]}']
  ])('shows the raw source for %s', (_label, code) => {
    const { container } = render(<ChartRenderer code={code} />)

    expect(container.querySelector('pre')?.textContent).toBe(code)
    expect(container.querySelector('svg')).toBeNull()
  })
  it('draws a line per series, breaking it at a null gap', () => {
    const { container } = render(
      <ChartRenderer
        code={JSON.stringify({
          series: [
            { name: 'A', values: [1, null, 3, 4] },
            { name: 'B', values: [2, 2, 2, 2] }
          ],
          type: 'line',
          x: ['q1', 'q2', 'q3', 'q4']
        })}
      />
    )

    const [a, b] = marks(container)
    const moves = (mark?: SVGElement) => mark?.getAttribute('d')?.match(/M/g)?.length

    expect(marks(container)).toHaveLength(2)
    expect(moves(a)).toBe(2)
    expect(moves(b)).toBe(1)
    expect(b?.getAttribute('stroke')).toBe('var(--ui-green)')
    expect(b?.getAttribute('fill')).toBe('none')
  })

  it('fills an area down to zero', () => {
    const { container } = render(<ChartRenderer code={'{"type":"area","x":["a","b"],"series":[{"values":[2,4]}]}'} />)

    const area = container.querySelector<SVGElement>('[data-slot="chart-mark"][fill="var(--ui-blue)"]')

    expect(area?.getAttribute('d')).toMatch(/Z$/)
  })
  it('draws a dot per scatter point, placed by its x and y', () => {
    const { container } = render(
      <ChartRenderer
        code={JSON.stringify({
          series: [
            {
              name: 'A',
              points: [
                [1, 1],
                [9, 9]
              ]
            },
            { name: 'B', points: [[5, 2]] }
          ],
          type: 'scatter'
        })}
      />
    )

    const [low, high, other] = marks(container)
    const at = (dot?: SVGElement) => [Number(dot?.getAttribute('cx')), Number(dot?.getAttribute('cy'))]

    expect(marks(container)).toHaveLength(3)
    expect(at(high)[0]).toBeGreaterThan(at(low)[0]!)
    // SVG y grows downward: the larger value sits higher up.
    expect(at(high)[1]).toBeLessThan(at(low)[1]!)
    expect(other?.getAttribute('fill')).toBe('var(--ui-green)')
  })
  it('labels both axes: categories below, round values on the side', () => {
    const { container } = render(<ChartRenderer code={TASKS} />)

    const labels = [...container.querySelectorAll('svg text')].map(text => text.textContent)

    expect(labels).toEqual(expect.arrayContaining(['Mon', 'Tue', '0', '8']))
  })

  it('shows the title and a legend of series names in their colors', () => {
    render(
      <ChartRenderer
        code={JSON.stringify({
          series: [
            { name: 'Opened', values: [1] },
            { name: 'Closed', values: [2] }
          ],
          title: 'Issues',
          type: 'bar',
          x: ['May']
        })}
      />
    )

    expect(screen.getByText('Issues')).toBeTruthy()
    const swatch = (name: string) => screen.getByText(name).previousElementSibling as HTMLElement | null

    expect(swatch('Opened')?.style.backgroundColor).toBe('var(--ui-blue)')
    expect(swatch('Closed')?.style.backgroundColor).toBe('var(--ui-green)')
  })

  it('names an untitled chart for screen readers', () => {
    render(<ChartRenderer code={'{"type":"line","x":["a"],"series":[{"values":[1]}]}'} />)

    expect(screen.getByRole('img', { name: 'Chart' })).toBeTruthy()
  })
  describe('hover', () => {
    it('shows every series value for the hovered category, and hides it on leave', () => {
      const { container } = render(
        <ChartRenderer
          code={JSON.stringify({
            series: [
              { name: 'Opened', values: [3, 1250.5] },
              { name: 'Closed', values: [2, null] }
            ],
            type: 'line',
            x: ['May', 'June']
          })}
        />
      )

      expect(screen.queryByRole('tooltip')).toBeNull()
      fireEvent.pointerEnter(hits(container)[1]!)

      const tip = screen.getByRole('tooltip')

      expect(tip.textContent).toContain('June')
      expect(tip.textContent).toContain('Opened')
      expect(tip.textContent).toContain((1250.5).toLocaleString())
      // A gap says so instead of pretending to be zero.
      expect(tip.textContent).toContain('Closed')
      expect(tip.textContent).toContain('—')

      fireEvent.pointerLeave(container.querySelector('svg')!)
      expect(screen.queryByRole('tooltip')).toBeNull()
    })

    it('shows the series and both coordinates of a hovered scatter point', () => {
      const { container } = render(
        <ChartRenderer code={'{"type":"scatter","series":[{"name":"Runs","points":[[1,2],[30,40]]}]}'} />
      )

      fireEvent.pointerEnter(hits(container)[1]!)

      expect(screen.getByRole('tooltip').textContent).toMatch(/Runs.*30.*40/)
    })
  })
  describe('show data', () => {
    const rows = () => screen.getAllByRole('row').map(row => [...row.children].map(cell => cell.textContent))

    it('swaps the chart for a table of every value and back', () => {
      render(
        <ChartRenderer
          code={JSON.stringify({
            series: [
              { name: 'Opened', values: [3, 1250.5] },
              { name: 'Closed', values: [2, null] }
            ],
            type: 'bar',
            x: ['May', 'June']
          })}
        />
      )

      fireEvent.click(screen.getByRole('button', { name: 'Show data' }))

      expect(screen.queryByRole('img')).toBeNull()
      expect(rows()).toEqual([
        ['', 'Opened', 'Closed'],
        ['May', '3', '2'],
        ['June', (1250.5).toLocaleString(), '—']
      ])

      fireEvent.click(screen.getByRole('button', { name: 'Show chart' }))

      expect(screen.queryByRole('table')).toBeNull()
      expect(screen.getByRole('img')).toBeTruthy()
    })

    it('lists scatter points as series, x and y', () => {
      render(<ChartRenderer code={'{"type":"scatter","series":[{"name":"Runs","points":[[1,2],[30,40]]}]}'} />)

      fireEvent.click(screen.getByRole('button', { name: 'Show data' }))

      expect(rows()).toEqual([
        ['', 'x', 'y'],
        ['Runs', '1', '2'],
        ['Runs', '30', '40']
      ])
    })
  })
  it('keeps markup in titles, names and labels as plain text, in the chart, tooltip and table', () => {
    const evil = '<img src=x onerror="alert(1)">'
    const { container } = render(
      <ChartRenderer
        code={JSON.stringify({ series: [{ name: evil, values: [1] }], title: evil, type: 'bar', x: [evil] })}
      />
    )

    fireEvent.pointerEnter(hits(container)[0]!)
    expect(screen.getByRole('tooltip').textContent).toContain(evil)
    fireEvent.click(screen.getByRole('button', { name: 'Show data' }))

    expect(container.textContent).toContain(evil)
    expect(container.querySelector('img')).toBeNull()
    expect(container.querySelector('[onerror]')).toBeNull()
  })
  it('still shows a lone line point between two gaps', () => {
    const { container } = render(
      <ChartRenderer code={'{"type":"line","x":["a","b","c"],"series":[{"values":[null,5,null]}]}'} />
    )

    const [line] = marks(container)

    // A zero-length segment with a round cap is how SVG draws a dot on a path.
    expect(line?.getAttribute('d')).toMatch(/^M([\d.]+,[\d.]+)L\1$/)
    expect(line?.getAttribute('stroke-linecap')).toBe('round')
  })
  it('keeps the outermost scatter points inside the plot instead of on its edge', () => {
    const { container } = render(<ChartRenderer code={'{"type":"scatter","series":[{"points":[[1,1],[5,5]]}]}'} />)

    const xs = marks(container).map(dot => Number(dot.getAttribute('cx')))
    const gridlines = [...container.querySelectorAll('svg line')].map(line => Number(line.getAttribute('x1')))
    const left = Math.min(...gridlines)
    const right = Math.max(...[...container.querySelectorAll('svg line')].map(line => Number(line.getAttribute('x2'))))

    expect(Math.min(...xs)).toBeGreaterThan(left)
    expect(Math.max(...xs)).toBeLessThan(right)
  })
  it('labels tiny values with distinct ticks instead of rounding them all to 0', () => {
    const { container } = render(
      <ChartRenderer code={'{"type":"line","x":["a","b","c"],"series":[{"values":[0.001,0.003,0.005]}]}'} />
    )

    const ticks = [...container.querySelectorAll('svg text')]
      .map(text => text.textContent)
      .filter(t => /\d/.test(t ?? ''))

    expect(new Set(ticks).size).toBe(ticks.length)
    expect(ticks).toContain('0.005')
  })

  it('cuts a long axis label on whole characters, never half an emoji', () => {
    const label = '📈'.repeat(20)
    const { container } = render(
      <ChartRenderer code={JSON.stringify({ series: [{ values: [1] }], type: 'bar', x: [label] })} />
    )

    const drawn = [...container.querySelectorAll('svg text')]
      .map(text => text.textContent ?? '')
      .find(t => t.includes('📈'))

    expect(drawn).toBe(`${'📈'.repeat(11)}…`)
  })
})
