import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { downloadTextFile } from '@/lib/download-text'

import ChartRenderer from './chart-embed'

vi.mock('@/lib/download-text', () => ({ downloadTextFile: vi.fn() }))

afterEach(() => {
  cleanup()
  vi.mocked(downloadTextFile).mockClear()
})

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

    it('shows a tiny value in full in the table and the tooltip, not rounded to 0', () => {
      const code = '{"type":"line","x":["a","b"],"series":[{"name":"Rate","values":[0.00004,0.5]}]}'
      const { container } = render(<ChartRenderer code={code} />)

      fireEvent.pointerEnter(hits(container)[0]!)
      expect(screen.getByRole('tooltip').textContent).toContain('0.00004')

      fireEvent.click(screen.getByRole('button', { name: 'Show data' }))
      expect(rows()[1]).toEqual(['a', '0.00004'])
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
        code={JSON.stringify({
          series: [{ name: evil, values: [1] }],
          title: evil,
          type: 'bar',
          x: [evil]
        })}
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
  it('places scatter points whose values differ far below their magnitude', () => {
    const code = '{"type":"scatter","series":[{"points":[[1700000000000,1],[1700000000001,2]]}]}'
    const { container } = render(<ChartRenderer code={code} />)

    const xs = marks(container).map(dot => Number(dot.getAttribute('cx')))

    expect(xs.every(Number.isFinite)).toBe(true)
    expect(xs[1]).toBeGreaterThan(xs[0]!)
    const labels = [...container.querySelectorAll('svg text[dominant-baseline="hanging"]')].map(el => el.textContent)

    expect(labels.length).toBeGreaterThan(1)
    expect(new Set(labels).size).toBe(labels.length)
    expect(container.textContent).toContain('x = 1699999999999.5 + Δx')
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
      <ChartRenderer
        code={JSON.stringify({
          series: [{ values: [1] }],
          type: 'bar',
          x: [label]
        })}
      />
    )

    const drawn = [...container.querySelectorAll('svg text')]
      .map(text => text.textContent ?? '')
      .find(t => t.includes('📈'))

    expect(drawn).toBe(`${'📈'.repeat(11)}…`)
  })

  describe('one series set for chart, table and export', () => {
    const REVENUE = JSON.stringify({
      series: [
        { name: 'Revenue', unit: 'USD', values: [1200, null] },
        { name: 'Refunds', unit: 'USD', values: [30, 45] },
        { name: 'Orders', values: [12, 15] }
      ],
      title: 'Q1 sales',
      type: 'bar',
      x: ['=SUM(A1)', 'Feb']
    })

    const rows = () => screen.getAllByRole('row').map(row => [...row.children].map(cell => cell.textContent))

    it('a hidden series leaves the chart, the table and the CSV alike, with units kept', () => {
      const { container } = render(<ChartRenderer code={REVENUE} />)

      fireEvent.click(screen.getByRole('button', { name: 'Refunds (USD)' }))

      expect(screen.getByRole('button', { name: 'Refunds (USD)' }).getAttribute('aria-pressed')).toBe('false')
      expect(marks(container).map(mark => mark.getAttribute('fill'))).toEqual([
        'var(--ui-blue)',
        'var(--ui-orange)',
        'var(--ui-orange)'
      ])

      fireEvent.click(screen.getByRole('button', { name: 'Show data' }))
      expect(rows()).toEqual([
        ['', 'Revenue (USD)', 'Orders'],
        ['=SUM(A1)', (1200).toLocaleString(), '12'],
        ['Feb', '—', '15']
      ])

      fireEvent.click(screen.getByRole('button', { name: 'Export CSV' }))
      expect(downloadTextFile).toHaveBeenCalledWith(
        'Q1-sales.csv',
        "x,Revenue (USD),Orders\r\n'=SUM(A1),1200,12\r\nFeb,,15\r\n",
        'text/csv'
      )
    })

    it('keeps each scatter series unit on its own rows when the units differ', () => {
      render(
        <ChartRenderer
          code={JSON.stringify({
            series: [
              { name: 'US', points: [[1, 2]], unit: 'USD' },
              { name: 'EU', points: [[3, 4]], unit: 'EUR' },
              { name: 'Count', points: [[5, 6]] }
            ],
            title: 'Prices',
            type: 'scatter'
          })}
        />
      )

      fireEvent.click(screen.getByRole('button', { name: 'Export CSV' }))
      expect(downloadTextFile).toHaveBeenCalledWith(
        'Prices.csv',
        'series,x,y\r\nUS (USD),1,2\r\nEU (EUR),3,4\r\nCount,5,6\r\n',
        'text/csv'
      )
    })

    it('keeps the last visible series from being hidden', () => {
      render(<ChartRenderer code={REVENUE} />)

      for (const name of ['Revenue (USD)', 'Refunds (USD)', 'Orders']) {
        fireEvent.click(screen.getByRole('button', { name }))
      }

      expect(screen.getByRole('button', { name: 'Orders' }).getAttribute('aria-pressed')).toBe('true')
    })
  })

  describe('assumptions', () => {
    it('shows stated choices verbatim, counts gaps from the values and flags unordered dates', () => {
      const { container } = render(
        <ChartRenderer
          code={JSON.stringify({
            notes: {
              denominator: 'all active accounts',
              missing: 'rows without a region dropped'
            },
            series: [{ name: 'Churn', unit: '%', values: [2.1, null, 1.8] }],
            type: 'line',
            x: ['2026-03', '2026-01', '2026-02']
          })}
        />
      )

      const notes = container.querySelector('[data-slot="chart-notes"]')

      expect(notes?.textContent).toContain('Denominator')
      expect(notes?.textContent).toContain('all active accounts')
      expect(notes?.textContent).toContain('rows without a region dropped')
      expect(notes?.textContent).toContain('Churn: 1 of 3 values missing, drawn as gaps')
      expect(notes?.textContent).toContain('Dates on the x axis are out of order')
      // Keys the fence left out are not filled in.
      expect(notes?.textContent).not.toContain('Aggregation')
    })

    it('has no assumptions panel when the fence states nothing and has no gaps', () => {
      const { container } = render(<ChartRenderer code={TASKS} />)

      expect(container.querySelector('[data-slot="chart-notes"]')).toBeNull()
    })
  })

  describe('source provenance', () => {
    // SHA-256 of the three bytes "abc".
    const ABC = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'

    const sourced = (provenance: object) =>
      JSON.stringify({
        provenance,
        series: [{ values: [1, 2] }],
        type: 'bar',
        x: ['a', 'b']
      })

    const pick = (container: HTMLElement, text: string) => {
      const input = container.querySelector<HTMLInputElement>('[data-slot="chart-source-input"]')!
      const file = new File([text], 'sales.csv', { type: 'text/csv' })

      Object.defineProperty(input, 'files', {
        configurable: true,
        value: [file]
      })
      fireEvent.change(input)

      return input
    }

    const sourceState = (container: HTMLElement) =>
      container.querySelector('[data-source-state]')?.getAttribute('data-source-state')

    it('shows the stated hash, sheet, range and run as stated, unchecked until the user picks a file', () => {
      const fetchSpy = vi.spyOn(globalThis, 'fetch')

      const { container } = render(
        <ChartRenderer
          code={sourced({
            file: '/etc/passwd',
            range: 'A1:D40',
            run: 'nb-7',
            sha256: ABC,
            sheet: 'Q3'
          })}
        />
      )

      const notes = container.querySelector('[data-slot="chart-notes"]')

      expect(notes?.textContent).toContain('Original SHA-256')
      expect(notes?.textContent).toContain(ABC)
      expect(notes?.textContent).toContain('Q3')
      expect(notes?.textContent).toContain('A1:D40')
      expect(notes?.textContent).toContain('nb-7')
      expect(notes?.textContent).toContain('this app did not run the analysis')
      expect(sourceState(container)).toBe('unchecked')
      // The stated path is display text: nothing reads or fetches it.
      expect(fetchSpy).not.toHaveBeenCalled()
      fetchSpy.mockRestore()
    })

    it('reports a match only as of the check, then marks the same file stale after it is edited', async () => {
      const { container } = render(<ChartRenderer code={sourced({ sha256: ABC })} />)

      const input = pick(container, 'abc')

      await waitFor(() => expect(sourceState(container)).toBe('match'))
      expect(container.textContent).toContain('matched the stated hash when checked at')
      expect(container.textContent).toContain("Later edits aren't detected")
      // Cleared so the same file can be picked again.
      expect(input.value).toBe('')

      pick(container, 'abcd')

      await waitFor(() => expect(sourceState(container)).toBe('stale'))
      const notes = container.querySelector<HTMLDetailsElement>('[data-slot="chart-notes"]')!

      expect(notes.open).toBe(true)
      expect(notes.getAttribute('data-stale')).toBe('true')
      expect(notes.textContent).toContain("Stale: sales.csv doesn't match the stated hash")
    })

    it('does not carry a successful file check into a replacement chart', async () => {
      const { container, rerender } = render(<ChartRenderer code={sourced({ sha256: ABC })} />)
      pick(container, 'abc')
      await waitFor(() => expect(sourceState(container)).toBe('match'))
      rerender(<ChartRenderer code={sourced({ sha256: 'f'.repeat(64) })} />)
      expect(sourceState(container)).toBe('unchecked')
    })

    it('leaves a source without a stated hash unverified and offers no check', () => {
      const { container } = render(<ChartRenderer code={sourced({ file: 'sales.xlsx', sheet: 'Q3' })} />)

      expect(sourceState(container)).toBe('unverified')
      expect(container.textContent).toContain('no hash was stated')
      expect(container.querySelector('[data-slot="chart-source-input"]')).toBeNull()
    })
  })
})
