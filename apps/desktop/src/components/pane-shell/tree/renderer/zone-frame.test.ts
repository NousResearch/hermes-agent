import { describe, expect, it } from 'vitest'

import { zoneFrameAttrs, zoneFrameStyle } from './zone-frame'

describe('zoneFrameAttrs and zoneFrameStyle window-control clearance', () => {
  const baseAttrs = { active: undefined, activeId: 'overview', headerVisible: true, isEmpty: false }

  it('exposes the overlap marker on intersecting non-edge Portal top zones without changing data-window-end', () => {
    const attrs = zoneFrameAttrs({
      ...baseAttrs,
      controlsOverlapEnd: true,
      edges: { left: false, right: false, top: true },
      portal: true
    })

    expect(attrs).toEqual({
      'data-window-controls-overlap': 'end',
      'data-window-end': undefined,
      'data-window-start': undefined,
      'data-window-top': true,
      'data-zone-header': true,
      'data-zone-page': undefined,
      'data-zone-pane': 'overview'
    })
  })

  it('reserves inline-end overlap width on non-minimized Portal top zones without pushing the frame down', () => {
    const style = zoneFrameStyle({
      controlsOverlapEnd: true,
      portal: true,
      titlebarHeight: 6,
      topEdge: true,
      verticalCollapse: false,
      wcOverlap: { height: 48, width: 109.4, x: 270, y: 0 }
    })

    expect(style).toEqual({
      '--zone-band-height': '0px',
      '--zone-window-controls-end': '110px'
    })
  })

  it('pushes a minimized vertical rail below intersecting window controls', () => {
    const style = zoneFrameStyle({
      controlsOverlapEnd: false,
      portal: true,
      titlebarHeight: 6,
      topEdge: true,
      verticalCollapse: true,
      wcOverlap: { height: 48, width: 28, x: 0, y: 0 }
    })

    expect(style).toEqual({ paddingTop: 48 })
  })

  it('ignores non-end overlaps on non-minimized Portal top zones', () => {
    const style = zoneFrameStyle({
      controlsOverlapEnd: false,
      portal: true,
      titlebarHeight: 6,
      topEdge: true,
      verticalCollapse: false,
      wcOverlap: { height: 34, width: 58, x: 0, y: 0 }
    })

    expect(style).toEqual({ '--zone-band-height': '0px' })
  })

  it('keeps the zone band at zero when no controls intersect', () => {
    const style = zoneFrameStyle({
      controlsOverlapEnd: false,
      portal: true,
      titlebarHeight: 6,
      topEdge: true,
      verticalCollapse: false,
      wcOverlap: null
    })

    expect(style).toEqual({ '--zone-band-height': '0px' })
  })
})
