import { describe, expect, it } from 'vitest'

import { replyImagePaths } from './replyImages.js'

describe('replyImagePaths', () => {
  it("returns the reply's own local image embeds, in order, once, never fenced or remote", () => {
    const reply = [
      'Here it is:',
      '',
      '![sales chart](/work/chart.png "Q3")',
      '',
      'MEDIA:/work/plot.png',
      'Relative too: ![again](chart.png) and ![u](file:///work/chart.png)',
      '````markdown',
      '```',
      '![in a fence](fenced.png)',
      '```',
      '````',
      '![remote](https://example.com/a.png) ![text](notes.txt) ![data](data:image/png;base64,AAAA)'
    ].join('\n')

    expect(replyImagePaths(reply, '/work')).toEqual(['/work/chart.png', '/work/plot.png'])
    expect(replyImagePaths('no images here', '/work')).toEqual([])
  })
})
