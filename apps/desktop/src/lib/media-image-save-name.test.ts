import { describe, expect, it } from 'vitest'

import { imageSaveName } from './media'

describe('imageSaveName', () => {
  it.each([
    ['/home/user/out/slashstack 50% off.png', 'slashstack 50% off.png'],
    ['~/out/chart.png', 'chart.png'],
    ['D:\\work\\chart.png', 'chart.png'],
    ['file:///home/user/My%20Images/caf%C3%A9.png', 'café.png'],
    ['file:///D:/work/chart.png', 'chart.png']
  ])('names a file shown from its bytes: %s', (source, name) => {
    expect(imageSaveName(source)).toBe(name)
  })

  // The save already names these from the URL, or has nothing to name them from.
  it.each([
    'https://images.example/a%20b.png',
    'data:image/png;base64,AAAA',
    'blob:https://gw.example/1b9d',
    '',
    undefined
  ])('leaves %s to the save', source => {
    expect(imageSaveName(source)).toBeUndefined()
  })
})
