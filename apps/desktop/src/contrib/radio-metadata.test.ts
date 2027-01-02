import { describe, expect, it } from 'vitest'

interface MetadataModule {
  metadataSpec: (station: { url: string }) => Record<string, unknown> | null
  currentSource: (spec: unknown, data: unknown) => unknown
  trackCredit: (source: unknown) => { artist: string; title: string }
}

// Use the same plain-ESM delivery form as bundled discovery, without reading source text.
const modules = import.meta.glob<MetadataModule>('../plugins/radio/plugin.js', { eager: true })
const { currentSource, metadataSpec, trackCredit } = Object.values(modules)[0]

describe('Radio now-playing metadata', () => {
  it('maps each preset host to its own now-playing endpoint and falls back to the broadcaster stats origin', () => {
    expect(metadataSpec({ url: 'https://stream.nightride.fm/chillsynth.mp3' })).toEqual({
      kind: 'icecast',
      endpoint: 'https://stream.nightride.fm/status-json.xsl',
      pathname: '/chillsynth.mp3'
    })
    expect(metadataSpec({ url: 'https://media01.gamingnow.net:8010/erweb.mp3' })).toMatchObject({ kind: 'icecast' })
    for (const [url, chan] of [
      ['https://stream.radioparadise.com/aac-128', '0'],
      ['https://stream.radioparadise.com/mellow-flac', '1']
    ]) {
      const spec = metadataSpec({ url }) as { kind: string; endpoint: string }
      expect(spec.kind).toBe('paradise')
      expect(new URL(spec.endpoint).searchParams.get('chan')).toBe(chan)
    }
    expect(metadataSpec({ url: 'https://cast1.example-radio.test:4660/stream' })).toEqual({
      kind: 'auto',
      origin: 'https://cast1.example-radio.test:4660'
    })
    expect(metadataSpec({ url: 'not a url' })).toBeNull()
  })

  it('reads Icecast, Shoutcast and Radio Paradise payloads into an artist/title credit', () => {
    const icecast = { kind: 'icecast', pathname: '/chillsynth.mp3' }
    const sources = [
      { listenurl: 'https://stream.nightride.fm/other.mp3', title: 'Other station' },
      { listenurl: 'https://stream.nightride.fm/chillsynth.mp3', title: 'Hotel Pools - Return' }
    ]
    expect(trackCredit(currentSource(icecast, { icestats: { source: sources } }))).toEqual({
      artist: 'Hotel Pools',
      title: 'Return'
    })
    expect(trackCredit(currentSource(icecast, { icestats: { source: { ...sources[1] } } }))).toEqual({
      artist: 'Hotel Pools',
      title: 'Return'
    })

    const auto = { kind: 'auto', origin: 'https://cast1.example-radio.test:4660' }
    expect(
      trackCredit(currentSource(auto, { songtitle: 'Mercyful Fate - Kutulu (The Mad Arab Part Two)' }))
    ).toEqual({ artist: 'Mercyful Fate', title: 'Kutulu (The Mad Arab Part Two)' })
    expect(trackCredit(currentSource(auto, { icestats: { source: sources } }))).toEqual({
      artist: '',
      title: 'Other station'
    })
    expect(currentSource(auto, { songtitle: '   ' })).toBeNull()
    expect(currentSource(auto, {})).toBeNull()

    const paradise = { kind: 'paradise', endpoint: 'https://api.radioparadise.com/api/now_playing?chan=0' }
    expect(trackCredit(currentSource(paradise, { artist: 'Courtney Barnett', title: 'Mantis' }))).toEqual({
      artist: 'Courtney Barnett',
      title: 'Mantis'
    })
    expect(currentSource(paradise, { artist: '', title: '' })).toBeNull()
    expect(currentSource(null, { songtitle: 'x' })).toBeNull()
  })
})
