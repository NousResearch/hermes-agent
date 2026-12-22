import { detect } from 'jschardet'

// What old Windows and DOS programs, and East Asian systems, save text in. The detector knows
// more encodings, but a browser cannot decode those.
const LEGACY_ENCODINGS = [
  'windows-1250',
  'windows-1251',
  'windows-1252',
  'windows-1253',
  'windows-1254',
  'windows-1255',
  'windows-1256',
  'windows-1257',
  'windows-1258',
  'windows-874',
  'cp866',
  'koi8-r',
  'koi8-u',
  'cp932',
  'euc-jp',
  'gb18030',
  'big5',
  'cp949'
]

// The detector's names that a browser does not know.
const BROWSER_NAMES: Record<string, string> = { cp874: 'windows-874', cp932: 'shift_jis', cp949: 'euc-kr' }

const NEWLINE = 0x0a

export interface LegacyText {
  encoding: string
  text: string
}

/** The lines that hold more than ASCII. In a long log, the plain lines would outvote them. */
function tellingLines(bytes: Uint8Array): Uint8Array {
  const kept = new Uint8Array(bytes.length)
  let length = 0

  for (let start = 0; start < bytes.length; ) {
    const end = bytes.indexOf(NEWLINE, start) + 1 || bytes.length
    const line = bytes.subarray(start, end)

    if (line.some(byte => byte > 0x7f)) {
      kept.set(line, length)
      length += line.length
    }

    start = end
  }

  return kept.subarray(0, length)
}

/**
 * Reads text that is not UTF-8. The file does not say which encoding it uses, so this is a guess
 * from letter statistics: name the encoding wherever the text is shown.
 *
 * Returns null for UTF-8 with a few damaged bytes, because any other encoding garbles all the rest.
 */
export function decodeLegacyText(bytes: Uint8Array): LegacyText | null {
  const utf8 = new TextDecoder().decode(bytes)
  const damaged = utf8.split('\uFFFD').length - 1
  const intact = utf8.match(/[^\p{ASCII}\uFFFD]/gu)?.length ?? 0

  if (intact >= damaged) {
    return null
  }

  const guess = detect(tellingLines(bytes), { detectEncodings: LEGACY_ENCODINGS }).encoding?.toLowerCase()

  if (!guess) {
    return null
  }

  const decoder = new TextDecoder(BROWSER_NAMES[guess] ?? guess)

  return { encoding: decoder.encoding, text: decoder.decode(bytes) }
}
