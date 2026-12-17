import { redesignCopyEnglish } from './src/i18n/redesign-copy-keys'

const en = redesignCopyEnglish()
process.stdout.write(JSON.stringify(en))
