import type { ReportReaderCopy } from './types_report_reader'

export const enReportReader: ReportReaderCopy = {
  outline: 'Outline',
  evidence: 'Sources cited here',
  noEvidence: 'This section cites no listed source.',
  citedIn: 'Cited in',
  goToParagraph: 'Go to paragraph',
  fetched: 'Read in this chat:',
  notFetched: "This chat's loaded messages have no web_extract read of this address.",
  partialNotFetched: "Earlier messages of this chat aren't loaded here; the loaded ones have no web_extract read of this address.",
  chatNotLoaded: "Open this report's chat to see its reads of this address.",
  read: 'Read',
  failed: 'failed',
  pending: 'loading',
  unknown: 'outcome not shown',
  quoteFound: 'quote found in page'
}
