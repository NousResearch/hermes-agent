/** The outline and per-section sources beside a cited report's Markdown preview. */
export interface ReportReaderCopy {
  /** Heading of the side column listing the report's headings. */
  outline: string
  /** Heading above the sources the selected section's paragraphs cite. */
  evidence: string
  /** Shown when the selected section cites nothing. */
  noEvidence: string
  /** Leads the row of paragraph buttons under each source. */
  citedIn: string
  /** Accessible name of a paragraph button, followed by its number. */
  goToParagraph: string
  /** Leads the chips naming this chat's page reads of a source. */
  fetched: string
  /** Shown when the chat's fully loaded messages have no `web_extract` read of a source's address. */
  notFetched: string
  /** Shown instead when only part of the chat is loaded (older rows unpaged, or none yet), so absence isn't claimed. */
  partialNotFetched: string
  /** Shown instead when the chat that owns the report isn't loaded, so its reads are unknown. */
  chatNotLoaded: string
  /** Chip for a page read with the page-reading tool. */
  read: string
  /** Appended to a chip whose page load failed. */
  failed: string
  /** Appended to a chip whose page load has not finished. */
  pending: string
  /** Appended to a chip whose stored result can't be read here, so no outcome is claimed. */
  unknown: string
  /** Appended to a chip whose returned text contains the source's listed quote. */
  quoteFound: string
}
