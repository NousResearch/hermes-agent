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
}
