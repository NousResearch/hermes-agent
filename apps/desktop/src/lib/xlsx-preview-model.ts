export interface XlsxCell {
  row: number
  column: number
  text: string
  style: Record<string, string | number>
  formula?: string
}
export interface XlsxSheet {
  name: string
  rowHeights: number[]
  columnWidths: number[]
  cells: XlsxCell[]
  merges: { top: number; left: number; bottom: number; right: number }[]
}
export interface XlsxWorkbook {
  sheets: XlsxSheet[]
  warnings: string[]
}
