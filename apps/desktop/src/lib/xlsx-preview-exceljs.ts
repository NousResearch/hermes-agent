// ExcelJS ships declarations only for its Node entry, not its browser bundle.
declare module 'exceljs/dist/exceljs.min.js' {
  import ExcelJS from 'exceljs'
  export default ExcelJS
}
