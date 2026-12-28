import Papa from 'papaparse'

export const maxBytes = 10 * 1024 * 1024

export function decode(bytes) {
  if (bytes.byteLength > maxBytes) throw Error('Choose a CSV file up to 10 MiB.')
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    throw Error('Export the file as UTF-8 CSV and try again.')
  }
}

export function parseCSV(text) {
  if (text.includes('\0')) throw Error('Expected a UTF-8 CSV, not a binary file.')
  let headers
  const rows = []
  Papa.parse(text, {
    delimiter: ',',
    skipEmptyLines: true,
    step({ data, errors }) {
      const line = rows.length + (headers ? 2 : 1)
      if (errors.length) throw Error(`Record ${line}: ${errors[0].message}`)
      if (!headers) {
        headers = data.map((name) => name.trim())
        if (headers.length > 100 || headers.some((name) => !name || name.length > 100)) {
          throw Error('Use up to 100 named columns, each up to 100 characters.')
        }
        if (new Set(headers).size !== headers.length) throw Error('Column names must be unique.')
        return
      }
      if (data.length !== headers.length) {
        throw Error(`Record ${line} has ${data.length} fields. Expected ${headers.length}.`)
      }
      if (rows.length >= 50000 || (rows.length + 1) * headers.length > 1000000) {
        throw Error('Limit each file to 50,000 rows and 1 million cells.')
      }
      if (data.some((value) => value.length > 1024))
        throw Error(`Record ${line} exceeds 1,024 characters per cell.`)
      rows.push(data.map((value) => value.trim()))
    },
  })
  if (!rows.length) throw Error('Include a header and at least one data row.')
  return { headers, rows }
}
