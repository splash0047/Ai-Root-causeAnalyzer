import Papa from 'papaparse'

export const maxBytes = 10 * 1024 * 1024

export function decode(bytes) {
  if (bytes.byteLength > maxBytes) throw Error('Choose a dataset up to 10 MiB.')
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    throw Error('Export the file as UTF-8 text and try again.')
  }
}

export function parseCSV(text, delimiter = ',') {
  if (text.includes('\0')) throw Error('Expected a UTF-8 text, not a binary file.')
  let headers
  const rows = []
  Papa.parse(text, {
    delimiter,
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

// All sources share the same table contract. Preserve absent JSON fields as blanks.
export function parseDataset(text, name) {
  if (/\.tsv$/i.test(name)) return parseCSV(text, '\t')
  if (!/\.json$/i.test(name)) return parseCSV(text)
  let items
  try {
    items = JSON.parse(text)
  } catch {
    throw Error('Invalid JSON. Paste an array of flat objects.')
  }
  if (!Array.isArray(items)) items = items?.data ?? items?.results
  if (!Array.isArray(items) || !items.length)
    throw Error('Expected a nonempty JSON array of records, optionally under data or results.')
  if (items.length > 50000) throw Error('Limit each dataset to 50,000 rows.')
  const keys = new Set()
  for (const record of items) {
    if (!record || typeof record !== 'object' || Array.isArray(record))
      throw Error('Each row must be a JSON object.')
    for (const key of Object.keys(record)) {
      if (!key.trim() || key.length > 100 || key.includes('\0'))
        throw Error('Use named columns up to 100 characters.')
      keys.add(key)
      if (keys.size > 100 || keys.size * items.length > 1000000)
        throw Error('Limit each dataset to 100 columns and 1 million cells.')
    }
  }
  const raw = [...keys]
  const headers = raw.map((key) => key.trim())
  if (!keys.size || new Set(headers).size !== keys.size)
    throw Error('Provide at least one unique column and remove duplicate names.')
  const rows = items.map((record, i) =>
    raw.map((key) => {
      if (!Object.hasOwn(record, key) || record[key] == null) return ''
      const value = record[key]
      if (typeof value === 'object') throw Error('Flatten nested objects and arrays before importing.')
      if (
        typeof value === 'number' &&
        (!Number.isFinite(value) || Math.abs(value) > Number.MAX_SAFE_INTEGER)
      )
        throw Error('Quote large numbers to preserve precision.')
      if (String(value).length > 1024 || String(value).includes('\0'))
        throw Error(`Check row ${i + 1} for binary data or cells over 1,024 characters.`)
      return String(value).trim()
    }),
  )
  return { headers, rows }
}
