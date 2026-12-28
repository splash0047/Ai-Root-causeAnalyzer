import { readFileSync, statSync } from 'node:fs'
import { compare } from './src/analysis/compare.js'
import { decode, parseDataset, maxBytes } from './src/analysis/csv.js'

function load(path) {
  if (statSync(path).size > maxBytes) throw Error('File exceeds 10 MiB')
  return parseDataset(decode(readFileSync(path)), path)
}

try {
  const args = process.argv.slice(2)
  if (![2, 4].includes(args.length))
    throw Error('Usage: node compare.mjs baseline.csv current.csv [prediction label]')
  const [before, after, prediction, label] = args
  const report = compare(load(before), load(after), { prediction, label })
  console.log(JSON.stringify(report, null, 2))
  process.exitCode = { Stable: 0, Review: 2, Limited: 3 }[report.status]
} catch (error) {
  console.error(error.message)
  process.exitCode = 1
}
