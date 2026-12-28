import { decode, parseDataset } from './csv'
import { compare } from './compare'

const datasets = []
self.onmessage = async ({ data: { index, file, mapping, clear, swap } }) => {
  try {
    if (swap) {
      datasets.reverse()
      self.postMessage({ swap })
    } else if (clear) {
      datasets[index] = null
      self.postMessage({ index })
    } else if (file) {
      const data = parseDataset(decode(await file.arrayBuffer()), file.name)
      datasets[index] = data
      self.postMessage({ index, headers: data.headers, count: data.rows.length })
    } else {
      self.postMessage({ report: compare(...datasets, mapping) })
    }
  } catch (error) {
    self.postMessage({ error: error.message })
  }
}
