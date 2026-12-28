// Deterministic fixtures pass through exactly the same parser and worker as user CSVs.
export const examples = [
  ['Checkout fraud', 'Classification regression'],
  ['Delivery times', 'Distribution shift'],
  ['Customer churn', 'Missing values'],
]

export function exampleFiles(index) {
  return ['baseline', 'current'].map((period, current) => {
    const lines = [
      [
        'channel,amount,region,prediction,actual',
        'zone,minutes,distance_km',
        'plan,tenure,visits,tickets',
      ][index],
    ]
    for (let i = 0; i < 800; i++) {
      const group = i % 4
      const actual = Number(i % 7 === 0)
      const wrong = i % 31 === 0 || (current && group === 0 && i % 3 === 0)
      const value = (i * 37) % 101
      lines.push(
        [
          [
            ['mobile', 'web', 'store', 'web'][group],
            value + 5,
            ['north', 'south', 'west'][i % 3],
            wrong ? 1 - actual : actual,
            actual,
          ],
          [
            ['central', 'outer', 'remote'][i % 3],
            15 + Math.floor(value / 3) + 14 * current,
            1 + (value % 12),
          ],
          [['basic', 'plus'][i % 2], 1 + (i % 48), current && group === 2 ? '' : value, value % 5],
        ][index].join(','),
      )
    }
    return new File([lines.join('\n')], period + '.csv', { type: 'text/csv' })
  })
}
