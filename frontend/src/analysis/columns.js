// Only suggest a pair when the shared headers identify each role unambiguously.
export function suggestColumns(shared) {
  const match = (options) => shared.filter((h) => options.includes(h.toLowerCase()))
  const predictions = match(['prediction', 'predicted', 'predicted_class', 'pred', 'y_pred'])
  const actuals = match(['label', 'actual', 'actual_class', 'ground_truth', 'y_true'])
  if (predictions.length === 1 && actuals.length === 1) {
    return { prediction: predictions[0], label: actuals[0] }
  }
  return { prediction: '', label: '' }
}
