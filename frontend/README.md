# Rootcause frontend

Run `npm ci` and `npm run dev` with Node 22.12+. See the [project README](../README.md) for the CSV contract, CLI, deployment and API configuration.

- React Dropzone handles file selection and drag-and-drop. Sonner confirms saves and exports. Geist and Lucide are bundled locally.
- `src/analysis/csv.js` validates UTF-8 and parses bounded CSV input.
- `src/analysis/worker.js` owns the two datasets in the browser.
- `src/analysis/compare.js` computes the same report for the worker and CLI.
- `src/components/Report.jsx` displays evidence and exports JSON.
- `src/components/Lab.jsx` is the only workspace that calls the Python API.

Run `npm test`, `npm run lint` and `npm run build` before submitting changes.
