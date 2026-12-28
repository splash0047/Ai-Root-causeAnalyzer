# Rootcause frontend

Run `npm ci` and `npm run dev` with Node 22.12+. See the [operator guide](../docs/guide.md) for the input contract, CLI, deployment and API configuration.

- shadcn/ui components in `src/components/ui` use Radix primitives and Tailwind. The registry code is adapted for JSX. See the bundled [license](src/components/ui/LICENSE.md).
- `src/analysis/sources.js` reads public HTTPS snapshots and GitHub jobs. `src/analysis/logs.js` matches exception signatures locally.
- React Dropzone handles file selection and drag-and-drop. Sonner confirms saves and exports. Geist and Lucide are bundled locally.
- `src/analysis/csv.js` validates UTF-8 and parses bounded CSV, TSV and JSON input.
- `src/analysis/worker.js` owns the two datasets in the browser.
- `src/analysis/compare.js` computes the same report for the worker and CLI.
- `src/components/Report.jsx` displays evidence and exports JSON.
- `src/components/Lab.jsx` is the only workspace that calls the Python API.

Run `npm test`, `npm run lint` and `npm run build` before submitting changes.
