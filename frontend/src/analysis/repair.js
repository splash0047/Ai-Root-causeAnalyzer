import { createTwoFilesPatch } from 'diff'
import { parse } from 'acorn'

export function repairPatch(path, before, after) {
  if (
    !/^[\w.-]+(?:\/[\w.-]+)*$/.test(path) ||
    path.split('/').some((s) => s === '.' || s === '..') ||
    path.startsWith('.github/')
  )
    throw Error('Choose a project-relative source path.')
  if (!before.trim() || !after.trim() || before === after)
    throw Error('Supply an original and a changed version.')
  if (Math.max(before.length, after.length) > 6000) throw Error('Use files under 6,000 characters.')
  if (/\.(js|mjs|cjs)$/.test(path))
    parse(after, { ecmaVersion: 'latest', sourceType: path.endsWith('.cjs') ? 'script' : 'module' })
  if (path.endsWith('.json')) JSON.parse(after)
  return createTwoFilesPatch('a/' + path, 'b/' + path, before, after, '', '', { context: 3 })
}

export const stripFence = (s) =>
  s
    .trim()
    .replace(/^```[\w-]*\s*\n/, '')
    .replace(/\n```$/, '')

// File names only until the engineer explicitly opens a source file.
export function candidateFiles(files, hint) {
  const end = String(hint || '')
    .replace(/:\d+(?::\d+)?$/, '')
    .replaceAll('\\', '/')
  const list = []
  for (const file of files) {
    const path = file.webkitRelativePath?.split('/').slice(1).join('/') || file.name
    if (
      !/^[\w.-]+(?:\/[\w.-]+)*\.(?:[cm]?[jt]sx?|py|java|go|rs|rb|cs|kt|php)$/i.test(path) ||
      /(^|\/)(?:\.|node_modules\/|vendor\/|dist\/|build\/|credentials\.|secrets?\.)/i.test(path) ||
      file.size > 24000 ||
      path.length > 180
    )
      continue
    const score =
      end && (end === path || end.endsWith('/' + path) || path.endsWith('/' + end))
        ? 2
        : end && end.split('/').pop() === file.name
          ? 1
          : 0
    list.push({ file, path, score })
  }
  return list.sort((a, b) => b.score - a.score || a.path.localeCompare(b.path))
}

export function localDependencies(source, files) {
  const refs = new Set()
  const pattern = /(?:from\s+|import\s+|require\(\s*)['"]?([\w./-]+)/g
  for (const match of source.matchAll(pattern)) {
    const stem = match[1]
      .replace(/\.(?:js|ts|py)$/, '')
      .split(/[./]/)
      .pop()
    if (stem && stem.length > 1) refs.add(stem)
    if (refs.size >= 24) break
  }
  return files
    .filter((f) => refs.has(f.file.name.split('.')[0]))
    .map((f) => f.path)
    .slice(0, 8)
}
