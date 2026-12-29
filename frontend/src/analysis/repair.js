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
