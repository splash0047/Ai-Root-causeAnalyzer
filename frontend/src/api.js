export const base = (
  import.meta.env.VITE_API_BASE_URL || (import.meta.env.DEV ? 'http://localhost:8000' : '')
).replace(/\/$/, '')

export async function request(path, key = '', body) {
  if (!base)
    throw Error(
      'Model lab is not configured on this site. Run the API locally and set VITE_API_BASE_URL at build time.',
    )
  const headers = {}
  if (key) headers.Authorization = 'Bearer ' + key
  if (body) headers['Content-Type'] = 'application/json'
  const response = await fetch(base + path, {
    method: body ? 'POST' : 'GET',
    headers,
    cache: 'no-store',
    redirect: 'error',
    credentials: 'omit',
    referrerPolicy: 'no-referrer',
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(path.startsWith('/ablation') ? 120000 : 30000),
  })
  const data = await response.json().catch(() => null)
  if (!response.ok || !data) {
    const message = Array.isArray(data?.detail) ? data.detail[0].msg : data?.detail
    throw Error(message || 'Check the API address and try again.')
  }
  return data
}
