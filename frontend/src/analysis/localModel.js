import { Wllama } from '@wllama/wllama'
import wasm from '@wllama/wllama/esm/wasm/wllama.wasm?url'

// Only the model artifact is requested. Questions and evidence stay on this device.
const artifact =
  'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf'
const size = 491400032
async function weights(signal, progress) {
  const cache = await globalThis.caches?.open('rootcause-weights-v1').catch(() => null)
  const hit = await cache?.match(artifact)
  if (hit) return hit.blob()
  const response = await fetch(artifact, { signal, credentials: 'omit', referrerPolicy: 'no-referrer' })
  if (!response.ok) throw Error('Model download unavailable')
  const stream = response.body.getReader()
  const pieces = []
  let n = 0
  while (true) {
    const { done, value } = await stream.read()
    if (done) break
    n += value.length
    if (n > size) {
      await stream.cancel()
      throw Error('Unexpected download size')
    }
    pieces.push(value)
    progress(Math.floor((100 * n) / size))
  }
  if (n !== size) throw Error('Incomplete download')
  const file = new Blob(pieces)
  await cache?.put(artifact, new Response(file)).catch(() => {})
  return file
}

export async function localModel(signal, progress) {
  const file = await weights(signal, progress)
  signal.throwIfAborted()
  const client = new Wllama(
    { default: new URL(wasm, location.href).href },
    { suppressNativeLog: true, logger: { debug() {}, log() {}, warn() {}, error() {} } },
  )
  try {
    await client.loadModel([file], {
      n_ctx: 2048,
      n_threads: 1,
      n_batch: 128,
      n_gpu_layers: 0,
      warmup: false,
    })
    signal.throwIfAborted()
  } catch (e) {
    await client.exit().catch(() => {})
    throw e
  }
  return {
    name: 'Qwen 2.5 · 0.5B',
    async *promptStreaming(prompt, { signal }) {
      const chunks = await client.createChatCompletion({
        messages: [{ role: 'user', content: prompt }],
        stream: true,
        max_tokens: prompt.includes('Output code only') ? 500 : 90,
        temperature: 0,
        abortSignal: signal,
      })
      for await (const chunk of chunks) {
        const part = chunk.choices[0]?.delta?.content
        if (part) yield part
      }
    },
    destroy() {
      client.exit().catch(() => {})
    },
  }
}
