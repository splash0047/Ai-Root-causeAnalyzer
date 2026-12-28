import { useState, useRef } from 'react'
import { ArrowRight, ClipboardPaste, Braces, Globe } from 'lucide-react'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from './ui/dialog'
import { Tabs, TabsList, TabsTrigger } from './ui/tabs'
import { Textarea } from './ui/textarea'
import { Button } from './ui/button'
import { Input } from './ui/input'
import { download, publicURL } from '../analysis/sources'

const sources = {
  tsv: [
    'Spreadsheet',
    ClipboardPaste,
    'Copy cells from Google Sheets or Excel, including column names.',
    'region\tlatency_ms\nwest\t145\neast\t92',
  ],
  json: [
    'JSON',
    Braces,
    'Paste a JSON array of flat objects. A data or results array also works.',
    '[{"region":"west","latency_ms":145}]',
  ],
  api: [
    'API URL',
    Globe,
    'Use a public HTTPS endpoint with CORS enabled. One JSON response per import. Leave out keys and private links.',
    'https://example.org/batches/latest.json',
  ],
}
export default function DataImport({ title, onImport, busy }) {
  const [open, setOpen] = useState(false)
  const [source, setSource] = useState('tsv')
  const [value, setValue] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const request = useRef(null)
  const url = source === 'api'
  const Field = url ? Input : Textarea
  function reset() {
    setValue('')
    setError('')
  }
  function close() {
    request.current?.abort()
    request.current = null
    setOpen(false)
    setLoading(false)
    reset()
  }
  async function submit(event) {
    event.preventDefault()
    const controller = new AbortController()
    request.current = controller
    setError('')
    setLoading(true)
    try {
      const body = url ? await download(publicURL(value), controller.signal) : value
      if (controller.signal.aborted) return
      const file = new File(
        [body],
        title.toLowerCase() +
          '-' +
          { tsv: 'spreadsheet.tsv', json: 'paste.json', api: 'api.json' }[source],
      )
      await onImport(file)
      close()
    } catch (e) {
      if (!controller.signal.aborted) {
        setError(e.message)
        setLoading(false)
      }
    }
  }
  return (
    <Dialog open={open} onOpenChange={(next) => (next ? setOpen(true) : close())}>
      <DialogTrigger asChild>
        <Button
          variant="outline"
          disabled={busy}
          aria-label={'Import ' + title.toLowerCase() + ' data'}
          className="w-full mt-3 text-sm"
        >
          <ClipboardPaste />
          Paste data or connect API
        </Button>
      </DialogTrigger>
      <DialogContent className="max-h-[90dvh] overflow-auto">
        <DialogHeader>
          <DialogTitle>Import {title.toLowerCase()} data</DialogTitle>
          <DialogDescription>Use up to 10 MiB and 50,000 rows. Analysis runs locally.</DialogDescription>
        </DialogHeader>
        <Tabs
          value={source}
          onValueChange={(key) => {
            setSource(key)
            reset()
          }}
        >
          <TabsList className="w-full" aria-label="Import source">
            {Object.entries(sources).map(([key, [name, Icon]]) => (
              <TabsTrigger
                key={key}
                value={key}
                disabled={loading}
                className="max-sm:text-xs max-sm:px-1"
              >
                <Icon className="max-sm:hidden" />
                {name}
              </TabsTrigger>
            ))}
          </TabsList>
        </Tabs>
        <form onSubmit={submit} className="grid gap-4 min-w-0">
          <label className="grid gap-3 text-sm leading-5 min-w-0">
            {sources[source][2]}
            <Field
              className={url ? 'h-11' : 'h-44'}
              placeholder={sources[source][3]}
              spellCheck={false}
              autoComplete="off"
              value={value}
              disabled={loading}
              onChange={(e) => {
                setValue(e.target.value)
                setError('')
              }}
            />
          </label>
          {error && <p role="alert">{error}</p>}
          <Button disabled={loading || !value.trim()} size="lg">
            {loading ? 'Importing…' : 'Use ' + title.toLowerCase()}
            <ArrowRight />
          </Button>
        </form>
      </DialogContent>
    </Dialog>
  )
}
