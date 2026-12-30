import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './theme.css'
import App from './App.jsx'
import './workspace.css'
import './workspaceMotion.css'

const query = new URLSearchParams(window.location.search)
const code = query.get('code')
const state = query.get('state')
if (code && /^[a-zA-Z0-9_-]{32,60}$/.test(state)) {
  window.history.replaceState({}, '', window.location.pathname)
  const channel = new BroadcastChannel('rootcause-' + state)
  channel.postMessage({ code, state })
  channel.close()
  document.getElementById('root').textContent =
    'Return to the original Rootcause tab to complete authorization.'
} else
  createRoot(document.getElementById('root')).render(
    <StrictMode>
      <App />
    </StrictMode>,
  )
