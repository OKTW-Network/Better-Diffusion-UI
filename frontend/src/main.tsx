import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import './i18n'
import App from './App.tsx'
import { signIn } from './api/client'
import { HEALTH_KEY } from './api/queryKeys'
import { SignIn } from './components/SignIn'
import { loadSessionState } from './lib/sessionState'

window.addEventListener('vite:preloadError', () => {
  location.reload()
})

const queryClient = new QueryClient()

const token = new URLSearchParams(location.hash.slice(1)).get('token')
if (token) {
  history.replaceState(null, '', location.pathname + location.search)
  await signIn(token).catch(console.error)
}

let unauthorized = false
try {
  const res = await fetch('/api/health')
  if (res.status === 401) {
    unauthorized = true
  } else if (res.ok) {
    const healthData = await res.json().catch(() => null)
    if (healthData) queryClient.setQueryData(HEALTH_KEY, healthData)
  }
} catch {
  // Ignore boot network errors; App handles offline state via useQuery.
}

const savedDarkMode = loadSessionState().darkMode
document.documentElement.classList.toggle(
  'dark',
  savedDarkMode ?? matchMedia('(prefers-color-scheme: dark)').matches,
)

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      {unauthorized ? <SignIn /> : <App />}
    </QueryClientProvider>
  </StrictMode>,
)
