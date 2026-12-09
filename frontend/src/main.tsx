import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import './i18n'
import App from './App.tsx'
import { signIn } from './api/client'
import { SignIn } from './components/SignIn'
import { loadSessionState } from './lib/sessionState'

const token = new URLSearchParams(location.hash.slice(1)).get('token')
if (token) {
  history.replaceState(null, '', location.pathname + location.search)
  await signIn(token).catch(console.error)
}
const unauthorized = await fetch('/api/health').then(
  (r) => r.status === 401,
  () => false,
)

const savedDarkMode = loadSessionState().darkMode
document.documentElement.classList.toggle(
  'dark',
  savedDarkMode ?? matchMedia('(prefers-color-scheme: dark)').matches,
)

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <QueryClientProvider client={new QueryClient()}>
      {unauthorized ? <SignIn /> : <App />}
    </QueryClientProvider>
  </StrictMode>,
)
