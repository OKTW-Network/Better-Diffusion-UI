import { useState } from 'react'
import { signIn } from '@/api/client'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'

export function SignIn() {
  const [token, setToken] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function submit(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError('')
    try {
      await signIn(token.trim())
      location.reload()
    } catch (err) {
      setError(String(err).includes('401') ? 'Invalid token' : String(err))
      setBusy(false)
    }
  }

  return (
    <main className="flex min-h-dvh items-center justify-center bg-background p-4 text-foreground">
      <form onSubmit={submit} className="flex w-full max-w-sm flex-col gap-3">
        <h1 className="text-lg font-semibold">Better Diffusion UI</h1>
        <Label htmlFor="token">Access token</Label>
        <Input
          id="token"
          type="password"
          autoComplete="current-password"
          required
          value={token}
          onChange={(e) => setToken(e.target.value)}
          aria-invalid={!!error}
          aria-describedby="token-help"
        />
        <p id="token-help" className="text-sm text-muted-foreground">
          {error || 'Find it in the server console or data/token.'}
        </p>
        <Button type="submit" disabled={busy || !token.trim()}>
          Sign in
        </Button>
      </form>
    </main>
  )
}
