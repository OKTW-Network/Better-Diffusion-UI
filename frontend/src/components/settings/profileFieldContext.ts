import { createContext, useContext } from 'react'
import type { ProfileFieldKey } from '@/lib/profiles'

interface ProfileFieldController {
  included: ReadonlySet<ProfileFieldKey>
  available: ReadonlySet<ProfileFieldKey>
  onToggle: (field: ProfileFieldKey) => void
}

export const ProfileFieldContext = createContext<ProfileFieldController | null>(null)

export function useProfileFieldMode(): boolean {
  return useContext(ProfileFieldContext) !== null
}
