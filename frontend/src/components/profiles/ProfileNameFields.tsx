import { useId } from 'react'
import { useTranslation } from 'react-i18next'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'

interface ProfileNameFieldsProps {
  name: string
  notes: string
  onNameChange: (name: string) => void
  onNotesChange: (notes: string) => void
  onSubmit: () => void
}

export function ProfileNameFields({
  name,
  notes,
  onNameChange,
  onNotesChange,
  onSubmit,
}: ProfileNameFieldsProps) {
  const { t } = useTranslation()
  const id = useId()
  return (
    <div className="grid gap-2.5">
      <div className="grid gap-1">
        <Label htmlFor={`${id}-name`} className="text-xs text-muted-foreground">
          {t('profileName')}
        </Label>
        <Input
          id={`${id}-name`}
          maxLength={120}
          placeholder={t('profileNamePlaceholder')}
          value={name}
          onChange={(e) => onNameChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.nativeEvent.isComposing) onSubmit()
          }}
        />
      </div>
      <div className="grid gap-1">
        <Label htmlFor={`${id}-notes`} className="text-xs text-muted-foreground">
          {t('notes')}
          <span className="opacity-70">{t('optional')}</span>
        </Label>
        <Textarea
          id={`${id}-notes`}
          maxLength={2000}
          placeholder={t('profileNotesPlaceholder')}
          value={notes}
          onChange={(e) => onNotesChange(e.target.value)}
          className="min-h-14"
        />
      </div>
    </div>
  )
}
