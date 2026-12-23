import { useId, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { ProfileGroupCard } from '@/components/profiles/ProfileGroupCard'
import { MONO_PREVIEW_FIELDS } from '@/components/profiles/groupMeta'
import { Checkbox } from '@/components/ui/checkbox'
import {
  groupCheckState,
  PROFILE_GROUPS,
  type ProfileFieldKey,
  type ProfileGroupId,
} from '@/lib/profiles'
import { cn } from '@/lib/utils'

interface ProfileFieldTreeProps {
  availableFields: ReadonlySet<ProfileFieldKey>
  selectedFields: ReadonlySet<ProfileFieldKey>
  onToggleField: (field: ProfileFieldKey) => void
  onToggleGroup: (groupId: ProfileGroupId) => void
  renderPreview: (field: ProfileFieldKey) => ReactNode
  renderBadge?: (field: ProfileFieldKey) => ReactNode
  defaultExpandedGroups?: readonly ProfileGroupId[]
}

const EMPTY_GROUPS: readonly ProfileGroupId[] = []

export function ProfileFieldTree({
  availableFields,
  selectedFields,
  onToggleField,
  onToggleGroup,
  renderPreview,
  renderBadge,
  defaultExpandedGroups = EMPTY_GROUPS,
}: ProfileFieldTreeProps) {
  const { t } = useTranslation()
  const baseId = useId()
  const [expanded, setExpanded] = useState<Set<ProfileGroupId>>(
    () => new Set(defaultExpandedGroups),
  )

  const toggleExpand = (id: ProfileGroupId, open: boolean) => {
    setExpanded((prev) => {
      const next = new Set(prev)
      if (open) next.add(id)
      else next.delete(id)
      return next
    })
  }

  return (
    <div className="grid gap-1.5">
      {PROFILE_GROUPS.map((group) => {
        const fields = group.fields.filter((f) => availableFields.has(f.key))
        if (fields.length === 0) return null
        const checkState = groupCheckState(group.id, selectedFields, availableFields)
        const selectedCount = fields.filter((f) => selectedFields.has(f.key)).length

        return (
          <ProfileGroupCard
            key={group.id}
            groupId={group.id}
            label={t(group.labelKey)}
            checkState={checkState}
            selectedCount={selectedCount}
            totalCount={fields.length}
            open={expanded.has(group.id)}
            onOpenChange={(open) => toggleExpand(group.id, open)}
            onToggleGroup={() => onToggleGroup(group.id)}
            contentClassName="grid gap-0.5 border-t border-border/60 p-1.5"
          >
            {fields.map((field) => {
              const checked = selectedFields.has(field.key)
              const checkboxId = `${baseId}-${field.key}`
              const preview = renderPreview(field.key)
              const badge = renderBadge?.(field.key)
              return (
                <label
                  key={field.key}
                  htmlFor={checkboxId}
                  className={cn(
                    'flex cursor-pointer items-start gap-2 rounded-md px-1.5 py-1.5 transition-colors hover:bg-muted/50',
                    !checked && 'opacity-55 hover:opacity-90',
                  )}
                >
                  <Checkbox
                    id={checkboxId}
                    aria-label={t(field.labelKey)}
                    checked={checked}
                    onCheckedChange={() => onToggleField(field.key)}
                    className="mt-0.5"
                  />
                  <span className="grid min-w-0 flex-1 gap-0.5 text-left">
                    <span className="flex items-center gap-1.5">
                      <span className="truncate text-xs font-medium">{t(field.labelKey)}</span>
                      {badge}
                    </span>
                    <span
                      className={cn(
                        'truncate text-[11px] text-muted-foreground',
                        MONO_PREVIEW_FIELDS.has(field.key) && 'font-mono',
                      )}
                    >
                      {preview}
                    </span>
                  </span>
                </label>
              )
            })}
          </ProfileGroupCard>
        )
      })}
    </div>
  )
}
