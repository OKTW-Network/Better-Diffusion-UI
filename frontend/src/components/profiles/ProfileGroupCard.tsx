import { ChevronDown } from 'lucide-react'
import type { ReactNode } from 'react'
import { PROFILE_GROUP_ICONS } from '@/components/profiles/groupMeta'
import { Checkbox } from '@/components/ui/checkbox'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import type { CheckState, ProfileGroupId } from '@/lib/profiles'
import { cn } from '@/lib/utils'

interface ProfileGroupCardProps {
  groupId: ProfileGroupId
  label: string
  checkState: CheckState
  selectedCount: number
  totalCount: number
  open: boolean
  onOpenChange: (open: boolean) => void
  onToggleGroup: () => void
  contentClassName?: string
  children: ReactNode
}

export function ProfileGroupCard({
  groupId,
  label,
  checkState,
  selectedCount,
  totalCount,
  open,
  onOpenChange,
  onToggleGroup,
  contentClassName = 'grid gap-1.5 border-t border-border/60 p-2.5',
  children,
}: ProfileGroupCardProps) {
  const isSystemActive = groupId === 'system' && selectedCount > 0
  const GroupIcon = PROFILE_GROUP_ICONS[groupId]
  let countBadgeClass = 'bg-muted text-muted-foreground'
  if (isSystemActive) {
    countBadgeClass = 'bg-amber-500/15 text-amber-700 dark:text-amber-300'
  } else if (selectedCount > 0) {
    countBadgeClass = 'bg-primary/10 text-primary'
  }

  return (
    <Collapsible
      open={open}
      onOpenChange={onOpenChange}
      className={cn(
        'rounded-lg border bg-background/60 transition-colors',
        isSystemActive ? 'border-amber-500/35' : 'border-border/70',
      )}
    >
      <div className="relative">
        <Checkbox
          aria-label={label}
          checked={checkState === 'checked'}
          indeterminate={checkState === 'indeterminate'}
          onCheckedChange={onToggleGroup}
          className="absolute top-1/2 left-3 z-10 -translate-y-1/2 after:absolute after:-inset-1"
        />
        <CollapsibleTrigger
          className={cn(
            'flex w-full cursor-pointer items-center justify-between gap-2 py-2 pr-3 pl-10 text-left transition-colors outline-none hover:bg-muted/40 focus-visible:ring-2 focus-visible:ring-ring',
            open ? 'rounded-t-lg' : 'rounded-lg',
          )}
        >
          <span className="flex min-w-0 items-center gap-1.5">
            <GroupIcon
              className={cn(
                'size-3.5 shrink-0',
                isSystemActive ? 'text-amber-600 dark:text-amber-400' : 'text-muted-foreground',
              )}
              aria-hidden="true"
            />
            <span className="truncate text-xs font-medium">{label}</span>
          </span>
          <span className="flex shrink-0 items-center gap-1.5">
            <span
              className={cn(
                'rounded-full px-1.5 py-0.5 text-[10px] font-medium tabular-nums',
                countBadgeClass,
              )}
            >
              {selectedCount}/{totalCount}
            </span>
            <ChevronDown
              className={cn(
                'size-3.5 text-muted-foreground transition-transform duration-150',
                !open && '-rotate-90',
              )}
            />
          </span>
        </CollapsibleTrigger>
      </div>

      <CollapsibleContent className="h-(--collapsible-panel-height) overflow-hidden transition-[height] duration-150 data-ending-style:h-0 data-starting-style:h-0">
        <div className={contentClassName}>{children}</div>
      </CollapsibleContent>
    </Collapsible>
  )
}
