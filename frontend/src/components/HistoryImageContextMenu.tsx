import { ContextMenu } from '@base-ui/react/context-menu'
import { Trash2 } from 'lucide-react'
import type { ReactElement } from 'react'

interface HistoryImageContextMenuProps {
  onDelete: () => void
  children: ReactElement
}

export function HistoryImageContextMenu({ onDelete, children }: HistoryImageContextMenuProps) {
  return (
    <ContextMenu.Root>
      <ContextMenu.Trigger render={children} />
      <ContextMenu.Portal>
        <ContextMenu.Positioner className="isolate z-[60] outline-none">
          <ContextMenu.Popup className="min-w-36 overflow-hidden rounded-lg bg-popover p-1 text-popover-foreground shadow-md ring-1 ring-foreground/10 duration-100 origin-(--transform-origin) data-open:animate-in data-open:fade-in-0 data-open:zoom-in-95 data-closed:animate-out data-closed:fade-out-0 data-closed:zoom-out-95">
            <ContextMenu.Item
              onClick={onDelete}
              className="relative flex w-full cursor-pointer items-center gap-2 rounded-md px-2 py-1.5 text-xs text-destructive outline-none select-none data-[highlighted]:bg-destructive/10 data-[highlighted]:text-destructive data-[disabled]:pointer-events-none data-[disabled]:opacity-50"
            >
              <Trash2 className="size-3.5" />
              Delete
            </ContextMenu.Item>
          </ContextMenu.Popup>
        </ContextMenu.Positioner>
      </ContextMenu.Portal>
    </ContextMenu.Root>
  )
}
