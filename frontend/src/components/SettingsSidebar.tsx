import { Moon, Settings, SlidersHorizontal, Sun, X } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import type {
  ArchitectureInfo,
  DeviceInfo,
  GenerateParams,
  ModelsCatalog,
  SystemSettings,
} from '@/api/client'
import { GenerationSettingsTab } from '@/components/GenerationSettingsTab'
import { SystemSettingsTab } from '@/components/SystemSettingsTab'
import { Button } from '@/components/ui/button'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { cn } from '@/lib/utils'
import type { SettingsTab } from '@/types'

interface SettingsSidebarProps {
  params: GenerateParams
  onChange: <K extends keyof GenerateParams>(k: K, v: GenerateParams[K]) => void
  onSizeChange: (w: number, h: number) => void
  lockedRatio: number | null
  onLockedRatioChange: (ratio: number | null) => void
  catalog: ModelsCatalog | undefined
  onRefreshModels: () => void
  isRefreshingModels: boolean
  onArchitectureChange: (arch: ArchitectureInfo) => void
  onComponentChange: (slotKey: string, value: string) => void
  deviceInfo: DeviceInfo | undefined
  healthError: boolean
  systemSettings: SystemSettings
  onSystemSettingsChange: (next: SystemSettings) => void
  settingsDisabled?: boolean
  settingsError?: string | null
  highlightedField: string | null
  darkMode: boolean
  onToggleDarkMode: () => void
  activeTab: SettingsTab
  onTabChange: (tab: SettingsTab) => void
  onClose?: () => void
  compact?: boolean
  className?: string
}

const TAB_PANEL_CLASS =
  'thin-scrollbar flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-5 py-4 text-base focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset data-hidden:hidden desktop:p-4'

export function SettingsSidebar({
  params,
  onChange,
  onSizeChange,
  lockedRatio,
  onLockedRatioChange,
  catalog,
  onRefreshModels,
  isRefreshingModels,
  onArchitectureChange,
  onComponentChange,
  deviceInfo,
  healthError,
  systemSettings,
  onSystemSettingsChange,
  settingsDisabled = false,
  settingsError = null,
  highlightedField,
  darkMode,
  onToggleDarkMode,
  activeTab,
  onTabChange,
  onClose,
  compact = false,
  className,
}: SettingsSidebarProps) {
  const { t } = useTranslation()
  let statusDotClass = 'bg-amber-500'
  let statusLabel = t('connecting')
  if (healthError) {
    statusDotClass = 'bg-destructive'
    statusLabel = t('backendOffline')
  } else if (deviceInfo) {
    statusDotClass = 'bg-emerald-500'
    statusLabel = deviceInfo.gpu ?? t('noGpu')
  }

  return (
    <aside
      aria-label={t('settings')}
      className={cn(
        'flex h-full min-h-0 shrink-0 flex-col border-l bg-card/50',
        compact ? 'w-64 xl:w-72' : 'w-72 xl:w-80',
        className,
      )}
    >
      <header className="flex shrink-0 items-center justify-between gap-2 border-b px-4 py-3">
        <div className="min-w-0">
          <h1 className="truncate text-sm font-semibold">Better Diffusion UI</h1>
          <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-muted-foreground">
            <span className={cn('size-1.5 shrink-0 rounded-full', statusDotClass)} />
            <span className="truncate">{statusLabel}</span>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            onClick={onToggleDarkMode}
            title={darkMode ? t('lightMode') : t('darkMode')}
            aria-label={t('toggleTheme')}
            className="size-9 desktop:size-7"
          >
            {darkMode ? <Sun /> : <Moon />}
          </Button>
          {onClose && (
            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              onClick={onClose}
              title={t('closeSettings')}
              aria-label={t('closeSettings')}
              className="size-9 desktop:size-7"
            >
              <X />
            </Button>
          )}
        </div>
      </header>

      <Tabs
        value={activeTab}
        onValueChange={(v) => onTabChange(v as SettingsTab)}
        className="min-h-0 flex-1 gap-0"
      >
        <div className="shrink-0 border-b px-3 py-2">
          <TabsList
            activateOnFocus
            aria-label={t('settingsSections')}
            className="grid h-auto! w-full grid-cols-2 gap-1 p-1"
          >
            <TabsTrigger value="generation" className="py-2 text-xs desktop:py-1">
              <SlidersHorizontal className="size-3.5" />
              {t('generation')}
            </TabsTrigger>
            <TabsTrigger value="system" className="py-2 text-xs desktop:py-1">
              <Settings className="size-3.5" />
              {t('system')}
            </TabsTrigger>
          </TabsList>
        </div>

        <TabsContent value="generation" keepMounted className={TAB_PANEL_CLASS}>
          <GenerationSettingsTab
            params={params}
            onChange={onChange}
            onSizeChange={onSizeChange}
            lockedRatio={lockedRatio}
            onLockedRatioChange={onLockedRatioChange}
            catalog={catalog}
            onRefreshModels={onRefreshModels}
            isRefreshingModels={isRefreshingModels}
            onArchitectureChange={onArchitectureChange}
            onComponentChange={onComponentChange}
            highlightedField={highlightedField}
          />
        </TabsContent>

        <TabsContent value="system" keepMounted className={TAB_PANEL_CLASS}>
          <SystemSettingsTab
            catalog={catalog}
            deviceInfo={deviceInfo}
            healthError={healthError}
            systemSettings={systemSettings}
            onSystemSettingsChange={onSystemSettingsChange}
            settingsDisabled={settingsDisabled}
            settingsError={settingsError}
          />
        </TabsContent>
      </Tabs>
    </aside>
  )
}
