import { useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import { LATEST_RELEASE_TAG, LATEST_RELEASE_URL, RELEASE_ASSETS, REPO_URL } from '../lib/siteData';
import type { Locale } from '../lib/i18n';

interface Props {
  locale: Locale;
}

type TabId = 'windows' | 'linux' | 'arm64' | 'wsl2' | 'source' | 'update';

function CopyCommand({ code }: { code: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      /* ignore clipboard error */
    }
  };

  return (
    <div className="group relative flex items-start justify-between gap-3 rounded-sm border border-[var(--rule)] bg-[var(--surface-subtle)] px-4 py-3 font-mono text-[0.83rem] leading-relaxed text-[var(--ink)]">
      <pre className="m-0 overflow-x-auto whitespace-pre-wrap break-all"><code>{code}</code></pre>
      <button
        type="button"
        onClick={handleCopy}
        aria-label="Copy command"
        className="mt-0.5 shrink-0 cursor-pointer rounded-sm p-1 text-[var(--ink-muted)] hover:bg-[var(--surface)] hover:text-[var(--ink)] transition-colors"
      >
        {copied ? <Check className="size-3.5 text-[var(--ok)]" /> : <Copy className="size-3.5" />}
      </button>
    </div>
  );
}

export default function DownloadTabs({ locale }: Props) {
  const zh = locale === 'zh-tw';
  const [tab, setTab] = useState<TabId>('windows');

  const tabs: { id: TabId; label: string }[] = [
    { id: 'windows', label: 'Windows x64' },
    { id: 'linux', label: 'Linux x64' },
    { id: 'arm64', label: 'Linux ARM64' },
    { id: 'wsl2', label: 'WSL2' },
    { id: 'source', label: zh ? '原始碼執行' : 'From Source' },
    { id: 'update', label: zh ? '版本更新' : 'Updating' },
  ];

  return (
    <div className="w-full">
      {/* Tab strip */}
      <div
        role="tablist"
        aria-label={zh ? '下載與安裝平台' : 'Download and install platform'}
        className="flex gap-1 overflow-x-auto border-b border-[var(--rule)] pb-px"
      >
        {tabs.map((t) => {
          const active = tab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setTab(t.id)}
              className={`shrink-0 cursor-pointer border-b-2 px-3.5 py-2.5 text-sm whitespace-nowrap transition-colors ${
                active
                  ? 'border-[var(--accent)] text-[var(--ink)] font-medium'
                  : 'border-transparent text-[var(--ink-muted)] hover:text-[var(--ink)]'
              }`}
            >
              {t.label}
            </button>
          );
        })}
      </div>

      {/* Panel body */}
      <div className="pt-7 space-y-6">
        {tab === 'windows' && (
          <div className="grid gap-8 lg:grid-cols-[1.1fr_1fr]">
            <div className="space-y-4">
              <div className="flex flex-wrap items-center gap-3">
                <a
                  href={RELEASE_ASSETS.windows.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-2 rounded-sm bg-[var(--ink)] px-4 py-2.5 text-sm font-medium text-[var(--bg)] hover:opacity-90 transition-opacity"
                >
                  <Download className="size-4" />
                  <span>{zh ? `下載 ${LATEST_RELEASE_TAG} (Windows x64)` : `Download ${LATEST_RELEASE_TAG} (Windows x64)`}</span>
                </a>
                <a
                  href={LATEST_RELEASE_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-sm text-[var(--ink-muted)] underline decoration-[var(--rule-strong)] underline-offset-4 hover:text-[var(--ink)]"
                >
                  {zh ? '檢視 Release 頁面' : 'Release notes'}
                </a>
              </div>
              <p className="font-mono text-xs text-[var(--ink-muted)]">
                {RELEASE_ASSETS.windows.filename}
              </p>

              <ol className="mt-4 space-y-3 text-sm leading-relaxed text-[var(--ink-secondary)] list-decimal pl-5">
                <li>
                  {zh
                    ? '解壓縮至路徑簡短且無特殊權限限制的資料夾（避免放在 Program Files）。'
                    : 'Extract to a short, writable folder path (avoid Program Files).'}
                </li>
                <li>
                  {zh
                    ? '雙擊 start.bat（首次啟動會自動以內建 uv 下載 Python、相依套件與對應顯示卡的 PyTorch）。'
                    : 'Double-click start.bat (first launch uses bundled uv to install Python, deps, and matching PyTorch).'}
                </li>
                <li>
                  {zh
                    ? '自動開啟 http://127.0.0.1:8765；區網手機操作請改執行 start-lan.bat 並掃描 QR Code。'
                    : 'Open http://127.0.0.1:8765; for LAN phone/tablet access, run start-lan.bat and scan the QR code.'}
                </li>
              </ol>
            </div>

            <div className="space-y-4 border-t lg:border-t-0 lg:border-l border-[var(--rule)] pt-5 lg:pt-0 lg:pl-8 text-sm">
              <p className="font-mono text-[0.72rem] uppercase tracking-[0.09em] text-[var(--ink-muted)]">
                {zh ? 'Windows 前置需求' : 'Windows prerequisites'}
              </p>
              <ul className="space-y-2 text-[var(--ink-secondary)] leading-relaxed">
                <li>
                  <strong className="text-[var(--ink)]">NVIDIA：</strong>
                  {zh ? '安裝最新 Visual C++ 可轉散發套件即可（vc_redist.x64.exe）。' : 'Install the latest Visual C++ Redistributable (vc_redist.x64.exe).'}
                </li>
                <li>
                  <strong className="text-[var(--ink)]">AMD：</strong>
                  {zh
                    ? '建議安裝 Visual Studio Build Tools（勾選「使用 C++ 的桌面開發」），否則會改用內建 TinyCC，但可能編譯失敗。'
                    : 'Visual Studio Build Tools ("Desktop development with C++") is recommended; otherwise bundled TinyCC is used.'}
                </li>
                <li>
                  <strong className="text-[var(--ink)]">Intel：</strong>
                  {zh
                    ? '必須安裝 Visual Studio Build Tools（C++ 桌面開發），start.bat 會自動載入環境。'
                    : 'Requires Visual Studio Build Tools ("Desktop development with C++"); start.bat loads it automatically.'}
                </li>
              </ul>
              <p className="text-xs text-[var(--ink-muted)]">
                {zh ? '若解壓或載入遇到路徑過長錯誤，可在系統管理員 PowerShell 啟用長路徑：' : 'If you hit Windows MAX_PATH errors, enable long paths in an admin PowerShell:'}
              </p>
              <CopyCommand code='New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force' />
            </div>
          </div>
        )}

        {(tab === 'linux' || tab === 'arm64') && (
          <div className="grid gap-8 lg:grid-cols-[1.1fr_1fr]">
            <div className="space-y-4">
              <div className="flex flex-wrap items-center gap-3">
                <a
                  href={tab === 'linux' ? RELEASE_ASSETS.linuxX64.url : RELEASE_ASSETS.linuxArm64.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-2 rounded-sm bg-[var(--ink)] px-4 py-2.5 text-sm font-medium text-[var(--bg)] hover:opacity-90 transition-opacity"
                >
                  <Download className="size-4" />
                  <span>
                    {tab === 'linux'
                      ? zh ? `下載 ${LATEST_RELEASE_TAG} (Linux x64)` : `Download ${LATEST_RELEASE_TAG} (Linux x64)`
                      : zh ? `下載 ${LATEST_RELEASE_TAG} (Linux ARM64)` : `Download ${LATEST_RELEASE_TAG} (Linux ARM64)`}
                  </span>
                </a>
              </div>
              <p className="font-mono text-xs text-[var(--ink-muted)]">
                {tab === 'linux' ? RELEASE_ASSETS.linuxX64.filename : RELEASE_ASSETS.linuxArm64.filename}
                {tab === 'arm64' && (zh ? ' · 僅限 NVIDIA GPU' : ' · NVIDIA GPUs only')}
              </p>
              <CopyCommand
                code={`tar -xzf ${tab === 'linux' ? RELEASE_ASSETS.linuxX64.filename : RELEASE_ASSETS.linuxArm64.filename}\ncd "Better Diffusion UI"\n./start.sh`}
              />
              <p className="text-sm text-[var(--ink-muted)]">
                {zh
                  ? '啟動參數範例：./start-lan.sh（區網 QR Code）、./start.sh --port 9000、./setup.sh --gpu amd --no-triton。'
                  : 'Launcher flags: ./start-lan.sh (LAN QR code), ./start.sh --port 9000, ./setup.sh --gpu amd --no-triton.'}
              </p>
            </div>
            <div className="space-y-3 border-t lg:border-t-0 lg:border-l border-[var(--rule)] pt-5 lg:pt-0 lg:pl-8 text-sm">
              <p className="font-mono text-[0.72rem] uppercase tracking-[0.09em] text-[var(--ink-muted)]">
                {zh ? '系統編譯器與驅動' : 'Compiler & driver prerequisites'}
              </p>
              <p className="text-[var(--ink-secondary)]">
                {zh
                  ? 'Triton / torch.compile 需要系統內有 gcc 或 clang（Debian / Ubuntu）：'
                  : 'Triton / torch.compile requires gcc or clang (Debian / Ubuntu):'}
              </p>
              <CopyCommand code="sudo apt install build-essential" />
              <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
                {zh
                  ? 'NVIDIA 不必額外裝 CUDA Toolkit，只要能執行 nvidia-smi（驅動 ≥ 580，建議 595+）。'
                  : 'No separate CUDA Toolkit needed for NVIDIA—just a driver ≥ 580 (595+ recommended) with nvidia-smi.'}
              </p>
            </div>
          </div>
        )}

        {tab === 'wsl2' && (
          <div className="grid gap-8 lg:grid-cols-2 text-sm">
            <div className="space-y-3">
              <p className="font-mono text-[0.72rem] uppercase tracking-[0.09em] text-[var(--ink-muted)]">
                {zh ? '重要原則' : 'Key WSL2 rules'}
              </p>
              <ul className="space-y-2.5 text-[var(--ink-secondary)] leading-relaxed list-disc pl-5">
                <li>
                  <strong className="text-[var(--ink)]">{zh ? '解壓在 Linux 檔案系統：' : 'Use the Linux filesystem:'}</strong>
                  {zh ? '放在 ~/ 等路徑下，不要放在 /mnt/c，否則模型讀取會大幅變慢。' : ' Extract under ~/ rather than /mnt/c or model loading will be very slow.'}
                </li>
                <li>
                  <strong className="text-[var(--ink)]">NVIDIA：</strong>
                  {zh ? '只在 Windows 裝驅動（自動提供 /usr/lib/wsl/lib/nvidia-smi），切勿在 WSL2 內另裝 Linux 顯示卡驅動。' : ' Install only the Windows driver—do not install a Linux display driver inside WSL2.'}
                </li>
                <li>
                  <strong className="text-[var(--ink)]">{zh ? 'AMD：' : 'AMD:'}</strong>
                  {zh ? '在 Windows 裝支援的驅動即會自動偵測架構（異常可設 ROCM_BOOTSTRAP_FORCE_GFX_ARCH）。' : ' Automatically detected through the Windows driver (override with ROCM_BOOTSTRAP_FORCE_GFX_ARCH if needed).'}
                </li>
                <li>
                  <strong className="text-[var(--ink)]">{zh ? '手機區網與共用資料：' : 'Mobile LAN & shared data:'}</strong>
                  {zh ? '在 .wslconfig 啟用 networkingMode=mirrored；若要與 Windows 版共用資料夾，請勿兩邊同時執行。' : ' Enable networkingMode=mirrored in .wslconfig; never run Windows and WSL2 instances simultaneously against the same data/ folder.'}
                </li>
              </ul>
            </div>
            <div className="space-y-3">
              <p className="font-mono text-[0.72rem] uppercase tracking-[0.09em] text-[var(--ink-muted)]">
                {zh ? 'Intel GPU (WSL2 手動前置步驟)' : 'Intel GPU on WSL2 (manual setup)'}
              </p>
              <CopyCommand
                code={`sudo apt install -y libze1 libze-intel-gpu1 intel-opencl-icd clinfo libze-dev intel-ocloc\nsudo apt remove --purge -y intel-opencl-icd-legacy libze-intel-gpu-legacy1-1 intel-ocloc-legacy\n./setup.sh --gpu intel`}
              />
              <p className="font-mono text-[0.72rem] uppercase tracking-[0.09em] text-[var(--ink-muted)] pt-2">
                {zh ? '選用：連結 Windows 版 data/' : 'Optional: share data/ with Windows build'}
              </p>
              <CopyCommand code='ln -s "/mnt/c/Better Diffusion UI/data" data' />
            </div>
          </div>
        )}

        {tab === 'source' && (
          <div className="space-y-4 max-w-3xl text-sm">
            <p className="text-[var(--ink-secondary)] leading-relaxed">
              {zh
                ? '開發者或想體驗 main 最新提交者，需先備妥 git、uv 與 pnpm（Node.js）。Intel Windows 請從「x64 Native Tools Command Prompt for VS」執行。'
                : 'To run from source, make sure git, uv, and pnpm (Node.js) are installed. On Windows with Intel GPUs, use x64 Native Tools Command Prompt for VS.'}
            </p>
            <CopyCommand
              code={`git clone ${REPO_URL}.git\ncd Better-Diffusion-UI/frontend && pnpm install && pnpm build\ncd ../backend && uv run --no-project install_torch.py && uv run better-diffusion-ui`}
            />
          </div>
        )}

        {tab === 'update' && (
          <div className="grid gap-6 md:grid-cols-2 text-sm">
            <div className="space-y-2.5 border-l-2 border-[var(--accent)] pl-4">
              <p className="font-medium text-[var(--ink)]">{zh ? '安全更新步驟' : 'Safe update procedure'}</p>
              <p className="text-[var(--ink-secondary)] leading-relaxed">
                {zh
                  ? '保留 data/（模型、生成圖、設定）與 runtime/（uv Python 與快取），先完整刪除舊的 app/ 資料夾（請勿直接覆蓋！），再放入新版 app/ 與根目錄有更新的啟動腳本。下次啟動會沿用 runtime/ 快取並自動重建虛擬環境。'
                  : 'Keep data/ and runtime/, delete the entire app/ folder first (do not overwrite in place), then copy in the new app/ folder and any updated root launcher scripts. Next launch reuses runtime/ cache and rebuilds automatically.'}
              </p>
            </div>
            <div className="space-y-2.5 border-l-2 border-[var(--rule-strong)] pl-4">
              <p className="font-medium text-[var(--ink)]">{zh ? '完全移除' : 'Uninstalling'}</p>
              <p className="text-[var(--ink-secondary)] leading-relaxed">
                {zh
                  ? '直接刪除整個 Better Diffusion UI 資料夾即可。外部快取可能僅殘留 Triton / torch.compile 快取以及 AMD 的 ~/.miopen。'
                  : 'Delete the entire Better Diffusion UI folder. Only external Triton / torch.compile caches and AMD’s ~/.miopen may remain outside the directory.'}
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
