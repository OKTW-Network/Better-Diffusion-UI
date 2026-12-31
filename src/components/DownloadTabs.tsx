import { useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import { CI_ARTIFACTS_URL, LATEST_RELEASE_TAG, LATEST_RELEASE_URL, RELEASE_ASSETS, REPO_URL } from '../lib/siteData';
import type { Locale } from '../lib/i18n';

const VC_REDIST_URL = 'https://aka.ms/vs/17/release/vc_redist.x64.exe';
const VS_BUILD_TOOLS_URL = 'https://aka.ms/vs/17/release/vs_BuildTools.exe';

interface Props {
  locale: Locale;
}

type TabId = 'windows' | 'linux' | 'arm64' | 'wsl2' | 'source' | 'update';

function CopyCommand({ code, label }: { code: string; label: string }) {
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
        aria-label={label}
        className="mt-0.5 shrink-0 cursor-pointer rounded-sm p-1 text-[var(--ink-muted)] hover:bg-[var(--surface)] hover:text-[var(--ink)] transition-colors"
      >
        {copied ? <Check className="size-3.5 text-[var(--ok)]" /> : <Copy className="size-3.5" />}
      </button>
    </div>
  );
}

export default function DownloadTabs({ locale }: Props) {
  const zh = locale === 'zh-tw';
  const copyLabel = zh ? '複製指令' : 'Copy command';
  const [tab, setTab] = useState<TabId>('windows');

  const tabs: { id: TabId; label: string }[] = [
    { id: 'windows', label: 'Windows x64' },
    { id: 'linux', label: 'Linux x64' },
    { id: 'arm64', label: 'Linux ARM64' },
    { id: 'wsl2', label: 'WSL2' },
    { id: 'source', label: zh ? '原始碼執行' : 'From Source' },
    { id: 'update', label: zh ? '版本更新' : 'Updating' },
  ];

  const devBuildNote = (
    <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
      {zh ? (
        <>
          若想使用最新開發版，可改從{' '}
          <a
            href={CI_ARTIFACTS_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="text-[var(--ink-secondary)] underline decoration-[var(--rule-strong)] underline-offset-2 hover:text-[var(--accent)]"
          >
            CI Artifacts
          </a>
          {' '}下載（需登入 GitHub 帳號）。
        </>
      ) : (
        <>
          For the latest dev build, download from{' '}
          <a
            href={CI_ARTIFACTS_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="text-[var(--ink-secondary)] underline decoration-[var(--rule-strong)] underline-offset-2 hover:text-[var(--accent)]"
          >
            CI Artifacts
          </a>
          {' '}(GitHub login required).
        </>
      )}
    </p>
  );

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
                  <span>{zh ? `下載 ${LATEST_RELEASE_TAG}（Windows x64）` : `Download ${LATEST_RELEASE_TAG} (Windows x64)`}</span>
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
              {devBuildNote}

              <ol className="mt-4 space-y-3 text-sm leading-relaxed text-[var(--ink-secondary)] list-decimal pl-5">
                <li>
                  {zh
                    ? '解壓縮到剩餘空間充足、路徑簡短的資料夾（避免放在 Program Files）。'
                    : 'Extract to a short, writable folder with plenty of free space (avoid Program Files).'}
                </li>
                <li>
                  {zh
                    ? '雙擊 start.bat 即可開啟（僅限本機，預設位址為 http://127.0.0.1:8765）。若要讓區網的手機或平板連線，請改執行 start-lan.bat。'
                    : 'Double-click start.bat (local access only, default http://127.0.0.1:8765); run start-lan.bat for LAN phone/tablet access.'}
                </li>
                <li>
                  {zh
                    ? '首次啟動會自動下載執行環境與對應顯示卡的 PyTorch，大約需要幾分鐘。完成後用瀏覽器開啟終端機顯示的網址就能使用。網址內含登入權杖，開啟一次後瀏覽器會記住登入狀態。若要從區網連線，直接用手機掃描終端機上的 QR Code 即可。'
                    : 'First launch downloads the runtime and GPU-matched PyTorch (a few minutes). Open the URL printed in the terminal in your browser (it includes your login token, which your browser remembers after the first visit). For LAN access, scan the QR code shown in the terminal.'}
                </li>
              </ol>
            </div>

            <div className="space-y-4 border-t lg:border-t-0 lg:border-l border-[var(--rule)] pt-5 lg:pt-0 lg:pl-8 text-sm">
              <p className="font-mono text-[0.72rem] uppercase tracking-[0.09em] text-[var(--ink-muted)]">
                {zh ? 'Windows 編譯加速前置需求（torch.compile）' : 'Windows prerequisites (for torch.compile)'}
              </p>
              <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
                {zh
                  ? '一般圖片生成不需要額外安裝編譯工具。若要開啟 torch.compile 加速，請依顯示卡廠牌準備下列元件：'
                  : 'Standard image generation works without compiler tools. To enable torch.compile acceleration, install the prerequisites for your GPU vendor:'}
              </p>
              <ul className="space-y-2 text-[var(--ink-secondary)] leading-relaxed">
                <li>
                  <strong className="text-[var(--ink)]">NVIDIA：</strong>
                  {zh ? (
                    <>
                      安裝最新版{' '}
                      <a href={VC_REDIST_URL} target="_blank" rel="noopener noreferrer" className="underline decoration-[var(--rule-strong)] underline-offset-2 hover:text-[var(--accent)]">
                        Visual C++ 可轉散發套件
                      </a>
                      {' '}即可。
                    </>
                  ) : (
                    <>
                      Install the latest{' '}
                      <a href={VC_REDIST_URL} target="_blank" rel="noopener noreferrer" className="underline decoration-[var(--rule-strong)] underline-offset-2 hover:text-[var(--accent)]">
                        Visual C++ Redistributable
                      </a>
                      .
                    </>
                  )}
                </li>
                <li>
                  <strong className="text-[var(--ink)]">AMD：</strong>
                  {zh ? (
                    <>
                      除最新版{' '}
                      <a href={VC_REDIST_URL} target="_blank" rel="noopener noreferrer" className="underline decoration-[var(--rule-strong)] underline-offset-2 hover:text-[var(--accent)]">
                        Visual C++ 可轉散發套件
                      </a>
                      {' '}外，建議再安裝{' '}
                      <a href={VS_BUILD_TOOLS_URL} target="_blank" rel="noopener noreferrer" className="underline decoration-[var(--rule-strong)] underline-offset-2 hover:text-[var(--accent)]">
                        Visual Studio Build Tools
                      </a>
                      （勾選「使用 C++ 的桌面開發」）。若未安裝，會改用內建的 TinyCC，可能導致編譯失敗。
                    </>
                  ) : (
                    <>
                      Install the latest{' '}
                      <a href={VC_REDIST_URL} target="_blank" rel="noopener noreferrer" className="underline decoration-[var(--rule-strong)] underline-offset-2 hover:text-[var(--accent)]">
                        Visual C++ Redistributable
                      </a>
                      , plus{' '}
                      <a href={VS_BUILD_TOOLS_URL} target="_blank" rel="noopener noreferrer" className="underline decoration-[var(--rule-strong)] underline-offset-2 hover:text-[var(--accent)]">
                        Visual Studio Build Tools
                      </a>
                      {' '}(“Desktop development with C++”) is recommended; otherwise bundled TinyCC is used and may fail to compile.
                    </>
                  )}
                </li>
                <li>
                  <strong className="text-[var(--ink)]">Intel：</strong>
                  {zh ? (
                    <>
                      必須安裝{' '}
                      <a href={VS_BUILD_TOOLS_URL} target="_blank" rel="noopener noreferrer" className="underline decoration-[var(--rule-strong)] underline-offset-2 hover:text-[var(--accent)]">
                        Visual Studio Build Tools
                      </a>
                      （勾選「使用 C++ 的桌面開發」），安裝後直接執行 start.bat 即可（會自動載入環境）。
                    </>
                  ) : (
                    <>
                      Requires{' '}
                      <a href={VS_BUILD_TOOLS_URL} target="_blank" rel="noopener noreferrer" className="underline decoration-[var(--rule-strong)] underline-offset-2 hover:text-[var(--accent)]">
                        Visual Studio Build Tools
                      </a>
                      {' '}(“Desktop development with C++”). Then run start.bat normally; it loads the environment automatically.
                    </>
                  )}
                </li>
              </ul>
              <p className="text-xs text-[var(--ink-muted)] leading-relaxed">
                {zh
                  ? '若啟動時提示「未啟用長路徑」，請以系統管理員身分開啟命令提示字元，執行下列指令後重新啟動 Windows：'
                  : 'If startup warns that long paths are disabled, run this in an Administrator Command Prompt and restart Windows:'}
              </p>
              <CopyCommand label={copyLabel} code='reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f' />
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
                      ? zh ? `下載 ${LATEST_RELEASE_TAG}（Linux x64）` : `Download ${LATEST_RELEASE_TAG} (Linux x64)`
                      : zh ? `下載 ${LATEST_RELEASE_TAG}（Linux ARM64）` : `Download ${LATEST_RELEASE_TAG} (Linux ARM64)`}
                  </span>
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
                {tab === 'linux' ? RELEASE_ASSETS.linuxX64.filename : RELEASE_ASSETS.linuxArm64.filename}
                {tab === 'arm64' && (zh ? ' · 僅限 NVIDIA GPU' : ' · NVIDIA GPUs only')}
              </p>
              {devBuildNote}
              <CopyCommand
                label={copyLabel}
                code={`tar -xzf ${tab === 'linux' ? RELEASE_ASSETS.linuxX64.filename : RELEASE_ASSETS.linuxArm64.filename}\ncd "Better Diffusion UI"\n./start.sh`}
              />
              <p className="text-sm text-[var(--ink-muted)] leading-relaxed">
                {tab === 'linux'
                  ? zh
                    ? '常用啟動選項包括：./start-lan.sh（區網 QR Code）、./start.sh --port 9000（自訂連接埠）、./setup.sh --gpu nvidia|amd|intel（指定顯示卡廠牌）、./setup.sh --no-triton（停用 Triton）。'
                    : 'Common options: ./start-lan.sh (LAN QR code), ./start.sh --port 9000 (custom port), ./setup.sh --gpu nvidia|amd|intel (pick GPU vendor), ./setup.sh --no-triton (disable Triton).'
                  : zh
                    ? '常用啟動選項包括：./start-lan.sh（區網 QR Code）、./start.sh --port 9000（自訂連接埠）、./setup.sh --no-triton（停用 Triton）。'
                    : 'Common options: ./start-lan.sh (LAN QR code), ./start.sh --port 9000 (custom port), ./setup.sh --no-triton (disable Triton).'}
              </p>
            </div>
            <div className="space-y-3 border-t lg:border-t-0 lg:border-l border-[var(--rule)] pt-5 lg:pt-0 lg:pl-8 text-sm">
              <p className="font-mono text-[0.72rem] uppercase tracking-[0.09em] text-[var(--ink-muted)]">
                {zh ? '系統編譯器與驅動' : 'Compiler & driver prerequisites'}
              </p>
              <p className="text-[var(--ink-secondary)]">
                {zh
                  ? '若要用 torch.compile 加速，請先安裝 gcc 或 clang（Debian / Ubuntu）：'
                  : 'For torch.compile acceleration, install gcc or clang first (Debian / Ubuntu):'}
              </p>
              <CopyCommand label={copyLabel} code="sudo apt install build-essential" />
              <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
                {zh
                  ? 'NVIDIA 不需另裝 CUDA Toolkit，只要系統已安裝驅動程式（≥ 580，建議 595 以上），且能執行 nvidia-smi 即可。'
                  : 'No separate CUDA Toolkit is needed for NVIDIA; just install driver ≥ 580 (595+ recommended) with nvidia-smi available.'}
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
                  <strong className="text-[var(--ink)]">{zh ? '解壓縮到 Linux 檔案系統：' : 'Use the Linux filesystem:'}</strong>
                  {zh ? '請放在 ~/ 等 Linux 路徑下，不要放在 /mnt/c，否則讀取模型會非常慢。' : ' Extract under ~/ rather than /mnt/c or model loading will be very slow.'}
                </li>
                <li>
                  <strong className="text-[var(--ink)]">NVIDIA：</strong>
                  {zh ? '只在 Windows 安裝驅動程式，切勿在 WSL2 內另裝 Linux 顯示卡驅動或含驅動的 CUDA 套件。' : ' Install only the Windows driver; do not install a Linux display driver inside WSL2.'}
                </li>
                <li>
                  <strong className="text-[var(--ink)]">{zh ? 'AMD：' : 'AMD:'}</strong>
                  {zh ? '在 Windows 安裝支援的驅動即會自動偵測，無需另裝 Linux 驅動。' : ' Automatically detected through the Windows driver; no separate Linux driver is needed.'}
                </li>
                <li>
                  <strong className="text-[var(--ink)]">{zh ? '手機區網與共用資料：' : 'Mobile LAN & shared data:'}</strong>
                  {zh ? '先在 Windows 的 .wslconfig 啟用 networkingMode=mirrored（或設定 port 轉送），再執行 ./start-lan.sh。若與 Windows 版共用 data/，兩邊請勿同時執行。' : ' Enable networkingMode=mirrored in Windows .wslconfig (or set port forwarding) before running ./start-lan.sh. Never run Windows and WSL2 instances at the same time against the same data/ folder.'}
                </li>
              </ul>
            </div>
            <div className="space-y-3">
              <p className="font-mono text-[0.72rem] uppercase tracking-[0.09em] text-[var(--ink-muted)]">
                {zh ? 'Intel GPU（WSL2 手動設定）' : 'Intel GPU on WSL2 (manual setup)'}
              </p>
              <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
                {zh
                  ? '請先在 Windows 安裝最新版 Intel 顯示卡驅動程式，再於 WSL2 內依序執行：'
                  : 'Install the latest Intel graphics driver on Windows first, then run these commands inside WSL2:'}
              </p>
              <CopyCommand
                label={copyLabel}
                code={`sudo apt install -y libze1 libze-intel-gpu1 intel-opencl-icd clinfo libze-dev intel-ocloc\nsudo apt remove --purge -y intel-opencl-icd-legacy libze-intel-gpu-legacy1-1 intel-ocloc-legacy\n./setup.sh --gpu intel`}
              />
              <p className="font-mono text-[0.72rem] uppercase tracking-[0.09em] text-[var(--ink-muted)] pt-2">
                {zh ? '選用：與 Windows 版共用 data/' : 'Optional: share data/ with Windows build'}
              </p>
              <CopyCommand label={copyLabel} code='ln -s "/mnt/c/Better Diffusion UI/data" data' />
            </div>
          </div>
        )}

        {tab === 'source' && (
          <div className="space-y-4 max-w-3xl text-sm">
            <p className="text-[var(--ink-secondary)] leading-relaxed">
              {zh
                ? '從原始碼執行需要 git、uv、Node.js 與 pnpm。若在 Windows 使用 Intel 顯示卡，請從「x64 Native Tools Command Prompt for VS」啟動。'
                : 'To run from source, make sure git, uv, Node.js, and pnpm are installed. On Windows with Intel GPUs, launch from “x64 Native Tools Command Prompt for VS”.'}
            </p>
            <CopyCommand
              label={copyLabel}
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
                  ? '更新時請保留 data/（模型、生成圖、設定）與 runtime/（Python 與套件快取），先將舊的 app/ 資料夾完整刪除（不要直接覆蓋），再放入新版 app/ 與根目錄有異動的啟動檔。下次啟動時會沿用 runtime/ 快取並自動重建環境。'
                  : 'Keep data/ (models, outputs, settings) and runtime/ (Python and package cache), delete the entire app/ folder first (do not overwrite in place), then copy in the new app/ folder and any updated root launcher scripts. The next launch reuses runtime/ cache and rebuilds automatically.'}
              </p>
            </div>
            <div className="space-y-2.5 border-l-2 border-[var(--rule-strong)] pl-4">
              <p className="font-medium text-[var(--ink)]">{zh ? '完全移除' : 'Uninstalling'}</p>
              <p className="text-[var(--ink-secondary)] leading-relaxed">
                {zh
                  ? '直接刪除整個 Better Diffusion UI 資料夾即可。資料夾外最多只會留下 Triton / torch.compile 快取，以及 AMD 的 ~/.miopen。'
                  : 'Delete the entire Better Diffusion UI folder. Only external Triton / torch.compile caches and AMD’s ~/.miopen may remain outside the directory.'}
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
