export type Locale = 'en' | 'zh-tw';

export const LOCALES: readonly Locale[] = ['en', 'zh-tw'] as const;
export const DEFAULT_LOCALE: Locale = 'en';

export const BASE_URL = import.meta.env.BASE_URL.endsWith('/')
  ? import.meta.env.BASE_URL
  : `${import.meta.env.BASE_URL}/`;

/** Prefix a root-relative path with Astro's configured `base` (works on both `/` and `/Better-Diffusion-UI/`). */
export function withBase(path: string): string {
  const clean = path.replace(/^\/+/, '');
  return clean ? `${BASE_URL}${clean}` : BASE_URL;
}

export function localeHref(locale: Locale, subpath = ''): string {
  const trimmed = subpath.replace(/^\/+|\/+$/g, '');
  return trimmed ? withBase(`${locale}/${trimmed}/`) : withBase(`${locale}/`);
}

/** Map the current Astro pathname to the same route in the target locale. */
export function switchLocaleHref(currentPathname: string, target: Locale): string {
  const baseNoSlash = BASE_URL.replace(/\/+$/, '');
  let rel = currentPathname;
  if (baseNoSlash && rel.startsWith(baseNoSlash)) {
    rel = rel.slice(baseNoSlash.length);
  }
  rel = rel.replace(/^\/+/, '');
  const parts = rel.split('/').filter(Boolean);
  if (parts[0] === 'en' || parts[0] === 'zh-tw') {
    parts.shift();
  }
  return localeHref(target, parts.join('/'));
}

export function isActivePath(currentPathname: string, targetHref: string): boolean {
  const norm = (s: string) => (s.endsWith('/') ? s : `${s}/`);
  return norm(currentPathname) === norm(targetHref);
}

export function isUnderSection(currentPathname: string, locale: Locale, section: string): boolean {
  const prefix = localeHref(locale, section);
  return currentPathname.startsWith(prefix);
}

export interface NavItem {
  label: string;
  href: string;
  hint?: string;
}

export interface SiteStrings {
  htmlLang: string;
  localeLabel: string;
  otherLocale: Locale;
  otherLocaleLabel: string;
  skipToContent: string;
  nav: {
    home: string;
    guide: string;
    features: string;
    models: string;
    github: string;
    menuOpen: string;
    menuClose: string;
    themeToggle: string;
    themeToLight: string;
    themeToDark: string;
    switchLanguage: string;
  };
  featuresMenu: NavItem[];
  modelsMenu: NavItem[];
  article: {
    onThisPage: string;
    previous: string;
    next: string;
    specsTitle: string;
    backToTop: string;
    zoomImage: string;
    closeLightbox: string;
    licenseNote: string;
  };
  footer: {
    tagline: string;
    releases: string;
    issues: string;
    license: string;
    copyright: string;
    deployNote: string;
  };
}

export const SITE_STRINGS: Record<Locale, SiteStrings> = {
  'zh-tw': {
    htmlLang: 'zh-Hant-TW',
    localeLabel: '繁中',
    otherLocale: 'en',
    otherLocaleLabel: 'EN',
    skipToContent: '跳至主要內容',
    nav: {
      home: '首頁',
      guide: '使用指南',
      features: '功能教學',
      models: '特定模型',
      github: 'GitHub',
      menuOpen: '開啟導覽選單',
      menuClose: '關閉導覽選單',
      themeToggle: '切換深淺色主題',
      themeToLight: '切換為淺色模式',
      themeToDark: '切換為深色模式',
      switchLanguage: '切換為 English',
    },
    featuresMenu: [
      { label: 'Offload 原理及設定', href: 'features/offload', hint: '4 種模式、VRAM／RAM 流動與平台調校' },
      { label: '採樣器與排程', href: 'features/samplers', hint: 'SDXL 26 種、Flow 18 種與特性篩選' },
      { label: 'Cache 加速與校準', href: 'features/cache', hint: '8 種快取演算法、時間軸模擬與校準流程' },
      { label: '效能與量化加速', href: 'features/performance', hint: 'torch.compile、FP8／INT8、GGUF 與 LoRA 融合' },
    ],
    modelsMenu: [
      { label: 'SDXL', href: 'models/sdxl', hint: 'Checkpoint／Split、v-pred 與 DeepCache' },
      { label: 'Anima & Anima 3.8B', href: 'models/anima', hint: 'Standard／Turbo、共用資料夾與 Connector v2' },
      { label: 'MOSS-Image', href: 'models/moss-image', hint: 'Unsloth 量化、Skip Layers／SLG 與排程限制' },
      { label: 'Krea 2', href: 'models/krea2', hint: 'Gated 手動下載、自動 shift 與 cfg - 1' },
      { label: 'Z-Image', href: 'models/z-image', hint: 'Base／Turbo、fp32 檔案提醒與 RoPE 優化' },
    ],
    article: {
      onThisPage: '本頁段落',
      previous: '上一篇',
      next: '下一篇',
      specsTitle: '快速規格',
      backToTop: '回到頂部',
      zoomImage: '點擊放大檢視',
      closeLightbox: '關閉預覽',
      licenseNote: '授權說明',
    },
    footer: {
      tagline: '在自己的 GPU 上離線執行擴散模型，免除繁瑣 Python 環境建置。',
      releases: '下載 Releases',
      issues: '問題回報',
      license: 'Apache-2.0 授權',
      copyright: 'OKTW Network · Better Diffusion UI',
      deployNote: '純靜態網站，可部署於 GitHub Pages 或 Cloudflare Pages。',
    },
  },
  en: {
    htmlLang: 'en',
    localeLabel: 'EN',
    otherLocale: 'zh-tw',
    otherLocaleLabel: '繁中',
    skipToContent: 'Skip to main content',
    nav: {
      home: 'Home',
      guide: 'Guide',
      features: 'Features',
      models: 'Models',
      github: 'GitHub',
      menuOpen: 'Open navigation menu',
      menuClose: 'Close navigation menu',
      themeToggle: 'Toggle color theme',
      themeToLight: 'Switch to light mode',
      themeToDark: 'Switch to dark mode',
      switchLanguage: 'Switch to 繁體中文',
    },
    featuresMenu: [
      { label: 'Offload & Memory', href: 'features/offload', hint: '4 modes, VRAM/RAM streaming & vendor tuning' },
      { label: 'Samplers & Schedules', href: 'features/samplers', hint: '26 SDXL & 18 Flow samplers compared' },
      { label: 'Cache & Calibration', href: 'features/cache', hint: '8 step-skipping methods & timeline simulator' },
      { label: 'Performance & Quantization', href: 'features/performance', hint: 'torch.compile, FP8/INT8, GGUF & LoRA fuse' },
    ],
    modelsMenu: [
      { label: 'SDXL', href: 'models/sdxl', hint: 'Checkpoint vs Split, v-pred & DeepCache' },
      { label: 'Anima & Anima 3.8B', href: 'models/anima', hint: 'Standard/Turbo, shared dirs & Connector v2' },
      { label: 'MOSS-Image', href: 'models/moss-image', hint: 'Unsloth quants, Skip Layers/SLG & grid quirks' },
      { label: 'Krea 2', href: 'models/krea2', hint: 'Gated manual download, auto shift & cfg - 1' },
      { label: 'Z-Image', href: 'models/z-image', hint: 'Base/Turbo, fp32 size note & RoPE compile' },
    ],
    article: {
      onThisPage: 'On this page',
      previous: 'Previous',
      next: 'Next',
      specsTitle: 'Quick specs',
      backToTop: 'Back to top',
      zoomImage: 'Click to enlarge',
      closeLightbox: 'Close preview',
      licenseNote: 'License note',
    },
    footer: {
      tagline: 'Run modern diffusion models on your own GPU—without fighting Python environments.',
      releases: 'Releases',
      issues: 'Issues',
      license: 'Apache-2.0 License',
      copyright: 'OKTW Network · Better Diffusion UI',
      deployNote: 'Static site ready for GitHub Pages and Cloudflare Pages.',
    },
  },
};

export function getPrevNext(locale: Locale, currentSlug: string, section: 'features' | 'models') {
  const s = SITE_STRINGS[locale];
  const list = section === 'features' ? s.featuresMenu : s.modelsMenu;
  const target = `${section}/${currentSlug}`;
  const idx = list.findIndex((item) => item.href === target);
  if (idx === -1) return { prev: null, next: null };
  return {
    prev: idx > 0 ? { ...list[idx - 1], fullHref: localeHref(locale, list[idx - 1].href) } : null,
    next: idx < list.length - 1 ? { ...list[idx + 1], fullHref: localeHref(locale, list[idx + 1].href) } : null,
  };
}
