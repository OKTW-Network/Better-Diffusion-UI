export type Locale = 'en' | 'zh-tw';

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
    primaryLabel: string;
    mobileLabel: string;
    home: string;
    guide: string;
    features: string;
    models: string;
    github: string;
    menuOpen: string;
    themeToggle: string;
    switchLanguage: string;
  };
  featuresMenu: NavItem[];
  modelsMenu: NavItem[];
  article: {
    navLabel: string;
    onThisPage: string;
    previous: string;
    next: string;
    closeLightbox: string;
  };
  footer: {
    tagline: string;
    links: string;
    releases: string;
    issues: string;
    license: string;
    copyright: string;
    licenseNote: string;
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
      primaryLabel: '主要導覽',
      mobileLabel: '行動版導覽',
      home: '首頁',
      guide: '使用指南',
      features: '功能教學',
      models: '模型介紹',
      github: 'GitHub',
      menuOpen: '開啟導覽選單',
      themeToggle: '切換深淺色主題',
      switchLanguage: '切換為 English',
    },
    featuresMenu: [
      { label: 'Offload 原理與設定', href: 'features/offload', hint: '4 種 CPU Offload 模式、記憶體預估與選用建議' },
      { label: '取樣器與排程', href: 'features/samplers', hint: '26 種 SDXL、18 種 Flow 取樣器，以及 ODE / SDE 與排程選擇' },
      { label: '快取加速與校準', href: 'features/cache', hint: '8 種快取方法、跳步模擬與單模型校準' },
      { label: '效能與量化加速', href: 'features/performance', hint: 'torch.compile、量化加速、GGUF 與系統效能設定' },
    ],
    modelsMenu: [
      { label: 'SDXL', href: 'models/sdxl', hint: '單檔與分拆架構、v-prediction 與 DeepCache' },
      { label: 'Anima 與 Anima 3.8B', href: 'models/anima', hint: 'Standard / Turbo、共用元件與 3.8B 進階版' },
      { label: 'MOSS-Image', href: 'models/moss-image', hint: 'Unsloth 預量化、跳過層 / SLG 與排程說明' },
      { label: 'Krea 2', href: 'models/krea2', hint: '手動下載來源、Raw / Turbo 與建議設定' },
      { label: 'Z-Image', href: 'models/z-image', hint: 'Base / Turbo 變體、Turbo 檔案大小提醒與建議設定' },
    ],
    article: {
      navLabel: '文章導覽',
      onThisPage: '本頁段落',
      previous: '上一篇',
      next: '下一篇',
      closeLightbox: '關閉預覽',
    },
    footer: {
      tagline: '在本機執行 AI 圖片生成模型，用電腦或手機都能順手操作的網頁介面。',
      links: '相關連結',
      releases: '下載 Releases',
      issues: '問題回報',
      license: 'Apache-2.0 授權',
      copyright: 'OKTW Network · Better Diffusion UI',
      licenseNote: 'Apache-2.0 開源授權。模型權重請遵守各自的授權條款。',
    },
  },
  en: {
    htmlLang: 'en',
    localeLabel: 'EN',
    otherLocale: 'zh-tw',
    otherLocaleLabel: '繁中',
    skipToContent: 'Skip to main content',
    nav: {
      primaryLabel: 'Primary',
      mobileLabel: 'Mobile',
      home: 'Home',
      guide: 'Guide',
      features: 'Features',
      models: 'Models',
      github: 'GitHub',
      menuOpen: 'Open navigation menu',
      themeToggle: 'Toggle color theme',
      switchLanguage: 'Switch to 繁體中文',
    },
    featuresMenu: [
      { label: 'Offload & Memory', href: 'features/offload', hint: '4 offload modes, VRAM/RAM estimates & selection tips' },
      { label: 'Samplers & Schedules', href: 'features/samplers', hint: '26 SDXL & 18 Flow samplers, ODE vs SDE & schedules' },
      { label: 'Cache & Calibration', href: 'features/cache', hint: '8 step-skipping methods, timeline preview & calibration' },
      { label: 'Performance & Quantization', href: 'features/performance', hint: 'torch.compile, quantized models, GGUF & system toggles' },
    ],
    modelsMenu: [
      { label: 'SDXL', href: 'models/sdxl', hint: 'Checkpoint vs Split, v-prediction & DeepCache' },
      { label: 'Anima & Anima 3.8B', href: 'models/anima', hint: 'Standard/Turbo variants, shared components & 3.8B' },
      { label: 'MOSS-Image', href: 'models/moss-image', hint: 'Unsloth quants, Skip Layers/SLG & schedule tips' },
      { label: 'Krea 2', href: 'models/krea2', hint: 'Manual download sources, Raw/Turbo & defaults' },
      { label: 'Z-Image', href: 'models/z-image', hint: 'Base/Turbo variants, fp32 size note & defaults' },
    ],
    article: {
      navLabel: 'Article navigation',
      onThisPage: 'On this page',
      previous: 'Previous',
      next: 'Next',
      closeLightbox: 'Close preview',
    },
    footer: {
      tagline: 'A portable web UI for running AI image generation models locally on desktop and mobile.',
      links: 'Links',
      releases: 'Releases',
      issues: 'Issues',
      license: 'Apache-2.0 License',
      copyright: 'OKTW Network · Better Diffusion UI',
      licenseNote: 'Apache-2.0 open source · Model weights remain under their original licenses.',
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
