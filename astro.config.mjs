import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import react from '@astrojs/react';
import sitemap from '@astrojs/sitemap';
import tailwindcss from '@tailwindcss/vite';

const isCloudflarePages = process.env.CF_PAGES === '1';
const rawBase = process.env.SITE_BASE ?? (isCloudflarePages ? '/' : '/Better-Diffusion-UI');
const normalizedBase =
  rawBase === '/' || rawBase === '' ? '/' : `/${rawBase.replace(/^\/+|\/+$/g, '')}/`;

const siteUrl =
  process.env.SITE_URL ??
  process.env.CF_PAGES_URL ??
  'https://oktw-network.github.io';

export default defineConfig({
  site: siteUrl.replace(/\/+$/, ''),
  base: normalizedBase,
  output: 'static',
  trailingSlash: 'always',
  integrations: [
    mdx(),
    react(),
    sitemap({
      filter: (page) => {
        const pathname = new URL(page).pathname;
        return pathname !== normalizedBase && pathname !== `${normalizedBase}index.html`;
      },
    }),
  ],
  vite: {
    plugins: [tailwindcss()],
  },
  markdown: {
    shikiConfig: {
      themes: {
        light: 'github-light',
        dark: 'github-dark-dimmed',
      },
      wrap: true,
    },
  },
});
