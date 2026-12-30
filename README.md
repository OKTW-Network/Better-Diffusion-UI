# Better Diffusion UI — Website

Static bilingual (`zh-TW` / `en`) website for [Better Diffusion UI](https://github.com/OKTW-Network/Better-Diffusion-UI), built with Astro, MDX, React islands, and Tailwind CSS v4.

This branch (`website`) is an orphan branch kept completely separate from `main`.

## Local Development

```sh
pnpm install
pnpm dev      # http://localhost:4321/Better-Diffusion-UI/
pnpm check    # Astro + TypeScript checks
pnpm build    # Outputs static site to dist/
```

## Deployment

### GitHub Pages (default)

`.github/workflows/deploy-pages.yml` triggers automatically on pushes to `website` and builds with `SITE_BASE=/Better-Diffusion-UI`.
In the GitHub repository settings, enable **Settings → Pages → Build and deployment → Source: GitHub Actions**.

### Cloudflare Pages

Connect the repository, select branch `website`, and configure:

- **Build command**: `pnpm build`
- **Output directory**: `dist`
- **Environment variables**: none required (`CF_PAGES=1` automatically sets `SITE_BASE=/`). Optionally override `SITE_URL` if using a custom domain.

## Editing Content

- Traditional Chinese articles: `src/content/zh-tw/`
- English articles: `src/content/en/`
- Shared specs, sampler lists, cache defaults, and release filenames: `src/lib/siteData.ts`
- Optional GPU sample renders: drop PNG/WebP/JPG files into `src/assets/samples/` (see `src/assets/samples/README.md`).
