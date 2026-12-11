import babel from '@rolldown/plugin-babel'
import tailwindcss from '@tailwindcss/vite'
import react, { reactCompilerPreset } from '@vitejs/plugin-react'
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { brotliCompressSync, constants, gzipSync } from 'node:zlib'
import { defineConfig, type Plugin } from 'vite'

function precompressAssets(): Plugin {
  let outDir = ''
  return {
    name: 'precompress-assets',
    apply: 'build',
    configResolved(config) {
      outDir = resolve(config.root, config.build.outDir)
    },
    closeBundle() {
      for (const entry of readdirSync(outDir, { recursive: true, withFileTypes: true })) {
        if (!entry.isFile() || !/\.(js|css|html|svg|json)$/.test(entry.name)) continue
        const filePath = join(entry.parentPath, entry.name)
        const raw = readFileSync(filePath)
        if (raw.length < 1024) continue
        const br = brotliCompressSync(raw, {
          params: { [constants.BROTLI_PARAM_QUALITY]: constants.BROTLI_MAX_QUALITY },
        })
        if (br.length < raw.length) writeFileSync(`${filePath}.br`, br)
        const gz = gzipSync(raw, { level: constants.Z_BEST_COMPRESSION })
        if (gz.length < raw.length) writeFileSync(`${filePath}.gz`, gz)
      }
    },
  }
}

export default defineConfig({
  plugins: [
    react(),
    babel({
      exclude: [/[/\\]node_modules[/\\]/, /[/\\]VirtualThumbList\.tsx$/],
      presets: [
        reactCompilerPreset({
          logger: {
            logEvent(filename, event) {
              if (event.kind === 'CompileError' || event.kind === 'PipelineError') {
                const loc = event.fnLoc ? `:${event.fnLoc.start.line}` : ''
                const detail =
                  event.kind === 'CompileError'
                    ? (event.detail.reason ?? event.detail.description)
                    : event.data
                console.warn(`[react-compiler] ${filename ?? 'unknown'}${loc}: ${detail}`)
              }
            },
          },
        }),
      ],
    }),
    tailwindcss(),
    precompressAssets(),
  ],
  resolve: {
    alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
  },
  server: {
    host: true, // let phones on the LAN reach the dev server
    proxy: { '/api': 'http://127.0.0.1:8765' },
  },
  build: {
    license: true,
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            {
              name: 'react',
              test: /node_modules[\\/](react|react-dom|scheduler)[\\/]/,
              priority: 20,
            },
            {
              name: 'vendor',
              test: /node_modules[\\/]/,
              priority: 10,
            },
          ],
        },
      },
    },
  },
})
