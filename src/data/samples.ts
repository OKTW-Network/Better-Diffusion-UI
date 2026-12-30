import type { ImageMetadata } from 'astro';

const sampleFiles = import.meta.glob<{ default: ImageMetadata }>(
  '../assets/samples/*.{png,webp,jpg,jpeg}',
  { eager: true },
);

/**
 * Look up an optional user-supplied GPU sample render by base filename (without extension).
 * Example: dropping `src/assets/samples/sdxl-sample.webp` automatically activates `<SampleSlot id="sdxl-sample" />`.
 */
export function getSampleImage(id: string): ImageMetadata | null {
  for (const [path, mod] of Object.entries(sampleFiles)) {
    const file = path.split('/').pop() ?? '';
    const stem = file.replace(/\.[^.]+$/, '');
    if (stem === id) return mod.default;
  }
  return null;
}
