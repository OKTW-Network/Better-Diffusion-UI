import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const articleSchema = z.object({
  title: z.string(),
  description: z.string(),
  kicker: z.string().optional(),
  summary: z.string().optional(),
  specs: z
    .array(
      z.object({
        label: z.string(),
        value: z.string(),
      }),
    )
    .optional(),
});

const guide = defineCollection({
  loader: glob({ pattern: '*/guide/index.mdx', base: './src/content' }),
  schema: articleSchema,
});

const features = defineCollection({
  loader: glob({ pattern: '*/features/*.mdx', base: './src/content' }),
  schema: articleSchema,
});

const models = defineCollection({
  loader: glob({ pattern: '*/models/*.mdx', base: './src/content' }),
  schema: articleSchema,
});

export const collections = { guide, features, models };
