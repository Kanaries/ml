// Lists the API pages without a live demo. `--check` fails if there is one.
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const docs = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const root = path.join(docs, 'content/docs/apis');
// Other components, such as callouts, and tags in code samples are not demos.
const playgrounds = [...(await fs.readFile(path.join(docs, 'components/demo/lazyPlaygrounds.tsx'), 'utf8')).matchAll(/^export const (\w+)/gm)].map(match => match[1]);
const liveDemo = new RegExp(`^<(?:AlgorithmDemo|EMeansPlayground|${playgrounds.join('|')})\\b`, 'm');
const withoutCode = text => text.replace(/^```[\s\S]*?^```/gm, '');

const pages = (await fs.readdir(root, { recursive: true })).filter(file => file.endsWith('.mdx')).sort();
const missing = [];
for (const page of pages) {
  if (!liveDemo.test(withoutCode(await fs.readFile(path.join(root, page), 'utf8')))) missing.push(page.replace(/\.mdx$/, ''));
}

console.log(`${pages.length - missing.length} of ${pages.length} API pages have a live demo.`);
for (const page of missing) console.log(`  missing: ${page}`);
if (process.argv.includes('--check') && missing.length) process.exitCode = 1;
