// Builds dist/: index.js (the page side), worker.js (the engine) and helper.js (its threads,
// started by worker.js), as ES modules that a bundler (Vite, webpack…) or the browser itself
// can load. `npm run build` then emits the types.
import { rmSync } from 'node:fs';
import { rolldown } from 'rolldown';

const root = new URL('../', import.meta.url);
const at = (p) => decodeURIComponent(new URL(p, root).pathname);

rmSync(at('dist'), { recursive: true, force: true });

// In the sources the workers are .ts files (bundlers compile them); in dist, .js, at its root.
const starts = { '/src/index.ts': 'worker', '/src/worker.ts': 'helper' };
const bundle = await rolldown({
  cwd: at('.'),
  input: { index: at('src/index.ts'), worker: at('src/worker.ts'), helper: at('src/helper.ts') },
  plugins: [
    {
      name: 'worker-url',
      transform(code, id) {
        const file = Object.keys(starts).find((f) => id.endsWith(f));
        if (!file) return null;
        const from = `new URL('./${starts[file]}.ts', import.meta.url)`;
        if (!code.includes(from)) throw new Error(`build: ${from} not found in ${file}`);
        return code.replace(from, `new URL('./${starts[file]}.js', import.meta.url)`);
      },
    },
  ],
});
await bundle.write({ dir: at('dist'), format: 'esm', entryFileNames: '[name].js', chunkFileNames: 'chunks/[name]-[hash].js' });
await bundle.close();
console.log('built dist/');
