// `npm run demo`: the demo page, on the built library (dist/), cross-origin isolated so that
// the engine can use several threads.
import { defineConfig } from 'vite';

const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  root: decodeURIComponent(new URL('.', import.meta.url).pathname),
  server: { headers: isolation, allowedHosts: ['.trycloudflare.com'] },
  preview: { headers: isolation },
  worker: { format: 'es' },
});
