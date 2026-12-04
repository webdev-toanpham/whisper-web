// `npm run bench`: the bench page, cross-origin isolated (WebAssembly threads need it).
import { defineConfig } from 'vite';

const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  root: decodeURIComponent(new URL('.', import.meta.url).pathname),
  // A phone reaches it through a Cloudflare quick tunnel (HTTPS, which isolation needs).
  server: { headers: isolation, allowedHosts: ['.trycloudflare.com'] },
  preview: { headers: isolation },
});
