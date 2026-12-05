// `npm run bench`: the bench pages, cross-origin isolated (WebAssembly threads need it).
//
// The pages also POST each result to /__results, which this server appends to
// bench/results.jsonl (not committed): results from a phone arrive without copying.
import { appendFileSync } from 'node:fs';
import { defineConfig } from 'vite';

const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

const results = {
  name: 'bench-results',
  configureServer(server) {
    const file = new URL('./results.jsonl', import.meta.url);
    server.middlewares.use('/__results', (req, res) => {
      if (req.method !== 'POST') {
        res.statusCode = 405;
        return res.end();
      }
      let body = '';
      req.setEncoding('utf8');
      req.on('data', (chunk) => {
        body += chunk;
        if (body.length > 1e6) req.destroy();
      });
      req.on('end', () => {
        try {
          appendFileSync(file, JSON.stringify({ at: new Date().toISOString(), ...JSON.parse(body) }) + '\n');
          res.end('ok');
        } catch {
          res.statusCode = 400;
          res.end();
        }
      });
    });
  },
};

export default defineConfig({
  root: decodeURIComponent(new URL('.', import.meta.url).pathname),
  plugins: [results],
  // A phone reaches it through a Cloudflare quick tunnel (HTTPS, which isolation needs).
  server: { headers: isolation, allowedHosts: ['.trycloudflare.com'] },
  preview: { headers: isolation },
});
