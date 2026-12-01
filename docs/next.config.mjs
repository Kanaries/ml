import { createMDX } from 'fumadocs-mdx/next';

const withMDX = createMDX();

/** @type {import('next').NextConfig} */
const config = {
  reactStrictMode: true,
  transpilePackages: ['@kanaries/ml'],
  turbopack: {
    // @kanaries/ml supports Node worker threads and browser Web Workers from
    // one ESM entry. Browser bundles never execute the Node branch, but
    // Turbopack still resolves its static require unless it is aliased.
    resolveAlias: {
      worker_threads: './lib/empty-module.ts',
    },
  },
  webpack(config, { isServer }) {
    if (!isServer) {
      config.resolve.fallback = {
        ...config.resolve.fallback,
        worker_threads: false,
      };
    }
    return config;
  },
  async headers() {
    return [
      {
        source: '/docs/:path*.md',
        headers: [
          {
            key: 'Content-Type',
            value: 'text/markdown; charset=utf-8',
          },
          {
            key: 'X-Robots-Tag',
            value: 'noindex, follow',
          },
        ],
      },
      ...['/llms.txt', '/llm.txt', '/llms-full.txt', '/llms/:module.txt'].map((source) => ({
        source,
        headers: [
          {
            key: 'Content-Type',
            value: 'text/plain; charset=utf-8',
          },
          {
            key: 'X-Robots-Tag',
            value: 'noindex, follow',
          },
        ],
      })),
      {
        source: '/api/agent/catalog.json',
        headers: [
          {
            key: 'Content-Type',
            value: 'application/json; charset=utf-8',
          },
          {
            key: 'Access-Control-Allow-Origin',
            value: '*',
          },
          {
            key: 'X-Robots-Tag',
            value: 'noindex, follow',
          },
        ],
      },
    ];
  },
  async redirects() {
    return [
      {
        source: '/llm.txt',
        destination: '/llms.txt',
        permanent: true,
      },
      {
        source: '/docs/apis/linear/lasso',
        destination: '/docs/apis/linear/lassoRegression',
        permanent: true,
      },
      {
        source: '/docs/apis/linear/ridge',
        destination: '/docs/apis/linear/ridgeRegression',
        permanent: true,
      },
      {
        source: '/docs/apis/ensemble/adaboost',
        destination: '/docs/apis/ensemble/adaboostRegressor',
        permanent: true,
      },
    ];
  },
  images: {
    remotePatterns: [
      {
        protocol: 'https',
        hostname: 'img.shields.io',
      },
      {
        protocol: 'https',
        hostname: 'kanaries.net',
      },
      {
        protocol: 'https',
        hostname: '*.vercel.app',
      },
    ],
  },
};

export default withMDX(config);
