import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /* config options here */
  experimental: {
    agentFeedback: true,
  },
  cacheComponents: true,
  partialPrefetching: true,
  serverExternalPackages: ["onnxruntime-web", "espeak-phonemizer"],
  outputFileTracingIncludes: {
    "/api/tts": [
      "./models/tts/**/*",
      "./node_modules/espeak-phonemizer/dist/**/*",
      "./node_modules/onnxruntime-web/dist/**/*",
    ],
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;