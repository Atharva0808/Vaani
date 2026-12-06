import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  ...(process.platform === "win32" ? { experimental: { cpus: 2 } } : {}),
};

export default nextConfig;
