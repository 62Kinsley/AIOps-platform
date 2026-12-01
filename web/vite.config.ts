import { existsSync, realpathSync } from "node:fs";

import react from "@vitejs/plugin-react";
import { defineConfig, searchForWorkspaceRoot } from "vite";

// node_modules may be a link to a folder elsewhere (see the README's iCloud notes):
// let the dev server read the packages from where they really are.
const modules = existsSync("node_modules") ? [realpathSync("node_modules")] : [];

// `npm run dev` serves the front end on :5173 and passes /api on to `aiops-dashboard serve`.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/api": "http://127.0.0.1:8000" },
    fs: { allow: [searchForWorkspaceRoot(process.cwd()), ...modules] },
  },
});
