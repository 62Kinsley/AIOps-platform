// What the server allows. A demo (aiops-dashboard serve --demo) is read-only: the pages
// hide what would change anything, and the server refuses it anyway.

import { createContext, useContext } from "react";

export interface ServerConfig {
  demo: boolean;
}

export const ConfigContext = createContext<ServerConfig>({ demo: false });

export function useConfig(): ServerConfig {
  return useContext(ConfigContext);
}
