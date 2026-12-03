import { useState } from "react";

// Who is acting: a name for ticket timelines. No accounts; the name is kept in this browser.
export const ACTOR = /^[\p{L}\p{N}_ .@-]{1,60}$/u;

export function useActor(): [string, (name: string) => void] {
  const [name, setName] = useState(() => {
    try {
      return localStorage.getItem("actor") ?? localStorage.getItem("annotator") ?? "";
    } catch {
      return "";
    }
  });
  function save(value: string) {
    setName(value);
    try {
      localStorage.setItem("actor", value);
    } catch {
      // private window: the name lasts for this page only
    }
  }
  return [name, save];
}
