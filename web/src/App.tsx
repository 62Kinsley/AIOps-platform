import { useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";

import { CaseReplay } from "./pages/CaseReplay";
import { Cases } from "./pages/Cases";
import { Live } from "./pages/Live";
import { Annotate } from "./pages/Annotate";
import { Overview } from "./pages/Overview";
import { TicketDetail } from "./pages/TicketDetail";
import { Tickets } from "./pages/Tickets";

type Theme = "system" | "light" | "dark";

function useTheme(): [Theme, (theme: Theme) => void] {
  const [theme, setTheme] = useState<Theme>(() => {
    try {
      return (localStorage.getItem("theme") as Theme) || "system";
    } catch {
      return "system";
    }
  });
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("theme", theme);
    } catch {
      // private window: the choice lasts for this page only
    }
  }, [theme]);
  return [theme, setTheme];
}

export function App() {
  const [theme, setTheme] = useTheme();
  return (
    <>
      <header className="topbar">
        <span className="brand">AIOps RCA</span>
        <nav className="nav">
          <NavLink to="/" end>
            Overview
          </NavLink>
          <NavLink to="/cases">Cases</NavLink>
          <NavLink to="/live">Live run</NavLink>
          <NavLink to="/tickets">Tickets</NavLink>
          <NavLink to="/annotate">Annotate</NavLink>
        </nav>
        <label className="field">
          <span className="note">Theme</span>
          <select value={theme} onChange={(e) => setTheme(e.target.value as Theme)}>
            <option value="system">System</option>
            <option value="light">Light</option>
            <option value="dark">Dark</option>
          </select>
        </label>
      </header>
      <main>
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/cases" element={<Cases />} />
          <Route path="/cases/:caseId" element={<CaseReplay />} />
          <Route path="/live" element={<Live />} />
          <Route path="/tickets" element={<Tickets />} />
          <Route path="/tickets/:id" element={<TicketDetail />} />
          <Route path="/annotate" element={<Annotate />} />
          <Route path="/annotate/:n" element={<Annotate />} />
          <Route path="*" element={<div className="card empty">No such page.</div>} />
        </Routes>
      </main>
    </>
  );
}
