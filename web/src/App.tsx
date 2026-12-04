import { useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";

import { api } from "./api";
import { ConfigContext } from "./config";

import { CaseReplay } from "./pages/CaseReplay";
import { Cases } from "./pages/Cases";
import { Chat } from "./pages/Chat";
import { Live } from "./pages/Live";
import { Annotate } from "./pages/Annotate";
import { Overview } from "./pages/Overview";
import { TicketDetail } from "./pages/TicketDetail";
import { Tickets } from "./pages/Tickets";
import { useApi } from "./useApi";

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

function OffInDemo({ what }: { what: string }) {
  return <div className="card empty">{what} is off in this read-only demo.</div>;
}

export function App() {
  const [theme, setTheme] = useTheme();
  const config = useApi(() => api.config(), "config");
  const demo = config.data?.demo ?? false;
  return (
    <ConfigContext.Provider value={{ demo }}>
      <header className="topbar">
        <span className="brand">AIOps RCA</span>
        <nav className="nav">
          <NavLink to="/" end>
            Overview
          </NavLink>
          <NavLink to="/cases">Cases</NavLink>
          {!demo && <NavLink to="/chat">Chat</NavLink>}
          {!demo && <NavLink to="/live">Live run</NavLink>}
          <NavLink to="/tickets">Tickets</NavLink>
          {!demo && <NavLink to="/annotate">Annotate</NavLink>}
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
      {demo && (
        <div className="demo-banner" role="note">
          <strong>Read-only demo.</strong> Compare the runs, replay how the agent investigated
          each case, and read the tickets. Running the agent live, annotating, and changing
          tickets are off here.
        </div>
      )}
      <main>
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/cases" element={<Cases />} />
          <Route path="/cases/:caseId" element={<CaseReplay />} />
          <Route path="/chat" element={demo ? <OffInDemo what="Chatting with the agent" /> : <Chat />} />
          <Route path="/live" element={demo ? <OffInDemo what="Running the agent live" /> : <Live />} />
          <Route path="/tickets" element={<Tickets />} />
          <Route path="/tickets/:id" element={<TicketDetail />} />
          <Route path="/annotate" element={demo ? <OffInDemo what="Annotating" /> : <Annotate />} />
          <Route path="/annotate/:n" element={demo ? <OffInDemo what="Annotating" /> : <Annotate />} />
          <Route path="*" element={<div className="card empty">No such page.</div>} />
        </Routes>
      </main>
    </ConfigContext.Provider>
  );
}
