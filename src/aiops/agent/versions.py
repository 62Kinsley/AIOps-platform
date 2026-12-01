"""Agent versions: the prompt and tools of a git commit, run by the current harness.

An agent version is what the model sees: its prompt (``aiops/agent/prompt.py``)
and its tools (the Monitoring and Knowledge servers). ``--agent-version REF``
takes both from a commit of this repository, exported once into
``<data dir>/agent-versions/<commit>/src``, while the runner, the checks and the
scoring stay those of the running code. A run of an older version therefore
gets that version's prompt and tools hashes and can resume the runs made back
then. The versions of the README: v1 ``8e02e1e``, v3 ``985ffd5``, v4 ``f6685e2``.
"""

from __future__ import annotations

import importlib.util
import io
import shutil
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import aiops
from aiops.agent import prompt as current_prompt

# the source checkout this code runs from (src/aiops/agent/versions.py -> the repo)
SRC = Path(aiops.__file__).resolve().parents[1]
REPO = SRC.parent


@dataclass(frozen=True)
class AgentCode:
    """Where an agent version's code is: ``src`` (what the MCP servers run, and what the
    tools hash covers) and its prompt module."""

    src: Path
    prompt: ModuleType
    commit: str | None = None  # None: the running code


def current() -> AgentCode:
    return AgentCode(src=SRC, prompt=current_prompt)


def checkout(ref: str, cache: Path) -> AgentCode:
    """The agent version of commit ``ref``, exported into ``cache`` the first time."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=REPO,
                                capture_output=True, text=True, check=True).stdout.strip()
    except FileNotFoundError:
        raise ValueError("--agent-version needs git") from None
    except subprocess.CalledProcessError as error:
        raise ValueError(f"no commit {ref!r} in {REPO}: {error.stderr.strip()}") from None
    target = cache / commit[:12]
    if not (target / "src" / "aiops" / "agent" / "prompt.py").is_file():
        archive = subprocess.run(["git", "archive", "--format=tar", commit, "src"], cwd=REPO,
                                 capture_output=True, check=True).stdout
        partial = target.with_name(target.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(partial, filter="data")
        shutil.rmtree(target, ignore_errors=True)
        partial.rename(target)
    return AgentCode(src=target / "src", prompt=_load_prompt(target / "src", commit),
                     commit=commit)


def _load_prompt(src: Path, commit: str) -> ModuleType:
    """That version's prompt module, loaded under a name of its own."""
    path = src / "aiops" / "agent" / "prompt.py"
    spec = importlib.util.spec_from_file_location(f"aiops_agent_prompt_{commit[:12]}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
