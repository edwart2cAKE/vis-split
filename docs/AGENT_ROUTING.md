# Agent routing

The orchestrator (the main session) uses the file to pick a lane for each task and to run agents in parallel. The agent roles are in `.claude/agents/`. The step lists are in `.claude/commands/`.

## Fast path

The orchestrator does small work itself, without agents, e.g., a typo, a config value, or a one-file fix with an obvious cause. Starting an agent costs more time than the work.

## 1. Pick the lane

| The task is about | Lane | Files it owns | Tests it owns (`tests/test_*.py`) | Workflow |
|---|---|---|---|---|
| Frames, ffmpeg, SRT/UDP, recording | capture | `capture/`, `record/` | `capture`, `record_naming` | `/capture` |
| Color match, ROI, debounce, splits firing wrongly | detection | `detection/color_detector.py` | `color_detector` | `/detector` |
| LiveSplit commands, following the timer | livesplit | `livesplit/client.py`, `follow.py`, `sync.py` | `livesplit`, `follow*`, `undo_watch` | `/feature` or `/bug` |
| Screen reading, undo after death | ocr | `detection/{element_reader,evidence,ocr_detector,undo_judge}.py`, `livesplit/undo_exec.py` | `ocr*`, `element_reader`, `evidence`, `undo*` except `undo_watch` | `/feature` or `/bug` |
| Overlay, GUI | ui | `gui/`, `diagnostics/` | `overlay` | `/feature` or `/bug` |
| Slow frames, delay | performance | read-only until a design exists | | `/performance` |
| README, `docs/` | docs | `*.md` | | see *Docs tasks* |

Paths are under `src/autosplitter/`.

Some files are **shared** by many lanes: `main.py`, `config.py`, `detection/state_machine.py` (tests: `config`, `state_machine`), and `AGENTS.md`. Only one agent may edit a shared file at a time.

## 2. Run in waves

Agents in the same wave start together, in one message. A wave starts after the previous one reports.

| Wave | Agents | Notes |
|---|---|---|
| 1. Understand | `explorer` (one per lane touched), `researcher`, `performance-engineer` (baseline) | All read-only. Start only the ones with a real question |
| 2. Design | one `architect` | Returns the interface between lanes and the owner of each file. The orchestrator approves |
| 3. Build | `implementer` (one per lane), `test-engineer` | The test engineer writes tests from the design, in new test files |
| 4. Check | `test-engineer` (attack), `reviewer`, `integration-validator`, `performance-engineer` | None edits production code. Skip the ones which don't apply |
| 5. Fix | the same `implementer` | Then repeat wave 4 for the changed files |

Two implementers run together only if:

- their files don't overlap, and neither needs a shared file, and
- the design fixes the interface between them.

If either condition fails, run them one after another. Use a git worktree only if the user asks for one.

## 3. Brief each agent

An agent starts with no memory of the conversation. Give it:

- the goal and how to know it is done
- the files it may edit, and the files it must not
- the design or facts it depends on
- what to report: files changed, commands run with results, and open problems

## 4. Share one working tree safely

- Don't run `uv sync`, `git stash`, `git checkout`, or `git reset` while other agents run.
- Only one agent at a time may use port 9733 (video) or 16834 (LiveSplit).
- Only the orchestrator runs a command which sends to a real LiveSplit, and only if the user asked.
- Don't revert changes you didn't make. The user may be editing too.
- Agents run only their lane's tests. The orchestrator runs the full checks once, after wave 4:

```bash
uv run pytest -v
uvx ruff check .
uv run basedpyright src tests
uv run python -m autosplitter.main --check
```

## Docs tasks

1. Start one `explorer` per topic (setup, capture, LiveSplit, OCR). Each compares the docs with the code, which is the authority.
2. The orchestrator writes, so terms and style stay the same.
3. Start two agents together: a `reviewer` for facts, and a second agent which reads as a new user.

## Many independent tasks

Sort the tasks by lane. Tasks in different lanes run together. Tasks in the same lane, or needing a shared file, queue.
