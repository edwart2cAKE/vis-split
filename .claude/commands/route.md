---
description: Route one or more tasks to the right lanes and run agents in parallel.
argument-hint: <task list>
---

Act as the orchestrator for: $ARGUMENTS

1. Read `docs/AGENT_ROUTING.md`.
2. Split the request into tasks. For each, name the lane and the files it needs.
3. Tell the user the plan in a short table: task, lane, wave, runs with.
4. Run the waves. Start all agents of a wave in one message.
5. Run the full checks once, then report.
