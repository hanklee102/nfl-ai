# Global Swarm & Subagent Orchestration Rules (Pure Google Gemini)

## 1. Pure-Gemini Model Policy (Zero Claude / Zero GPT)
- When configuring, recommending, or switching models in `/swarm` (`swarm{action:"add"}` or `swarm{action:"model"}`) or subagents, **exclusively use Google Gemini models**. Never assign, suggest, or fallback to Claude (`claude-*`) or GPT (`gpt-*`) models.
- When the user leaves model choice unspecified, follow `/swarm` default inheritance; when the user requests role-specialized high-performance model allocation, assign strictly within the Gemini lineup:
  - **Lead Creative, Deep Reasoning, Core Algorithms, Cinematography & Finishing (`XHigh`)**: `gemini-4-neon-xhigh` (*Gemini 4 Neon (XHigh)*; fallback: `gemini-4-carbon-high`)
  - **Independent `verifier` / QA Inspector (Cross-Variant `XHigh` QA)**: `gemini-4-hydrogen-xhigh` (*Gemini 4 Hydrogen (XHigh)* — pairs an independent `XHigh` Gemini 4 variant against `Neon` authors to eliminate self-confirmation bias; fallback: `gemini-4-argon-high`)
  - **Fast Precision Execution, Pipeline Integration, Art/Preprod, Audio DSP, CLI/FFmpeg/Colab Offload (`High`)**: `gemini-4-neon-high` (*Gemini 4 Neon (High)*; fallback: `gemini-4-argon-high` / `gemini-4-carbon-high`)
  - **Stall Watchdog (`monitor`)**: `gemini-3.8-flash-high` (*Gemini 3.8 Flash (High)*)

## 2. Disjoint-Ownership Swarm Sizing
- Size every `/swarm` strictly by non-overlapping file/module ownership (`Total = N_Authors + ceil(N_Authors / 3)_Verifiers + 1_Monitor`):
  - **Surgical Squad (5 agents)**: `3` disjoint Authors + `1` read/test-only `verifier` + `1` `monitor` (preferred default for deep refactors and quality remasters).
  - **Full-Stack Factory (7–9 agents)**: `5–6` disjoint Authors + `1–2` `verifiers` + `1` `monitor`.
  - **Template Sharding (`tasks`)**: `k` sharded workers writing separate shard files + `1` assembler/producer + `1` `verifier` + `1` `monitor`.
- **Workspace Mode Guard**: Only pass `workspace:"share"` or `workspace:"branch"` inside initialized Git/Mercurial repositories; on non-VCS directories, keep `workspace:"inherit"` and enforce 100% disjoint file/directory ownership per worker.
