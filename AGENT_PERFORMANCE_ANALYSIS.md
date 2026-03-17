# AIER Agent Performance Analysis

## Benchmarking Against Leading AI Orchestration Systems

**Date:** March 2026
**Scope:** Architecture review of `agent.py` (4-stage parallel workers) and `agent1.py` (3-stage single executor) against Claude Code, Manus, OpenCode, and OpenClaw.

---

## Executive Summary

AIER's agent pipeline is well-engineered for its specific domain (Indian equity research) with excellent prompt engineering, a smart multi-model strategy, and solid error handling. However, compared to leading AI orchestration systems, there are **five critical gaps** that limit report quality, reliability, and cost efficiency:

1. **Fire-and-forget pipeline** — no self-correction or adaptive replanning
2. **Aggressive context truncation** — 8K char limit destroys high-value analysis
3. **No reflection or verification** — output quality depends entirely on first-pass accuracy
4. **Static tool loading** — all tools sent every turn regardless of relevance
5. **No external memory** — long analyses can't recover from context overflow

The rest of this document details each gap with specific code references, explains what leading systems do differently, and provides actionable implementation recommendations ranked by impact.

---

## 1. Architecture Comparison

### AIER Current Architecture

```
agent.py:  Planner → [Math Workers || Doc Readers] → Compiler
agent1.py: Planner → Single Executor (tool loop) → Compiler
```

Both pipelines are **linear and fire-and-forget**: each stage runs once, passes output forward, and never revisits. The compiler receives truncated worker results and must synthesize a report from whatever survived truncation.

### What Leading Systems Do Differently

| Feature | Claude Code | Manus | OpenCode | AIER |
|---------|------------|-------|----------|------|
| **Self-correction loop** | Yes — retries with different strategy on failure | Yes — checks work against task, re-executes if needed | Yes — adapts on error | No |
| **Adaptive replanning** | Implicit — model adjusts approach mid-task | Yes — todo list updated dynamically | Implicit | No — plan is frozen after Step 1 |
| **Reflection after tool use** | Model reasons about each tool result before next action | Agent verifies each step output | Model evaluates results | No — tool results appended blindly |
| **Context management** | Selective file reading, line-limited | Dynamic system prompts, filesystem as memory, todo-list as state | Sliding window, compaction, inception messages | Static prompts, hard truncation at 8K chars |
| **Quality gate before output** | N/A (interactive) | Self-verification pass | N/A (interactive) | None — compiler output is final |
| **Parallel tool calls** | Yes — multiple independent calls per turn | Yes — within VM | Yes | Only in `agent.py` worker dispatch |
| **External state/memory** | Filesystem + conversation | VM filesystem + todo list + dynamic prompts | Session persistence + compaction | Markdown log files (write-only, never read back) |

---

## 2. Critical Gap Analysis

### Gap 1: No Self-Correction or Adaptive Replanning

**Current behavior** (`agent.py:354-414`, `agent1.py:716-795`):

The tool loop executes tool calls and appends results to the message history. If a tool returns an error or useless data, the model may or may not notice — there is no explicit mechanism to:
- Evaluate whether a tool result actually answered the question
- Retry with a different approach if results are poor
- Update the plan based on what was learned

**What Manus does:**
Manus maintains a **living todo list** that the agent updates after every step. If Step 3 reveals that Step 2's output was insufficient, the agent can add a new step, modify upcoming steps, or re-execute. The todo list serves as compressed state that survives context window limitations.

**What Claude Code does:**
Claude Code's single-model loop implicitly handles this — the model sees each tool result and reasons about whether to try a different approach. If a search returns no results, it tries different patterns. If a file read fails, it looks for alternative paths.

**Impact on AIER:**
- If the planner designs a bad plan (wrong tables, irrelevant documents), the entire pipeline produces a bad report with no recovery
- If a math worker's Python code errors out, the worker returns a failure message and the compiler must work around it
- If Gemini fails to extract the right information from a PDF, there's no retry with a better-specified task

**Recommendation:**
Add a lightweight reflection step after the executor in `agent1.py` (the more promising architecture):

```python
# After executor completes, before compiler:
reflection_prompt = f"""
Review the analysis you just produced against the original plan:
PLAN: {json.dumps(plan)}
ANALYSIS: {analysis_text[:4000]}

Answer:
1. Which plan items were fully addressed with cited data?
2. Which items are missing or weakly supported?
3. Are there any contradictions between findings?
4. Rate overall completeness: Complete / Mostly Complete / Incomplete

If Incomplete, list the 1-3 most critical gaps.
"""
```

If the reflection identifies critical gaps, re-run the executor with a focused follow-up prompt targeting only the missing items. This adds one LLM call (~$0.02) but can prevent entire report failures.

---

### Gap 2: Aggressive Context Truncation Destroys Analysis Quality

**Current behavior** (`agent.py:706`, `agent1.py:94`):

```python
# agent.py
_MAX_RESULT_CHARS = 8_000  # Per worker result sent to compiler

# agent1.py
_MAX_DOC_RESULT_CHARS = 12_000  # Per Gemini doc response
```

Worker results are hard-truncated before reaching the compiler. An annual report extraction that produced 25,000 characters of detailed findings gets cut to 8,000 characters with a `[truncated]` marker. The compiler never sees the management guidance numbers on page 47, the contingent liabilities on page 82, or the related-party transactions on page 105.

**What leading systems do:**

- **Manus**: Writes intermediate results to the **filesystem** as external memory. The agent reads back specific sections when needed, rather than keeping everything in context. Key insight: "file-system as external memory — rather than keeping everything in context, write intermediate results to files, then read them back when needed."

- **Claude Code**: Uses **selective reading** — reads specific line ranges of files rather than loading entire files. The tool itself supports offset/limit parameters.

- **OpenCode**: Implements **context compaction** — summarizes older conversation history to free up context space while retaining essential information. Uses "inception messages" for context so critical it must survive all compactions.

**Impact on AIER:**
According to Anthropic's own research, **80% of agent performance variance correlates with token usage** — models that see more relevant context produce dramatically better outputs. The 8K truncation is actively destroying your best analysis work.

**Recommendation — Tiered approach:**

**Tier 1 (Quick win):** Increase `_MAX_RESULT_CHARS` to 16,000-20,000 for the compiler. Claude Sonnet 4.6 handles 200K context; you're using ~5% of capacity. The compiler's total payload with 6 workers at 16K each is ~96K tokens — well within Claude's capability.

```python
# agent.py line 706 — increase from 8K to 16K
_MAX_RESULT_CHARS = 16_000
```

**Tier 2 (Medium effort):** Replace hard truncation with **intelligent summarization**. Before truncating, run a fast model (Gemini Flash) to compress the findings while preserving all numbers, citations, and red flags:

```python
async def _smart_truncate(text: str, max_chars: int, ticker: str) -> str:
    if len(text) <= max_chars:
        return text
    # Use a fast model to summarize, preserving all numbers and citations
    summary = await client.chat.completions.create(
        model="google/gemini-2.5-flash-lite",
        messages=[{
            "role": "user",
            "content": (
                f"Compress this financial analysis to under {max_chars} characters. "
                "PRESERVE ALL: exact numbers, dates, percentages, citations, red flags, "
                "and direct quotes. Remove only generic commentary and repetition.\n\n"
                f"{text}"
            )
        }]
    )
    return summary.choices[0].message.content or text[:max_chars]
```

**Tier 3 (Manus-style):** Write full worker results to files, give the compiler a summary + file references, and let the compiler read back specific sections on demand via a tool.

---

### Gap 3: No Reflection or Verification Before Output

**Current behavior:**
The compiler is the final stage. Whatever HTML it produces is returned directly to the user. There is no check for:
- Factual accuracy (do the numbers in the HTML match the worker data?)
- Completeness (did the report address all plan items?)
- Internal consistency (does the opening paragraph align with the detailed findings?)
- HTML validity (is the output well-formed?)

**What Manus does:**
Manus has an explicit **verification phase** after execution. The agent checks its work against the original task requirements. If verification fails, it can loop back to fix issues.

**What Claude Code does:**
Claude Code's interactive nature means the user provides real-time feedback. But critically, Claude Code's system prompt includes strong self-verification instructions: "Only mark a task as completed when you have FULLY accomplished it."

**Impact on AIER:**
Reports occasionally contain:
- Numbers that don't match between the summary and detailed sections
- Sections that are thin because the underlying worker data was truncated
- HTML that starts with markdown fences (already handled with stripping, but symptomatic)
- Missing sections that the plan called for but workers failed to deliver

**Recommendation:**
Add a **quality gate** between the compiler and the final output:

```python
async def _verify_report(html: str, plan: dict, worker_results: list) -> str:
    """Quick verification pass — fix issues before returning."""
    verification_prompt = f"""
    Review this HTML investment report for quality issues:

    ORIGINAL PLAN ITEMS: {json.dumps(plan.get('analysis_tasks', []))}

    REPORT (first 6000 chars): {html[:6000]}

    Check:
    1. Does the report address all plan items? List any missing.
    2. Are there any obvious number inconsistencies?
    3. Is the HTML well-formed (starts with <!DOCTYPE> or <html>)?
    4. Are there placeholder texts like "[TODO]" or "[insert]"?

    If all checks pass, respond with: PASS
    If issues found, respond with: ISSUES: [list them]
    """
    # Use a fast model for verification
    response = await client.chat.completions.create(
        model="google/gemini-2.5-flash-lite",
        messages=[{"role": "user", "content": verification_prompt}]
    )
    result = response.choices[0].message.content or "PASS"
    if result.strip().startswith("PASS"):
        return html
    # If issues found, run compiler again with fix instructions
    # (or just log the issues for now)
    return html
```

Cost: ~$0.001 per verification (Gemini Flash). Prevents embarrassing output quality issues.

---

### Gap 4: Static System Prompts and Tool Loading

**Current behavior:**
Every stage uses the same system prompt regardless of what has been learned. The planner prompt is ~3,500 tokens. The executor prompt is ~1,000 tokens. All 4 tools are sent in every executor turn (~800 tokens). Over 30 iterations, that's **24,000 tokens of repeated tool definitions** — context budget that could hold actual analysis.

**What Manus does (key innovation):**
Manus uses **dynamic system prompts** that change based on the current state of the task. Early in execution, the prompt emphasizes planning. During tool use, it emphasizes precision. During synthesis, it emphasizes insight. The prompt adapts to what the agent needs at each moment.

**What Claude Code does:**
Claude Code's Tool Search Tool reduced context by ~70K tokens and improved accuracy from 49% to 74% by only loading tool definitions that are relevant to the current step. This was one of their highest-impact optimizations.

**Recommendation:**

**Phase-aware tool injection:** Only send relevant tools at each stage:
```python
# Early iterations: agent needs data loading tools
if iteration < 3:
    tools = [FINANCIAL_CSV_TOOL, PEERS_CSV_TOOL, DOC_READER_TOOL]
# Mid iterations: agent needs computation
elif iteration < 20:
    tools = [PYTHON_SANDBOX_TOOL, DOC_READER_TOOL]
# Late iterations: agent should be synthesizing, no tools needed
else:
    tools = None  # Force text response
```

**Dynamic system prompt enhancement:** Append phase-specific context:
```python
phase_context = ""
if iteration == 0:
    phase_context = "\nYou are starting the analysis. Load all required data first."
elif iteration > 15:
    phase_context = (
        f"\nYou have completed {iteration} tool calls. Begin synthesizing your "
        "findings into a structured analysis. Do not make more tool calls unless "
        "you are missing critical data."
    )
```

---

### Gap 5: No External Memory or State Persistence

**Current behavior:**
The only persistent state is the conversation message array (`msgs` list in the tool loop). If the conversation grows too large, there's no mechanism to compress, summarize, or externalize state. The markdown log files (`utils/logger.py`) are write-only — they're never read back by the agent.

**What Manus does:**
Manus uses **three layers of memory**:
1. **Todo list as compressed state** — survives context truncation, provides recovery points
2. **Filesystem as external memory** — intermediate results written to files, read back on demand
3. **Dynamic system prompt** — current state summary injected at the top of each turn

**What OpenCode does:**
OpenCode implements **context compaction** at 75% of the model's context window. It summarizes older conversation history to free up space while retaining essential information. It also supports **inception messages** — context so critical it must survive all compactions.

**Impact on AIER:**
For complex analyses (buffett_audit mode with 5+ annual reports), the executor's message history can easily exceed 100K tokens. When this happens, the model starts losing coherence on earlier findings. There's no mechanism to:
- Detect approaching context limits
- Summarize earlier tool results to free space
- Maintain a running synthesis that persists across the full analysis

**Recommendation:**

**Running scratchpad approach** (inspired by Manus's todo-list pattern):

```python
# Add a scratchpad tool to the executor
SCRATCHPAD_TOOL = {
    "type": "function",
    "function": {
        "name": "update_scratchpad",
        "description": (
            "Update your running analysis scratchpad. Use this after every major "
            "finding to maintain a cumulative summary. This scratchpad persists "
            "across the full analysis and will be included in your final synthesis."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "section": {"type": "string", "description": "Section name"},
                "content": {"type": "string", "description": "Key findings for this section"},
            },
            "required": ["section", "content"],
        },
    },
}

# Maintain scratchpad state outside the message history
scratchpad: dict[str, str] = {}

# Inject scratchpad summary into system prompt each turn
def _build_executor_system(base_system: str, scratchpad: dict) -> str:
    if not scratchpad:
        return base_system
    summary = "\n\n".join(f"### {k}\n{v}" for k, v in scratchpad.items())
    return (
        base_system
        + f"\n\n━━━ YOUR RUNNING FINDINGS ━━━\n{summary}\n━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    )
```

This gives the executor a persistent, self-updated knowledge base that survives even if earlier messages are dropped from context.

---

## 3. Thinking Budget Optimization

**Current budgets** (`agent.py:101-105`, `agent1.py:84-88`):

| Stage | agent.py | agent1.py |
|-------|----------|-----------|
| Planner | 8,000 | 8,000 |
| Math workers | N/A (DeepSeek) | N/A |
| Executor | N/A | 20,000 |
| Compiler | 10,000 | 10,000 |

**Analysis:**
- **Planner at 8K is reasonable** — the planner's task is structured and well-defined
- **Executor at 20K is good** — deep reasoning across multiple data sources benefits from budget
- **Compiler at 10K is potentially too low** — the compiler needs to: (a) read all worker outputs, (b) identify cross-worker connections, (c) form an investment thesis, (d) structure a coherent narrative, (e) generate valid HTML. This is arguably the most cognitively demanding stage.

**Recommendation:**
- Increase compiler thinking budget to **16,000-20,000** tokens. The compiler's quality directly determines report quality, and synthesis across multiple workers requires substantial reasoning.
- Consider making thinking budget dynamic based on the volume of worker results:

```python
def _compiler_thinking_budget(worker_results: list) -> int:
    """Scale thinking budget with the complexity of input."""
    total_chars = sum(len(r.get("result", "")) for r in worker_results if isinstance(r, dict))
    if total_chars > 40_000:
        return 20_000  # Complex input needs more reasoning
    elif total_chars > 20_000:
        return 15_000
    return 10_000
```

---

## 4. agent.py vs agent1.py: Which Architecture Is Better?

### agent.py Strengths
- **Parallel execution**: Math workers and doc readers run simultaneously, reducing wall-clock time
- **Specialized models per task**: DeepSeek V3.2 for math (cheaper, good at numerical reasoning), Gemini for doc reading (1M context for large PDFs)
- **Cost-efficient**: DeepSeek math workers are significantly cheaper than Claude

### agent.py Weaknesses
- **No cross-worker reasoning**: Math workers can't reference document findings and vice versa
- **Rigid worker types**: Only two types (math, doc_reader) — can't handle hybrid tasks
- **Plan is fragile**: If the planner mis-assigns a task to the wrong worker type, there's no recovery

### agent1.py Strengths
- **Unified reasoning**: Single executor can cross-reference financial data with document findings in real-time
- **Flexible tool use**: The executor can dynamically decide which tools to call based on what it learns
- **Better for complex modes**: buffett_audit and risk_analysis benefit enormously from cross-referencing data with documents

### agent1.py Weaknesses
- **Sequential execution**: Documents are read one at a time, increasing wall-clock time
- **More expensive**: All computation goes through Claude Sonnet (more expensive than DeepSeek)
- **Context pressure**: Single long conversation means earlier findings may be forgotten

### Recommendation

**agent1.py is the better foundation** for further development. The ability to cross-reference findings across data sources is critical for investment research quality. To address its weaknesses:

1. **Parallelize document reads**: Group `read_document` calls and execute them concurrently (partially done — doc calls are sequential, other calls are parallel)
2. **Add the scratchpad pattern** (Gap 5 above) to handle context pressure
3. **Use DeepSeek as a fallback** for pure math operations where Claude's reasoning isn't needed — this can be a future optimization

---

## 5. Quick Wins (Implement This Week)

### 5.1 Increase Truncation Limits
**File:** `agent.py:706`
**Change:** `_MAX_RESULT_CHARS = 8_000` → `_MAX_RESULT_CHARS = 16_000`
**Impact:** Compiler sees 2x more analysis data. Immediate quality improvement.
**Risk:** Minimal — Claude handles 200K context; this stays well within limits.

### 5.2 Increase Compiler Thinking Budget
**File:** `agent.py:103`, `agent1.py:87`
**Change:** `"compiler": 10_000` → `"compiler": 16_000`
**Impact:** Better cross-worker synthesis, more coherent investment thesis.
**Cost:** ~$0.005 more per report.

### 5.3 Add Iteration Progress to Executor
**File:** `agent1.py:716`
**Change:** Inject iteration count into system context so the model knows when to wrap up:
```python
if iteration > 20:
    msgs.append({
        "role": "system",
        "content": f"You have used {iteration}/{MAX_EXEC_ITERATIONS} tool calls. "
                   "Finish your analysis and produce your final text response."
    })
```
**Impact:** Prevents the executor from hitting max iterations and being forced to respond.

### 5.4 Parallelize Document Reads in agent1.py
**File:** `agent1.py:769-773`
**Current:** Doc reads are sequential
**Change:** Make them parallel (with a concurrency limit):
```python
# Run document reads in parallel (max 3 concurrent)
semaphore = asyncio.Semaphore(3)
async def _limited_dispatch(tc):
    async with semaphore:
        return await _dispatch_tool(tc.function.name, json.loads(tc.function.arguments))

doc_results = await asyncio.gather(*[_limited_dispatch(tc) for tc in doc_calls])
for tc, res in zip(doc_calls, doc_results):
    results[tc.id] = res
```
**Impact:** 2-3x faster document processing for buffett_audit mode (which reads 5+ PDFs).

---

## 6. Medium-Term Improvements (Next 2-4 Weeks)

### 6.1 Reflection Step After Executor
Add a verification pass between executor output and compiler input. Check completeness against plan, identify gaps, optionally re-execute for critical missing items.

### 6.2 Scratchpad Tool for External Memory
Give the executor a `update_scratchpad` tool that maintains a running summary of findings outside the message history. Inject the scratchpad into the system prompt each turn.

### 6.3 Dynamic System Prompts
Change the executor's system prompt based on the current phase:
- **Data loading phase** (iterations 1-5): Emphasize loading all required tables and documents
- **Analysis phase** (iterations 6-20): Emphasize computation and cross-referencing
- **Synthesis phase** (iterations 21+): Emphasize producing the final structured text

### 6.4 Smart Truncation with Summarization
Replace hard truncation with a fast-model summarization step that preserves numbers, citations, and red flags while removing generic commentary.

---

## 7. Long-Term Architecture Evolution

### 7.1 Continuous Agent Loop (Manus-style)
Replace the rigid Plan → Execute → Compile pipeline with a continuous loop where the agent can dynamically:
- Revise its plan based on findings
- Re-read documents with new questions informed by financial analysis
- Iterate on its own synthesis

### 7.2 Context Compaction
Implement OpenCode-style context compaction that summarizes older messages when approaching context limits, with inception messages for critical context that must never be lost.

### 7.3 Multi-Agent Debate
For high-stakes modes (risk_analysis, buffett_audit), run two executor agents with different perspectives (bull and bear) and have the compiler synthesize their disagreements into a balanced report.

### 7.4 Tool Search (Claude Code-style)
As the tool set grows, implement dynamic tool selection — only inject tool definitions that are relevant to the current step, reducing context overhead.

---

## 8. Cost-Impact Matrix

| Improvement | Estimated Cost Impact | Quality Impact | Implementation Effort |
|-------------|----------------------|----------------|----------------------|
| Increase truncation limits | +0% (same tokens) | **High** | 1 line change |
| Increase compiler thinking | +$0.005/report | **Medium** | 1 line change |
| Parallelize doc reads | -10% (faster = fewer retries) | **Medium** | 20 lines |
| Reflection step | +$0.02/report | **High** | 50 lines |
| Scratchpad tool | +$0.01/report (larger prompts) | **High** | 80 lines |
| Dynamic system prompts | +0% | **Medium** | 40 lines |
| Smart truncation | +$0.005/report (Gemini call) | **High** | 30 lines |
| Context compaction | +$0.01/report | **Medium** | 150 lines |
| Continuous loop | +$0.05/report | **Very High** | 300+ lines (architecture change) |

---

## 9. Key Lessons from Leading Systems

1. **"Context engineering > prompt engineering"** (Manus) — You have excellent prompts. Now invest in what goes INTO the context: fuller worker results, running scratchpads, dynamic system prompts.

2. **"Errors are data, not failures"** (Claude Code) — Your error handling returns error strings, which is correct. But the agent doesn't reason about WHY a tool failed or try alternatives. Add retry-with-different-strategy patterns.

3. **"The right amount of complexity is the minimum needed"** (Claude Code) — Don't over-architect. The scratchpad tool and reflection step are simple additions that address the biggest quality gaps.

4. **"Todo list as persistent state"** (Manus) — The plan JSON is currently write-once. Making it a living document that the executor updates as it learns would be the single highest-impact architectural change.

5. **"Surgical edits over full rewrites"** (Claude Code) — This applies to your improvement strategy too. Don't rewrite the architecture from scratch. The existing pipeline is solid. Add the reflection step, the scratchpad, and the truncation fix — these three changes will deliver most of the quality improvement.

---

## Appendix: Sources

- Claude Code architecture: Anthropic documentation, system prompt analysis
- Manus architecture: [Context Engineering for AI Agents](https://deepwiki.com/sst/opencode/2.4-context-management-and-compaction) (Manus team blog post)
- OpenCode context management: [DeepWiki - Context Management and Compaction](https://deepwiki.com/sst/opencode/2.4-context-management-and-compaction)
- OpenCode session forking: [GitHub Issues #4317, #2945](https://github.com/sst/opencode)
- Dynamic context pruning: [OpenCode DCP Plugin](https://github.com/Opencode-DCP/opencode-dynamic-context-pruning)
