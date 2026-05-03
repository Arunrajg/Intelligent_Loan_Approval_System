# Intelligent Loan Approval System — Evaluator Q&A Preparation

**Perspective:** Internal Technical Evaluator (Python, GenAI, LangChain, LangGraph, MCP, RAG, Claude)
**Format:** One-on-one live code walkthrough

> Questions marked with ⚠️ are the hardest — prepare these answers most carefully.

---

## Table of Contents

1. [Round 1 — Agentic AI Fundamentals](#round-1--agentic-ai-fundamentals)
2. [Round 2 — LangGraph](#round-2--langgraph)
3. [Round 3 — MCP (Model Context Protocol)](#round-3--mcp-model-context-protocol)
4. [Round 4 — Claude & Anthropic API](#round-4--claude--anthropic-api)
5. [Round 5 — Decision Logic & Explainability](#round-5--decision-logic--explainability)
6. [Round 6 — Design Trade-offs & Production Readiness](#round-6--design-trade-offs--production-readiness)
7. [The Hardest Question](#the-hardest-question)

---

## Round 1 — Agentic AI Fundamentals

---

### Q1. What makes this system "agentic"? Couldn't you just call four functions in sequence?

**What is being tested:** Whether you understand the distinction between an orchestrated pipeline and a true agentic system.

**Expected answer:**

An agentic system is one where the LLM decides what to do next — not the programmer. In a plain function chain, the sequence is hardcoded in code. Here, Claude reads tool descriptions and decides which tools to call, in what order, and when it has enough information to stop. The agent loop — **think → act → observe → repeat** — is the key distinction. Claude is the decision-maker; it is not a passive text generator being fed pre-determined inputs.

In a hardcoded pipeline:
- The programmer decides: "call tool A, then B, then C"
- The LLM only generates the final text

In this agentic system:
- Claude decides: "I need income stability first, then employment risk, then credit history"
- Claude may call tools in a different order depending on intermediate results
- Claude determines when it has sufficient information to produce its final output

---

### Q2. Your `BaseAgent` has a `max_iterations = 10` cap. What failure mode does that prevent, and what is the risk of setting it too low?

**What is being tested:** Understanding of agentic safety mechanisms.

**Expected answer:**

**What it prevents:** Without a cap, an agent can enter an infinite tool-call loop — either because a tool keeps returning ambiguous or incomplete results, or because the model keeps second-guessing its prior tool calls and requests more data indefinitely. This would consume unbounded API tokens and time.

**Risk of too low a value:** If the cap is set below the maximum number of tools any agent legitimately needs to call, the agent is terminated mid-reasoning. It may return an incomplete or incoherent response because Claude did not reach `end_turn` naturally. In this system, each agent calls 3–4 tools, so a cap of 10 is safe headroom. Setting it to 3 would risk truncation on complex inputs.

**The principle:** `max_iterations` is the emergency circuit breaker. Natural termination via `stop_reason == "end_turn"` is the expected exit path.

---

### Q3. ⚠️ What is `stop_reason == "end_turn"` and why does it matter in your agentic loop?

**What is being tested:** Deep understanding of the Anthropic API response lifecycle.

**Expected answer:**

`stop_reason` is a field in every Claude API response that tells you why the model stopped generating. Possible values:

| Value | Meaning |
|-------|---------|
| `"end_turn"` | Model finished naturally — no more tool calls needed |
| `"tool_use"` | Model is requesting one or more tool calls |
| `"max_tokens"` | Response was cut off by the token limit |
| `"stop_sequence"` | A custom stop sequence was triggered |

In the agentic loop, the agent must check `stop_reason` on every Claude response:
- If `"tool_use"` → extract the tool call block, execute the tool, feed result back, call Claude again
- If `"end_turn"` → Claude is done; extract the text response and exit the loop

**Why it matters:** If you do not check this and always loop, you would feed empty tool results back to Claude after it has already finished — wasting tokens, inflating cost, and potentially corrupting the conversation history. The `stop_reason` check is the correct termination signal; `max_iterations` is only the safety net.

---

## Round 2 — LangGraph

---

### Q4. What is the difference between a `StateGraph` and a simple function pipeline? What does LangGraph actually buy you?

**What is being tested:** Whether you understand LangGraph's value proposition versus plain Python.

**Expected answer:**

A plain Python pipeline is just function calls in sequence — each function receives the previous function's return value. There is no shared state, no routing, no graph semantics.

A LangGraph `StateGraph` provides:

| Feature | Plain Pipeline | LangGraph StateGraph |
|---------|---------------|----------------------|
| Shared state | Manual passing | Typed `TypedDict` passed to all nodes |
| Error propagation | Try/except per function | Error in state skips downstream nodes automatically |
| Conditional routing | `if/else` in sequence | `add_conditional_edges` with routing functions |
| Parallel execution | `asyncio.gather` manually | Native parallel node execution |
| Append-only fields | Manual list management | `Annotated` reducers |
| Observability | Manual logging | Built-in step tracking, LangSmith integration |
| Visualization | None | Graph can be rendered visually |

In this system, the most practical gains are: typed state shared across all four agents, error propagation that prevents a failed Agent 2 from crashing Agents 3 and 4, and the `Annotated` reducer for the audit log.

---

### Q5. ⚠️ Explain `Annotated[List[str], operator.add]` in your `LoanState`. Why not just use `List[str]`?

**What is being tested:** Understanding of LangGraph reducers — a concept specific to the framework.

**Expected answer:**

LangGraph uses **reducers** to merge state when nodes update the same field. A reducer is a function that takes `(current_value, new_value)` and returns the merged result.

When a node returns `{"step_log": ["some message"]}`:

- **With `List[str]` (no reducer):** LangGraph replaces the entire field. The new list `["some message"]` overwrites everything that was there before. After four agents, only the last agent's log entry survives.

- **With `Annotated[List[str], operator.add]` (add reducer):** LangGraph concatenates. `operator.add` on lists is `list1 + list2`. Each agent's entries are appended to what already exists. After four agents, the log contains all four agents' entries in order.

This is also what enables **parallel node execution**: if two nodes run simultaneously and both update `step_log`, LangGraph uses the reducer to merge their outputs safely rather than having one overwrite the other.

The result in this system is an **append-only audit trail** — exactly what financial compliance requires.

---

### Q6. Your graph is purely linear. When would you add a conditional edge, and how would you implement it?

**What is being tested:** Practical LangGraph knowledge beyond the basics.

**Expected answer:**

A conditional edge makes sense when the downstream processing path depends on a runtime value in the state. Practical examples for this system:

- After Agent 3 produces `"Rejected"` → route to a fast-path compliance node that skips full processing and just logs the adverse action
- After Agent 3 produces `"Approved"` → route to a disbursement preparation node
- After Agent 1 detects an incomplete application → short-circuit directly to compliance without running Agents 2 and 3

**Implementation in LangGraph:**

```python
def route_after_decision(state: LoanState) -> str:
    decision = state.get("loan_decision", {})
    classification = decision.get("classification", "")
    if classification == "Approved":
        return "approved_path"
    elif classification == "Rejected":
        return "rejected_path"
    return "review_path"

graph.add_conditional_edges(
    "loan_decision",
    route_after_decision,
    {
        "approved_path": "loan_disbursement_node",
        "rejected_path": "adverse_action_node",
        "review_path": "analyst_queue_node"
    }
)
```

---

## Round 3 — MCP (Model Context Protocol)

---

### Q7. What is MCP and why does it exist? How is it different from just importing a Python module?

**What is being tested:** Conceptual understanding of why MCP was created.

**Expected answer:**

MCP (Model Context Protocol) is an open protocol for exposing tools and resources to LLMs as independent services, over a network transport. It was created by Anthropic to standardise how AI models interact with external capabilities.

**Importing a Python module:**
- Hard dependency — agent and tool must be in the same runtime, same language, same deployment
- Version coupling — updating the tool requires redeploying the agent
- No discovery — agent must know the function signature at import time
- Not shareable across teams or systems without packaging

**MCP server:**
- Loose coupling — agent connects over HTTP/SSE; tool server can be in any language
- Independent deployment — tool server can be updated, restarted, or replaced without touching the agent
- Dynamic discovery — agent fetches the tool manifest at runtime; it does not import anything
- Shareable — any agent, in any language, that speaks MCP can use the same tool server

The analogy is REST APIs versus library imports. MCP makes tools into network-accessible microservices, which matches real enterprise architecture where different teams own different capability domains.

---

### Q8. ⚠️ Your agents discover tools dynamically at runtime. Walk me through exactly what happens — from agent startup to the first tool call.

**What is being tested:** Deep understanding of the MCP client-server handshake and how it maps to the Anthropic tool_use API.

**Expected answer:**

**Step 1 — Connect to MCP server**
The agent opens an SSE connection to the server's `/sse` endpoint (e.g., `http://localhost:8001/sse`). This establishes a persistent streaming channel.

**Step 2 — Fetch tool manifest**
The agent sends a `tools/list` request over the MCP protocol. The server responds with a list of tool definitions: name, description, and JSON Schema for parameters.

**Step 3 — Convert to Anthropic format**
The agent translates MCP tool definitions into Anthropic's `tools` array format:
```json
{
  "name": "get_income_stability_score",
  "description": "...",
  "input_schema": { "type": "object", "properties": {...} }
}
```

**Step 4 — Call Claude**
The agent calls `anthropic.messages.create(...)` with the system prompt, user message, and the converted tools list. Claude reads the tool descriptions and decides which tool to call.

**Step 5 — Extract tool call**
Claude returns a response with `stop_reason: "tool_use"` and a `tool_use` content block containing the tool name and input arguments.

**Step 6 — Execute via MCP**
The agent sends a `tools/call` request to the MCP server with the tool name and arguments. The server executes the function and returns the result.

**Step 7 — Feed result back**
The agent appends the result as a `tool_result` message (with the matching `tool_use_id`) and calls Claude again. Claude now has the result and can either call another tool or produce its final answer.

---

### Q9. Why is SSE used as the MCP transport here instead of plain HTTP POST?

**What is being tested:** Understanding of SSE and why it suits the MCP protocol.

**Expected answer:**

SSE (Server-Sent Events) is a one-directional streaming protocol — the server can push a sequence of events to the client over a single persistent HTTP connection. Plain HTTP POST is a single request/response exchange.

MCP's design requires a channel model:
- The client sends messages to the server (via POST to a separate endpoint)
- The server sends responses and events back to the client (via the SSE stream)
- This separation allows the server to stream partial results from long-running tools and to push notifications without the client polling

FastMCP defaults to SSE because the MCP specification was designed around streaming-capable transports to support real-world tool use cases — database queries, file reads, API calls — that may take time and benefit from streaming progress. For simple synchronous tools (as in this demo), the difference is not visible, but the transport is correct by design.

---

## Round 4 — Claude & Anthropic API

---

### Q10. ⚠️ Your agents pass tool results back as `tool_result` messages. What happens if you omit the `tool_use_id`, and why does Anthropic require it?

**What is being tested:** Understanding of the multi-turn tool use message structure.

**Expected answer:**

If you omit the `tool_use_id` from a `tool_result` message, the Anthropic API returns a validation error — the request is rejected. This is by design.

**Why the ID is required:**

Claude can request **multiple tool calls in a single response turn** — it returns a list of `tool_use` blocks, each with a unique ID. The agent must execute all of them and return all results before the next Claude turn begins. Each `tool_result` must carry the ID of the `tool_use` block it is responding to, so Claude can correlate them:

```
Claude response:
  tool_use { id: "abc", name: "get_income_stability_score", input: {...} }
  tool_use { id: "def", name: "assess_employment_risk", input: {...} }

Agent must return:
  tool_result { tool_use_id: "abc", content: "..." }
  tool_result { tool_use_id: "def", content: "..." }
```

Without the ID, Claude cannot determine which result maps to which call. In parallel tool use scenarios, this would be completely ambiguous. The ID is the correlation key for the entire tool use exchange.

---

### Q11. Claude is instructed to return structured JSON in your agents. What is the risk of this approach and how would you make it more robust?

**What is being tested:** Awareness of LLM output reliability and structured output techniques.

**Expected answer:**

**Risks of prompt-instructed JSON:**
- The model may wrap JSON in markdown code fences (` ```json `)
- The model may include explanatory prose before or after the JSON
- The model may produce structurally valid JSON with semantically wrong field names
- The model may hallucinate extra fields or omit required ones
- Under load or with unusual inputs, formatting reliability degrades

**More robust approaches:**

1. **Tool-use as structured output:** Define a `return_result` tool whose `input_schema` is exactly the Pydantic model you expect. Force Claude to call it by setting `tool_choice: {"type": "tool", "name": "return_result"}`. The API validates the schema — malformed JSON is rejected before reaching your code.

2. **Pydantic validation with retry:** Parse the response with `json.loads`, validate with Pydantic, and on `ValidationError` re-prompt Claude with the error message and ask it to correct the output.

3. **Anthropic structured output (when available):** Use `response_format` to enforce JSON schema compliance at the API level.

The current implementation with JSON extraction and fallback parsing is functional for a demo but is the weakest of these options.

---

### Q12. What is prompt caching and where would you apply it in this system?

**What is being tested:** Knowledge of Anthropic-specific cost and latency optimisation.

**Expected answer:**

Prompt caching allows Anthropic to reuse a previously computed KV cache for a prompt prefix, reducing both latency and input token cost (cached tokens are billed at ~10% of normal input token cost). The cache TTL is 5 minutes.

To use it, you mark a content block with `cache_control: {"type": "ephemeral"}`. Anything before and including that block is eligible for caching on the next request with the same prefix.

**Where to apply it in this system:**

| Location | Justification |
|----------|--------------|
| Each agent's system prompt | Constant across all requests; sent on every Claude call |
| MCP tool definitions array | Same 3–4 tool schemas sent on every call per agent |
| Shared context passed between agents | Profile analysis passed to risk agent; both passed to decision agent |

Since this system makes 4 Claude API calls per loan application, caching the system prompts and tool manifests alone would reduce input token cost by ~60–70% per request under sustained load. Under the 5-minute TTL, consecutive applications would hit the cache on most calls.

---

## Round 5 — Decision Logic & Explainability

---

### Q13. Your composite risk score uses fixed weights — 30% credit, 25% DTI, etc. How were these weights determined and what is the risk of hardcoding them?

**What is being tested:** Awareness of ML/statistical grounding versus heuristic rule systems.

**Expected answer:**

In this implementation the weights are domain-heuristic — based on general lending industry knowledge that credit history and debt obligations are the strongest predictors of default. They were not derived from statistical modelling on actual loan outcome data.

**Risks of hardcoding:**

1. **Miscalibration:** If real default data shows that loan-to-income ratio is actually the strongest predictor, the 20% weight undervalues it and produces systematically biased decisions.

2. **Fairness and regulatory risk:** Fixed weights may disproportionately disadvantage a protected class (e.g., if income stability scoring interacts with employment type in a way that correlates with race or gender). This creates ECOA liability.

3. **Drift:** Risk relationships change over time with economic conditions. Hardcoded weights cannot adapt.

**Production approach:** Derive weights from logistic regression or gradient boosting trained on historical loan outcomes with known defaults. Recalibrate periodically. Document the methodology for regulatory examination. Run fairness audits on the weighted outputs.

---

### Q14. A rejected applicant asks why they were denied. Can this system produce a legally defensible adverse action notice?

**What is being tested:** Knowledge of regulatory requirements (ECOA, FCRA) and whether you've thought beyond the demo.

**Expected answer:**

**Partially.** The system generates a regulatory-compliant explanation narrative and routes rejections to the `adverse_action_system` notification channel. The explanation includes specific reasons, which is the core ECOA/FCRA requirement.

**What is present:**
- Specific reasons for denial (DTI too high, credit score below threshold, anomalies detected)
- Classification and risk score
- Routing to an adverse action channel

**What is missing for full legal compliance:**
- Verified delivery (email simulation, not a real delivery-confirmed channel)
- The applicant's right to obtain a free copy of their credit report (required under FCRA)
- The name and address of the credit reporting agency used
- A 60-day response window disclosure
- Persistent, auditable storage of the notice with proof of delivery
- The notice must be delivered within 30 days of the application (ECOA timing requirement)

The current system is architecturally correct — it produces the right content and routes it correctly — but the notification server is an in-memory simulation. Production requires a verified delivery system and durable storage.

---

### Q15. ⚠️ Your `step_log` records what each agent produced. Is that sufficient for a full audit trail?

**What is being tested:** Critical thinking about what "audit trail" means in a regulated context.

**Expected answer:**

No. The `step_log` is a **summary log**, not a forensic audit trail. It records high-level outputs from each agent but is missing everything needed for a full audit.

**What is currently logged:**
- Agent output summaries (DTI value, classification, case ID)

**What is missing for a real audit trail:**

| Missing Element | Why It Matters |
|----------------|---------------|
| Full input to each MCP tool call | Regulators need to verify what data was fed into each decision rule |
| Raw Claude responses (all turns) | Needed to reconstruct the model's reasoning at the time of decision |
| Intermediate tool call/result exchanges within each agent loop | Needed to trace exactly how Claude used the tools |
| Exact prompt sent to Claude | Model behaviour depends on the prompt; it must be reproducible |
| Claude model version and temperature | Same prompt on a different model version may produce different decisions |
| Millisecond-precision timestamps | Required for sequencing and SLA compliance |
| Immutable, durable storage | In-memory logs are lost on restart; a regulated system needs a write-once store |

A production audit trail is a forensic record — it must be sufficient for a regulator or auditor to fully reconstruct every decision made, how it was made, and on what basis.

---

## Round 6 — Design Trade-offs & Production Readiness

---

### Q16. Each agent creates a new MCP connection on every request. What is the performance implication and how would you fix it?

**What is being tested:** Engineering awareness of connection overhead at scale.

**Expected answer:**

**Performance implication:** Every MCP connection involves:
- TCP handshake
- SSE session negotiation
- Tool manifest fetch (a full round-trip before any tool is called)

Under load, this adds ~50–200ms of overhead per agent per request, plus connection churn on the MCP servers (each handling many short-lived SSE connections rather than a few persistent ones).

**Fix — Connection pooling:**

```python
# Module-level singleton
_mcp_clients: dict[str, MCPClient] = {}

def get_mcp_client(server_url: str) -> MCPClient:
    if server_url not in _mcp_clients:
        _mcp_clients[server_url] = MCPClient(server_url)
        _mcp_clients[server_url].connect()
    return _mcp_clients[server_url]
```

Each agent would call `get_mcp_client(url)` instead of creating a new connection. The tool manifest can also be cached — it does not change between requests.

For a high-throughput deployment, a proper async connection pool with health checks and reconnect logic would be needed.

---

### Q17. If Agent 2 (Financial Risk) fails halfway through its tool calls, what does the user experience? What would you improve?

**What is being tested:** Error handling strategy and partial failure recovery.

**Expected answer:**

**Current behaviour:** The node catches the exception, sets `state["error"]`, and subsequent nodes detect the flag and skip. The API returns `status: "error"` with no partial result. The user receives nothing — not even Agent 1's completed profile analysis.

**Problems:**
- Agent 1's output, which was successfully computed, is discarded
- A transient MCP server blip causes a complete failure with no retry
- The user has no visibility into how far processing got

**Improvements:**

1. **Return partial results:** The API response should include completed agent outputs even when a downstream agent fails. Agent 1's `profile_analysis` is valid and useful even if Agent 2 failed.

2. **Retry with backoff:** Transient failures (network blip, MCP server restart) should trigger 2–3 retries with exponential backoff before returning an error to the user.

3. **Structured error response:** Return `status: "partial"` with the outputs that were completed and the specific point of failure, so the UI can show the user what was determined before the failure.

4. **Dead letter queue:** In production, failed applications should be queued for retry or manual review rather than simply returned as errors.

---

### Q18. This system makes four separate Claude API calls. How would you reduce cost without losing the multi-agent design?

**What is being tested:** Cost awareness and model selection strategy.

**Expected answer:**

**Option 1 — Prompt caching (highest impact, no architecture change)**
Cache system prompts and tool manifests. Reduces input token cost by ~60–70% under sustained load with no code structure change.

**Option 2 — Right-size models per agent**

| Agent | Task Complexity | Recommended Model |
|-------|----------------|------------------|
| Agent 1 — Profile | Mechanical scoring + extraction | `claude-haiku-4-5` |
| Agent 2 — Risk | Multi-factor numerical analysis | `claude-haiku-4-5` or `claude-sonnet-4-6` |
| Agent 3 — Decision | Weighted synthesis + reasoning | `claude-sonnet-4-6` |
| Agent 4 — Compliance | Structured action logging | `claude-haiku-4-5` |

Haiku is ~20× cheaper than Sonnet. Agents 1 and 4 are mechanical enough to run on Haiku without quality loss.

**Option 3 — Parallel tool calls per agent**
Instead of calling tools one at a time, allow Claude to call multiple tools in a single turn. Agents 1 and 2 could fetch all tool results in one Claude turn rather than 4 turns, halving their API call count.

**Option 4 — Anthropic Batch API**
For non-real-time processing (bulk applications, overnight batch), the Batch API processes requests at 50% cost reduction. Not applicable to interactive use cases but valuable for batch re-scoring.

---

## The Hardest Question

---

### Q19. ⚠️ Why is an LLM needed here at all? Every decision rule in your MCP tools is deterministic. Couldn't you just call those rules directly without Claude?

**What is being tested:** Whether you can articulate the genuine value of the LLM versus overengineering. This is the most important question of the evaluation.

**Expected answer:**

Yes, you could call the rules directly for the standard path. That is a valid observation and a sign of good critical thinking. The LLM adds genuine value in exactly three places:

**1. Natural language synthesis**
Converting 15 numeric tool results — DTI ratios, credit indexes, stability scores, anomaly lists — into a coherent, context-sensitive explanation that adapts based on the outcome is a language task. A hardcoded template produces rigid text. Claude produces an explanation that reads like a human analyst wrote it, adjusting emphasis, tone, and detail based on what the numbers actually show. This is what makes the output usable as a customer-facing or regulatory document rather than a machine report.

**2. Flexible tool orchestration**
A hardcoded pipeline always calls tools A, B, C, D in that order. An agent can decide: "The application is already flagged as incomplete by tool A — I do not need to call tools B and C before producing my analysis." Or: "The anomaly score from tool D is so high that I should call tool B again with revised parameters." This adaptive sequencing is not feasible in a fixed pipeline and becomes more valuable as the complexity of inputs grows.

**3. Judgment at the edges**
The deterministic rules cover the well-defined cases. Edge cases — a 70-year-old retired applicant with a large pension but no salary, a recently self-employed person with ten years of prior employment history as salaried — may fall outside the rule boundaries or produce conflicting signals across tools. Claude can reason about these cases and produce a well-grounded response rather than throwing an exception or producing a nonsensical rule output. This is where "requires manual review" decisions with nuanced explanations have the most value.

**The honest trade-off:** If the input space were fully enumerable and the outputs needed were purely numeric, you would not need an LLM and should not use one. This system uses the LLM for what it is genuinely better at — synthesis, adaptive sequencing, and edge-case judgment — while keeping deterministic rule logic where determinism is valuable: the MCP tools. That separation is the design's core strength.

---

*Prepared for internal evaluation — Intelligent Loan Approval System, May 2026.*
