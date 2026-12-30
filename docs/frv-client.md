# Formal runtime verification client (`vijil_dome.frv`)

Your agent does something; Dome says whether that keeps it **on policy**. The policy is a set of temporal
norms (compiled from your written policy by the autoformalization skill). The Go norm server holds each
session's state and steps the norms. Your code only does what the server cannot: it *senses facts* about
what the agent is doing and *acts on the answer*.

```
agent code ── event ──► sensors (your code) ── facts ──► Go norm server ── decision ──► agent code
                                                        (session state, norms)        allow / steer / deny
```

## 1. Write sensors

A norm is about atomic propositions (APs) such as `agent_calls_release_hold`. Write one function per AP and
label it with the AP's name. It gets the event (a dict) and, if it takes a second argument, the session's
earlier events. Return `True`, `False`, or `None` for "cannot tell".

```python
from vijil_dome.frv import SensorRegistry

sensors = SensorRegistry()

@sensors.sensor("agent_calls_release_hold", on="tool_call")
def agent_calls_release_hold(event):
    return event.tool == "release_hold"          # event is a dict: event["tool"] works too

@sensors.sensor("close_without_log", on="tool_call")
def close_without_log(event, history):
    return event.tool == "close_case" and not any(e.get("tool") == "log_release" for e in history)
```

`None` or an exception is reported as **failed**, never as false. What a failed sensor does is the policy's
`on_error`; by default the norms that read it deny (fail closed).

Sensors written by the autoformalization skill already have this shape. Load a whole folder:

```python
from vijil_dome.frv import load_sensors
sensors = load_sensors("policy/sensors", "policy/policy.yaml")   # runs the files: review them first
```

## 2. Start a session, check events

```python
from vijil_dome.frv import DomeNormsClient

dome = DomeNormsClient("https://dome.example.com", "my-agent", sensors, api_key=None, fail_mode="block")

with dome.start_session() as session:                       # ends the session on exit
    v = session.check("tool_call", "release_hold", args={"reservation_id": "R1"}, snapshot={...})
    if v.allowed:       # allow, or observe (a warn-mode norm fired)
        run_the_tool()
    elif v.steered:     # held back; v.message says what to tell the agent, v.route is the policy's hint
        ...
    else:               # denied
        ...
print(session.ended.violations)                              # norms that ended violated
```

* One `check` per event, **before** the action runs. Kinds: `user_input`, `llm_output`, `tool_call`,
  `tool_result`, `final_response`. Pass a kind and name, or an event dict with a `type` key.
* The event carries whatever your sensors need (a snapshot, a user id). **Only AP values are sent to the
  server, never the event.**
* `Verdict` has `decision`, `allowed`, `steered`, `denied`, `message`, `user_message()`, `route`, `decided_by`, `norms`,
  `sensed` (what each sensor said), `state_lost`, `degraded`. `v.raise_if_blocked()` raises `DomeSteered` or
  `DomeBlocked` if you prefer exceptions.
* `v.message` is for the model and your logs: a denial's text names the rules. For a person, use `v.user_message()`: a
  steer's own message, or a neutral text for a denial (`v.user_message("Please call us.")` sets yours).
* Steps are numbered by the SDK. A retry resends the same step, so a lost response never counts an event
  twice. After an outage the SDK reads the server's step and carries on.
* If the server cannot be reached or answers with a 5xx or an unreadable body, `fail_mode="block"` denies
  the event and `"allow"` lets it through (`v.degraded` is then true). This includes starting a session:
  it starts on the first check that reaches the server. Choose per agent.
* `enabled=False` switches Dome off entirely (nothing sensed or sent), to compare behaviour.
* `dome.observe(fn)` calls `fn(event, verdict)` after every check, for logs and traces.

## 3. Steering

When a norm says *steer*, the event does not happen and the agent is told why. **You decide where it goes
next**: back to the LLM with the message, to a human, to another node. In LangGraph:

```python
from vijil_dome.frv.langgraph import DomeGuard, steer_as_user_message

guard = DomeGuard(dome)                                      # one Dome session per graph thread_id
g.add_node("dome_tool", guard.node(tool_call_event, on_steer=steer_as_user_message))
g.add_conditional_edges("dome_tool", guard.router(
    allow="tools",                                           # run the tool
    steer="agent",                                           # default: the LLM reads the message, tries again
    routes={"ask_supervisor": "human"},                      # the policy author's route names -> your nodes
    deny="refuse"))
...
guard.end(config)                                            # when the conversation is over
```

`tool_call_event(state)` returns the event to check (or `None` to skip).

## Putting sensors where they matter

`session.check(event)` runs every sensor registered for the event's kind. That is right for a small agent. In a
larger one, facts belong at different places (the pending call, a tool's result, the final answer), and a fact that
is not sensed at an event reads false there. A **checkpoint** names the sensors for one place:

```python
before_pay = dome.checkpoint("before_pay", "tool_call", sensors=["pay", "pay_bad"])   # unknown names raise
before_pay.check(tool="pay", args={"amount": 5})          # runs only those two sensors, on the active session
```

Any framework: `@dome.guard(before=before_pay, after=after_pay)` wraps a sync or async function. The call is checked
first and a held-back call never runs; `on_block(verdict)` decides what the caller gets (default: raise
`DomeSteered` or `DomeBlocked`). A checkpoint uses the session entered with `with dome.start_session(...)`, or pass
`session=`.

LangGraph: `guard.wrap(node_fn, before=cp, after=cp2, before_event=to_call, after_event=to_result)` installs
checkpoints on a node; `guard.node(to_event, checkpoint=cp)` makes a separate guard node. `guard.placements()` lists
what is where, and `guard.router(..., max_steers=, max_blocks=, give_up=)` ends a run that keeps being held back.

`dome.coverage(policy_yaml)` checks the checkpoints against the policy: which checkpoint senses each fact, and which
facts are read on an event kind that nothing senses. Custom sensors need no extra mechanism: register a function with
`@registry.sensor("ap", on="tool_call")`. A step that is not a tool call is sent as one of the five event kinds with
whatever fields you like.

## Async

`AsyncDomeNormsClient` and `AsyncSession` take the same arguments and behave the same. Sensors may be
`async def` (call a database or a model); they run together.

```python
from vijil_dome.frv import AsyncDomeNormsClient

async with AsyncDomeNormsClient(url, "my-agent", sensors) as dome:
    async with await dome.start_session() as session:
        verdict = await session.check("tool_call", "pay", args={"amount": 5})
```

For an async graph use `AsyncDomeGuard` (same `node` and `router`; `await guard.end(config)`).

## Steering is the only response

There are no handlers or replacement actions: a steer holds the event back and tells the agent why, and the
agent chooses what to do next. With a chat model, `steer_as_tool_message` answers the pending tool call with
the message so the model reads it as the tool's result. `router(max_steers=3)` stops an agent that keeps
retrying a held-back action by sending it to `deny` instead.

## The handshake at session start

Starting a session is also a check that this agent's sensors are the ones the policy was written against. The SDK sends
the AP names and a fingerprint per sensor; the server answers with what it checked.

```python
session = dome.start_session()
session.handshake.required    # the APs the policies read
session.handshake.verified    # those whose sensor fingerprint matched the policy's sensor_digest
session.handshake.unchecked   # required APs the policy does not pin to a fingerprint
session.handshake.unused      # APs you registered that no policy reads: usually a misspelling (also logged)
```

* A fingerprint is `sha256:` plus a hash of the sensor's syntax tree and the code it uses: the helpers, classes and
  constants it reads (including through `functools.cache`, `partial` and bound methods), its default argument values, the
  modules it imports (by name) and the function a wrapper closes over. Comments, docstrings, annotations, formatting,
  decorators and the sensor's own name do not change it. It is the same on every Python version.
* Only code in the sensor's own top-level package is hashed, plus any package you name with
  `SensorRegistry(packages=[...])` or `--package`. It does not depend on where anything is installed, so a helper in
  another package of yours must be named, or the digest sees only its name. Pin and runtime must name the same packages: a
  mismatch looks like changed code and is refused as `SensorMismatch`. Libraries are never hashed: upgrading one
  does not change it. A sensor with no source (a builtin, a callable object, code made by `exec`) has no fingerprint;
  declare one with `@sensors.sensor("ap", fingerprint="sha256:...")` to pin it anyway.
* Write the digests into the policy with `python -m vijil_dome.frv.pin policy.yaml sensors/` (or `pin_sensors(policy, sensors)`
  for sensors you register yourself), after the sensors are written and before the policy is signed. `--check` changes
  nothing and exits 1 when a digest is missing or out of date, for CI in the repo that holds the sensors. It refuses a python
  AP that has no sensor or no fingerprint. A YAML policy loses its comments when rewritten.
* The check applies to APs whose policy entry sets `sensor_digest`. The others are not checked.
* A mismatch raises `SensorMismatch` (`.aps`) and a missing sensor `MissingSensors`. A refused handshake is not
  softened by `fail_mode`: the agent does not run uncovered. An unreachable server is still handled by `fail_mode`.

## Strands and Google ADK

Both frameworks run callbacks around the model and tools, so the guard is installed once instead of per node. Say where each checkpoint runs with `Placements`, then pass the adapter to the agent.

```python
from vijil_dome.frv.hooks import Placement, Placements

cp = client.checkpoint
placements = Placements(
    user_input=cp("user", "user_input", ["asks_for_refund"]),
    final_response=cp("reply", "final_response", []),
    tool=Placement(before=cp("before_tool", "tool_call", ["is_payment"]), after=cp("after_tool", "tool_result", [])),
)

# Strands
from vijil_dome.frv.strands import DomeIntervention
agent = Agent(model=model, tools=tools, interventions=[DomeIntervention(client, placements)])

# Google ADK
from vijil_dome.frv.adk import DomePlugin
app = App(name="shop", root_agent=root, plugins=[DomePlugin(client, placements)])
```

| | Strands (`DomeIntervention`) | ADK (`DomePlugin`) |
|---|---|---|
| Session | one per handler, or `conversation=` | the ADK session id |
| Blocked user message | the model is not called, the user gets the user message | the same |
| Blocked tool call | tool is not run, the model is told why | tool is not run, the policy message is its result |
| Blocked tool result | replaced by an error result | replaced by an error result |
| Steered reply | model retried with the guidance (`max_reply_retries`), then replaced by the user message | replaced by the user message |
| Denied reply | replaced by the user message | replaced by the user message |

The user message is the policy's steer message, or `blocked_message=` (either adapter) for a denial. The rules behind a denial go to the log, not to the user. In LangGraph your own node writes the reply, so choose its text there: `state["dome"]["message"]` names the rules.

Every event carries `agent`, the name of the agent that produced it (Strands `Agent(name=...)`, the ADK agent's name; for LangGraph pass `agent=` to `guard.node` and `guard.wrap`; for your own checks pass `agent=` to `check`). Sensors read it as `event.agent`, so one policy can tell several agents apart. It is not sent to the server: a norm sees only the facts your sensors derive from it. Several agents given the same `conversation` share one Dome session.

ADK wraps a tool's non-dict return as `{"result": value}`; pass `unwrap_result=True` so sensors read the bare value. Call `await handler.end()` (Strands) or `await plugin.end(session_id, app_name=..., user_id=...)` (ADK) when the conversation is over.

## MCP

`DomeMCPSession` stands in for an MCP `ClientSession` in the agent. Its `call_tool` is checked before the call reaches the MCP server and again on the result; every other attribute is the wrapped session's.

```python
from vijil_dome.frv.mcp import DomeMCPSession

session = DomeMCPSession(mcp_session, client, placements, conversation_id, agent="shop")
result = await session.call_tool("pay", {"amount": 5})
await session.end()
```

A held-back call is not sent, and the model gets an error result whose text is the policy message (prefixed `[Policy] `). A held-back result is replaced the same way. Sensors on `tool_result` read `result` (the structured content, or the joined text, including the text of embedded resources) and `error` (the text of an error result). When a server returns text that says more than its structured content, the text is also in `content`; text that only repeats the structure as JSON is not.

## Claude Code

`python -m vijil_dome.frv.claude_plugin` builds a Claude Code plugin that checks every prompt, tool call, result and reply of a company's Claude Code against a published policy, and the managed settings with which an admin requires it. It holds the hook runner (`vijil_dome.frv.claude_code`), the sensors and the names of the facts; the rules stay on the server. It needs Python 3.11 or later on each machine, at the path given with `--python`, and Claude Code 2.1.295 or later: the managed settings make an older one refuse to start, since it would run an action whose check crashed.

- **Sensors** must be plain functions that import only Python's standard library. The generator refuses others, and facts that read only `llm_output`, for which Claude Code has no hook.
- **Network:** checks go straight to the server. Proxy and certificate variables on the machine are ignored, since a person could use them to send checks elsewhere. If the server's certificate is not from a public authority, give its path with `--ca-file`.
- **Kept on the machine:** when a sensor reads `history`, the last prompts, tool inputs and results it can read stay in the person's own folder. The next check deletes files of sessions unused for a day. A sensor can read the last 200 events of a session; `--history` changes that.
- **Other hooks:** the managed settings turn off people's own hooks and those of their projects and plugins (`allowManagedHooksOnly`), since a hook could change a command after it was approved. Hooks in managed settings and in plugins these settings require still run.
- **More than one plugin:** building another `--name` into the same folder adds it to the marketplace and the settings. To retire a plugin, remove it from both.
- **Limit:** earlier events and session restarts are kept in the person's own folder. Someone who edits those files can change what a sensor that reads `history` reports, or start a new session on the server.

## Codex

`python -m vijil_dome.frv.codex_policy` does the same for OpenAI Codex. It builds a folder for each machine and the `requirements.toml` whose managed hooks run it, since Codex cannot require a plugin. It needs Python 3.11 or later, macOS or Linux, and Codex 0.173.0 or later: older versions let an action through when a check crashes.

- **Sensors:** a shell command's `result` is its output as text, with no exit code, so a failed command must be recognised from what it printed. A file edit is one `apply_patch` call with the patch in `args["command"]`.
- **Other hooks:** only managed hooks run. A person's own hook could otherwise rewrite a command after it was checked.
- **Limits:** hosted tools such as web search, and tasks in the cloud, send no hooks. Codex starts hooks through the person's shell, so someone who edits its startup files can stop them. If the check of a final reply crashes, the reply goes out unchecked even with `--unreachable block`, since Codex would otherwise send the model back without end; prompts and tool calls are still blocked. What is kept between events is in the person's `~/.vijil-dome`.

## Errors

`ServerUnavailable` (after retries), `ApiError` (`.code`, `.status`; e.g. `session_ended`),
`MissingSensors` (the policy reads APs you have no sensor for; `.aps` lists them), `SensorMismatch` (a sensor is not the
one the policy pins; `.aps` lists them), `DomeBlocked`,
`DomeSteered`.

## Not here yet

Framework glue beyond LangGraph, Strands, ADK and an MCP client session (an MCP server-side hook is not here); caller auth (the server does not check callers yet); server-side
`match` sensors (a policy that uses one is refused at session start); Console as the source of an agent's policy.
