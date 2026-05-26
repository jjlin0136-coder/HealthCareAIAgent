"""
Explicit ReAct (Reason + Act) loop.

Uses aisuite's native tool-calling API so actions are structured (no fragile
text parsing) but runs the iteration loop ourselves so we can capture every
Thought / Action / Observation step. The trace is returned alongside the final
answer for transparent display to the user.
"""

import inspect
import json
import logging
import types
import typing
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints

logger = logging.getLogger(__name__)


# ---------- Python callable → OpenAI tool-schema conversion --------------
# aisuite only auto-converts callables when its internal loop is active
# (max_turns > 1). Since we run the loop ourselves, we own the conversion.

_PY_TO_JSON_TYPE = {
    int: "integer", float: "number", str: "string", bool: "boolean",
    list: "array", dict: "object",
}


def _unwrap_optional(hint: Any) -> Any:
    """
    If hint is Optional[X] (i.e., Union[X, None] or X | None), return X.
    Otherwise return the hint unchanged.
    """
    origin = typing.get_origin(hint)
    if origin is typing.Union or origin is types.UnionType:
        non_none = [a for a in typing.get_args(hint) if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return hint


def _json_type_for(hint: Any) -> str:
    """Map a (possibly Optional) Python type hint to a JSON-schema type string."""
    hint = _unwrap_optional(hint)
    # list[str], list[int], etc. → "array"
    origin = typing.get_origin(hint)
    if origin in (list, tuple, set):
        return "array"
    if origin in (dict,):
        return "object"
    return _PY_TO_JSON_TYPE.get(hint, "string")


def _parse_param_docs(docstring: str | None) -> dict[str, str]:
    """Extract per-parameter descriptions from a Google-style docstring."""
    if not docstring:
        return {}
    out: dict[str, str] = {}
    in_args = False
    for raw in docstring.splitlines():
        s = raw.strip()
        if s.lower().startswith("args:"):
            in_args = True
            continue
        if in_args:
            if not s or s.lower().startswith(("returns:", "raises:", "note:", "example:")):
                break
            if ":" in s:
                k, _, v = s.partition(":")
                out[k.strip()] = v.strip()
    return out


def to_openai_tool_schema(fn: Callable) -> dict:
    """Build the OpenAI 'function' tool-schema dict for a Python callable."""
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}
    param_docs = _parse_param_docs(fn.__doc__)

    properties: dict[str, dict] = {}
    required: list[str] = []
    for name, param in sig.parameters.items():
        hint = hints.get(name, str)
        json_type = _json_type_for(hint)
        prop: dict[str, Any] = {"type": json_type}
        # For arrays, hint a sensible item type (defaults to string).
        if json_type == "array":
            inner = typing.get_args(_unwrap_optional(hint))
            item_type = _json_type_for(inner[0]) if inner else "string"
            prop["items"] = {"type": item_type}
        if name in param_docs:
            prop["description"] = param_docs[name]
        properties[name] = prop
        if param.default is inspect.Parameter.empty:
            required.append(name)

    desc = (fn.__doc__ or "").strip().split("\n\n")[0][:500]
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def _validate_args(fn: Callable, args: dict) -> tuple[bool, str]:
    """
    Validate model-emitted tool args against the function signature.

    Returns (ok, error_message). When ok is False, error_message is a
    helpful string that tells the model exactly what was wrong AND what
    the expected arguments are — so the next ReAct step can recover
    instead of being stuck staring at a bare "TypeError".

    We check:
      - args is a dict (not a list or scalar)
      - no unexpected kwargs (unless the function accepts **kwargs)
      - all required parameters (those with no default) are present
    Type-coercion is left to Python — the function itself can decide
    whether int-vs-float-vs-str matters.
    """
    if not isinstance(args, dict):
        return False, f"arguments must be a JSON object, got {type(args).__name__}"

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        # Builtins / C-impl callables: can't introspect — trust the caller.
        return True, ""

    accepts_var_kw = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    known = {
        name for name, p in sig.parameters.items()
        if p.kind not in (inspect.Parameter.VAR_POSITIONAL,
                          inspect.Parameter.VAR_KEYWORD)
    }
    required = [
        name for name, p in sig.parameters.items()
        if p.default is inspect.Parameter.empty
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL,
                           inspect.Parameter.VAR_KEYWORD)
    ]

    unexpected = [k for k in args.keys() if k not in known and not accepts_var_kw]
    missing = [k for k in required if k not in args]

    if unexpected or missing:
        expected = ", ".join(
            f"{n}{'' if sig.parameters[n].default is inspect.Parameter.empty else '?'}"
            for n in sig.parameters
            if sig.parameters[n].kind not in (inspect.Parameter.VAR_POSITIONAL,
                                              inspect.Parameter.VAR_KEYWORD)
        )
        parts = []
        if missing:
            parts.append(f"missing required argument(s): {', '.join(missing)}")
        if unexpected:
            parts.append(f"unexpected argument(s): {', '.join(unexpected)}")
        msg = "; ".join(parts) + f". Expected arguments for {fn.__name__}: ({expected}). Required args are listed without '?', optional with '?'."
        return False, msg

    return True, ""


@dataclass
class ReActStep:
    """One iteration of the ReAct loop: a thought, an action, and what we saw."""
    step: int | float
    thought: str                 # the model's prose before/with the action
    tool_name: str | None        # None when this step IS the final answer
    tool_args: dict | None
    observation: Any             # tool return value, or the final answer text


def react_loop(
    client: Any,
    model: str,
    messages: list[dict],
    tools: list[Callable],
    max_steps: int = 6,
    temperature: float = 0.2,
    initial_steps: "list[ReActStep] | None" = None,
) -> tuple[str, list[ReActStep]]:
    """
    Run an explicit Thought → Action → Observation loop.

    At each step we make ONE round-trip to the model (no aisuite max_turns).
    If the model emits tool_calls we execute them and feed results back; if it
    emits only content, that's the final answer and we stop.

    Args:
        client: aisuite Client (or any OpenAI-compatible client).
        model: aisuite model identifier (e.g. "openai:gpt-4o").
        messages: initial chat messages (system + history + new user msg).
        tools: list of callable tools to expose.
        max_steps: hard cap on iterations (safety net).
        temperature: sampling temperature for the model.

    Returns:
        (final_answer_text, trace) where trace is a list of ReActSteps in
        execution order.
    """
    tools_by_name: dict[str, Callable] = {t.__name__: t for t in tools}
    # Convert callables to OpenAI tool schemas ONCE, up front.
    tool_schemas = [to_openai_tool_schema(t) for t in tools]
    # Seed the trace with any pre-fetched steps (called before the loop).
    trace: list[ReActStep] = list(initial_steps or [])
    msgs = list(messages)  # mutable copy, we'll append assistant + tool messages

    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=model,
            messages=msgs,
            tools=tool_schemas,
            tool_choice="auto",
            temperature=temperature,
        )
        msg = resp.choices[0].message
        thought = (msg.content or "").strip()
        tool_calls = getattr(msg, "tool_calls", None) or []

        # ----- terminal: no tool calls means this is the final answer -----
        if not tool_calls:
            trace.append(ReActStep(
                step=step, thought=thought, tool_name=None,
                tool_args=None, observation=thought,
            ))
            logger.info(f"[REACT step={step}] FINAL answer ({len(thought)} chars)")
            return thought, trace

        # ----- non-terminal: append the assistant turn (with tool_calls) -----
        msgs.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ],
        })

        # Execute each tool call in this turn, append a tool message per result.
        # OpenAI allows parallel tool_calls in one turn — handle all of them.
        for i, tc in enumerate(tool_calls):
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}

            fn = tools_by_name.get(name)
            if fn is None:
                known_names = ", ".join(sorted(tools_by_name.keys()))
                result: Any = {
                    "error": f"unknown tool: {name}. Known tools: {known_names}",
                }
            else:
                ok, validation_err = _validate_args(fn, args)
                if not ok:
                    # Structured, model-recoverable error: tells the model
                    # exactly what shape the args should have so it can retry.
                    result = {"error": "invalid_arguments", "detail": validation_err}
                    logger.info(f"[REACT] arg validation failed for {name}: {validation_err}")
                else:
                    try:
                        result = fn(**args)
                    except TypeError as e:
                        # Last-resort: validator missed something (e.g. a
                        # default-less arg whose type check fails inside the
                        # function). Surface a model-readable error.
                        result = {
                            "error": "invalid_arguments",
                            "detail": f"{e}. Expected args: {list(inspect.signature(fn).parameters.keys())}",
                        }
                    except Exception as e:
                        result = {"error": f"{type(e).__name__}: {e}"}

            # Only attach the model's thought to the first call of this turn —
            # subsequent parallel calls share the same upstream reasoning.
            trace.append(ReActStep(
                step=step,
                thought=thought if i == 0 else "",
                tool_name=name,
                tool_args=args,
                observation=result,
            ))
            logger.info(
                f"[REACT step={step}.{i}] thought={thought[:80]!r} "
                f"action={name}({args}) -> {_truncate(result, 200)}"
            )

            msgs.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": name,
                "content": json.dumps(result, default=str),
            })

    # ----- safety net: exceeded max_steps without a final answer -----
    logger.warning(f"[REACT] hit max_steps={max_steps} without final answer")
    fallback = (
        f"I had to stop after {max_steps} reasoning steps without arriving at "
        "a complete answer. Please try a more specific question."
    )
    return fallback, trace


def format_trace(trace: list[ReActStep]) -> str:
    """
    Render a ReAct trace as a collapsible markdown details block suitable for
    appending to the user-visible reply.
    """
    action_steps = [s for s in trace if s.tool_name is not None]
    if not action_steps:
        return ""  # no tools were called; nothing interesting to show

    lines = ["", "<details><summary>🧠 How I reasoned (ReAct trace)</summary>", ""]
    for s in action_steps:
        thought = s.thought or "_(continuing previous reasoning)_"
        args_str = ", ".join(f"{k}={_short(v)}" for k, v in (s.tool_args or {}).items())
        obs_str = _truncate(s.observation, 400)
        lines.extend([
            f"**Step {s.step}**",
            f"- 💭 *Thought:* {thought}",
            f"- ⚙️ *Action:* `{s.tool_name}({args_str})`",
            f"- 👁 *Observation:* `{obs_str}`",
            "",
        ])
    lines.append("</details>")
    return "\n".join(lines)


def _truncate(obj: Any, limit: int) -> str:
    """Stringify and clip an arbitrary value for display."""
    if isinstance(obj, (dict, list)):
        s = json.dumps(obj, default=str)
    else:
        s = str(obj)
    return s if len(s) <= limit else s[:limit] + "…"


def _short(v: Any) -> str:
    """Short repr for tool-argument values in the trace header."""
    s = repr(v)
    return s if len(s) <= 60 else s[:60] + "…"
