"""Ask your data: the AI writes a few lines of pandas, Glassbox checks them and runs them on a copy of the data.

Safety: the code is shown to the user, must pass an allow-list check (no imports, no files, no network, no
private attributes), and runs in a separate process with a time limit, on a copy of the data.
"""
from __future__ import annotations

import ast
import json
import re

import numpy as np
import pandas as pd

ALLOWED_NAMES = {
    "df", "pd", "np", "result", "len", "min", "max", "sum", "round", "sorted", "abs", "range", "list", "dict", "set",
    "tuple", "str", "int", "float", "bool", "zip", "enumerate", "any", "all", "True", "False", "None",
}
BLOCKED_ATTRS = re.compile(
    r"^(_.*|read_.*|to_(csv|pickle|parquet|excel|sql|hdf|feather|json|html|latex|clipboard|stata|orc|xml|gbq)|"
    r"eval|query|pipe|io|lib|ctypeslib|testing|util|api|compat|core|plotting|f2py|save|savez.*|savetxt|load|loadtxt|"
    r"fromfile|tofile|memmap|genfromtxt|DataSource|ExcelWriter|HDFStore|system|popen|open|options|set_option|"
    r"reset_option)$"
)
BLOCKED_CALLS = {"eval", "exec", "open", "compile", "__import__", "globals", "locals", "getattr", "setattr", "delattr",
                 "vars", "input", "breakpoint", "help", "dir", "type", "object", "memoryview", "exit", "quit"}
SAFE_BUILTINS = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
                 for n in ("len", "min", "max", "sum", "round", "sorted", "abs", "range", "list", "dict", "set",
                           "tuple", "str", "int", "float", "bool", "zip", "enumerate", "any", "all")}
TIME_LIMIT = 20  # seconds
MAX_ROWS = 50

PROMPT = """You write short pandas code to answer a question about a dataset that is already loaded as `df`.
Dataset: {name}. {rows:,} rows. Outcome column: `{target}` ("yes" means {target} == {positive!r}).
Columns (name: type, examples):
{schema}

Rules:
- Use only `df`, `pd` and `np`. No imports, no files, no printing, no plotting, no network.
- Do not change `df`; work on derived frames.
- Put the answer in a variable called `result`: a DataFrame or Series with at most {max_rows} rows, or a single number.
- For rates of the outcome, use (df["{target}"] == {positive!r}).mean() style expressions.
- Give tables readable column names and round rates/percentages to 3 decimals.
Reply as JSON: {{"code": "<python code>", "explanation": "<one sentence on what the code computes>"}}"""


class UnsafeCode(ValueError):
    pass


def schema(df: pd.DataFrame, max_cols: int = 60) -> str:
    lines = []
    for c in list(df.columns)[:max_cols]:
        s = df[c]
        kind = "number" if pd.api.types.is_numeric_dtype(s) else "text"
        ex = ", ".join(map(str, s.dropna().unique()[:3]))
        lines.append(f"- {c}: {kind} ({s.nunique()} unique; e.g. {ex})")
    return "\n".join(lines)


def check(code: str) -> None:
    """Raise UnsafeCode unless the code only uses plain pandas/numpy on df."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise UnsafeCode(f"The code does not parse: {e.msg}") from e
    assigned = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For, ast.comprehension, ast.NamedExpr)):
            targets = [node.target]
        else:
            continue
        assigned |= {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    lambda_args = {a.arg for node in ast.walk(tree) if isinstance(node, ast.Lambda) for a in node.args.args}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith, ast.Try,
                             ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Raise, ast.Delete, ast.Await,
                             ast.Yield, ast.YieldFrom, ast.While)):
            raise UnsafeCode(f"`{type(node).__name__}` statements are not allowed.")
        if isinstance(node, ast.Attribute) and BLOCKED_ATTRS.match(node.attr):
            raise UnsafeCode(f"`.{node.attr}` is not allowed.")
        if isinstance(node, ast.Name):
            if node.id in BLOCKED_CALLS or node.id.startswith("_"):
                raise UnsafeCode(f"`{node.id}` is not allowed.")
            if node.id not in ALLOWED_NAMES | assigned | lambda_args:
                raise UnsafeCode(f"Unknown name `{node.id}`.")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            raise UnsafeCode("Strings with double underscores are not allowed.")
    if "result" not in assigned:
        raise UnsafeCode("The code must assign its answer to `result`.")


def _worker() -> None:
    """Child process: read (code, data) from stdin, run, write the tidied result to stdout as JSON."""
    import pickle
    import sys

    code, df = pickle.loads(sys.stdin.buffer.read())  # sent by our own parent process
    try:
        check(code)  # checked again here, in case the parent was bypassed
        env = {"__builtins__": SAFE_BUILTINS, "df": df, "pd": pd, "np": np}
        exec(compile(code, "<glassbox-analyst>", "exec"), env)  # noqa: S102 - allow-listed code, separate process
        value = tidy(env.get("result"))
        if isinstance(value, pd.DataFrame):
            payload = {"kind": "table", "value": value.to_json(orient="split", date_format="iso", default_handler=str)}
        else:
            payload = {"kind": "scalar", "value": value}
    except Exception as e:  # report the error message, not a traceback
        payload = {"kind": "error", "value": f"{type(e).__name__}: {e}"}
    sys.stdout.write(json.dumps(payload, default=str))


def run(code: str, df: pd.DataFrame, time_limit: float = TIME_LIMIT):
    """Check, then run in a separate Python process on a copy of the data, with a time limit.
    Returns a DataFrame or a plain value."""
    import io
    import pickle
    import subprocess
    import sys
    from pathlib import Path

    check(code)
    try:
        done = subprocess.run([sys.executable, str(Path(__file__).resolve())], input=pickle.dumps((code, df)),
                              capture_output=True, timeout=time_limit)
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"The code took longer than {time_limit:.0f} seconds and was stopped.") from None
    try:
        payload = json.loads(done.stdout.decode() or "{}")
    except json.JSONDecodeError:
        payload = {}
    if payload.get("kind") == "table":
        return pd.read_json(io.StringIO(payload["value"]), orient="split")
    if payload.get("kind") == "scalar":
        return payload["value"]
    if payload.get("kind") == "error":
        raise RuntimeError(payload["value"])
    raise RuntimeError("The code stopped without an answer: " + done.stderr.decode()[-300:])


def tidy(value):
    """Make the result easy to show: small tables, plain numbers."""
    if isinstance(value, pd.Series):
        value = value.to_frame(value.name or "value")
        value = value.reset_index() if not isinstance(value.index, pd.RangeIndex) else value
    if isinstance(value, pd.DataFrame):
        if not isinstance(value.index, pd.RangeIndex):
            value = value.reset_index()
        value.columns = [" ".join(map(str, c)).strip() if isinstance(c, tuple) else str(c) for c in value.columns]
        return value.head(MAX_ROWS)
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    raise RuntimeError(f"The code returned a {type(value).__name__}, which Glassbox cannot show.")


def parse(reply: str) -> dict:
    """The model's JSON reply (tolerating code fences)."""
    text = reply.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        out = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"```(?:python)?\n(.*?)```", reply, re.DOTALL)
        if not m:
            raise RuntimeError("The AI reply did not contain any code.") from None
        out = {"code": m.group(1), "explanation": ""}
    out["code"] = out.get("code", "").strip()
    return out


def preview(value) -> str:
    if isinstance(value, pd.DataFrame):
        return value.head(25).to_csv(index=False)
    return str(value)


def chart_spec(value):
    """A simple bar chart when the answer is one label column and one number column."""
    if not isinstance(value, pd.DataFrame) or value.shape[1] != 2 or len(value) < 2 or len(value) > 30:
        return None
    a, b = value.columns
    if pd.api.types.is_numeric_dtype(value[b]) and not pd.api.types.is_numeric_dtype(value[a]):
        return a, b
    if pd.api.types.is_numeric_dtype(value[b]) and value[a].nunique() == len(value):
        return a, b
    return None


if __name__ == "__main__":
    _worker()
