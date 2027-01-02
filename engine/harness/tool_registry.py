"""L1 CoAct-1 8-tool sandboxed registry with SSRF-safe fetch, process-isolated AST calc, and workspace jail."""
from __future__ import annotations

import ast
import decimal
import enum
import html.parser
import ipaddress
import json
import math
import multiprocessing as mp
import operator as op
import re
import socket
import statistics
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

MAX_TOOLS = 8
MAX_EXP = 10_000
MAX_SEQ_LEN = 10_000
MAX_INT_BITS = 4096
MAX_FETCH_BYTES = 1_048_576
REPORT_EXTS = frozenset({".md", ".txt"})
APP_ALLOW = frozenset({"chrome", "firefox", "vscode", "libreoffice"})
BLOCKED_APPS = frozenset({"terminal", "bash", "sh", "zsh", "powershell", "cmd"})
SAFE_MODS: dict[str, Any] = {"math": math, "statistics": statistics, "json": json, "decimal": decimal}
SAFE_STR_METHODS = frozenset({"lower", "upper", "strip", "lstrip", "rstrip", "split", "rsplit", "replace", "startswith", "endswith", "join", "count", "find"})
SAFE_LIST_METHODS = frozenset({"count", "index", "copy"})
SAFE_DICT_METHODS = frozenset({"get", "keys", "values", "items"})
SAFE_DEC_METHODS = frozenset({"quantize", "sqrt", "ln", "log10", "exp", "normalize", "to_integral_value"})
BIN_OPS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
    ast.Div: op.truediv, ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow,
}
UN_OPS = {ast.UAdd: op.pos, ast.USub: op.neg, ast.Not: op.not_}
CMP_OPS = {ast.Eq: op.eq, ast.NotEq: op.ne, ast.Lt: op.lt, ast.LtE: op.le, ast.Gt: op.gt, ast.GtE: op.ge}
BAD_CALLS = frozenset({
    "exec", "eval", "open", "compile", "__import__", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
    "format", "format_map",
})
BAD_NODES = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Lambda,
    ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Delete,
    ast.With, ast.AsyncWith, ast.Try, ast.Raise, ast.Yield, ast.Await,
)
LOGIN_RE = re.compile(r"sign\s*in|log\s*in|password|auth/login|sso", re.I)
BLOCK_RE = re.compile(r"cloudflare|cf-browser-verification|captcha|access denied|attention required", re.I)
JS_RE = re.compile(r"""<div\s+id=["'](?:root|app|__next)["'][^>]*>\s*</div>""", re.I)


def _safe_range(*args: int) -> range:
    r = range(*args)
    if len(r) > MAX_SEQ_LEN:
        raise ValueError(f"range length>{MAX_SEQ_LEN}")
    return r


SAFE_BINS: dict[str, Any] = {
    k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
    for k in (
        "abs", "all", "any", "bool", "dict", "float", "int", "len", "list",
        "max", "min", "pow", "round", "set", "sorted", "str", "sum", "tuple", "zip",
    )
}
SAFE_BINS["range"] = _safe_range


class FetchStatus(str, enum.Enum):
    OK = "OK"
    LOGIN_WALL = "LOGIN_WALL"
    JS_SHELL = "JS_SHELL"
    BLOCKED = "BLOCKED"
    TIMEOUT = "TIMEOUT"
    ERROR = "ERROR"


@dataclass(frozen=True)
class ToolResult:
    tool: str
    ok: bool
    data: Any = None
    error: str | None = None
    status: FetchStatus | None = None
    fallback_to_gui_act: bool = False


class _HTMLText(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._s = 0
        self.p: list[str] = []

    def handle_starttag(self, t: str, a: list[tuple[str, str | None]]) -> None:
        self._s += t in {"script", "style", "noscript"}

    def handle_endtag(self, t: str) -> None:
        self._s -= t in {"script", "style", "noscript"} and self._s > 0

    def handle_data(self, d: str) -> None:
        if not self._s and (x := d.strip()):
            self.p.append(x)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        _validate_public_http_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _validate_public_http_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Disallowed URL scheme/host: {url}")
    host = parsed.hostname
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Unresolvable host: {host}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise ValueError(f"SSRF blocked private/local IP: {ip}")


def _check_exp(l: Any, r: Any) -> None:
    if isinstance(r, (int, float, decimal.Decimal)) and abs(r) > MAX_EXP:
        raise ValueError(f"Exponent>{MAX_EXP}")
    if isinstance(l, int) and isinstance(r, int) and r > 0 and l.bit_length() * r > MAX_INT_BITS:
        raise ValueError("Integer power overflow")


def _check_mult(l: Any, r: Any) -> None:
    if isinstance(l, (str, bytes, list, tuple)) and isinstance(r, int) and len(l) * max(r, 0) > MAX_SEQ_LEN:
        raise ValueError(f"Sequence mult>{MAX_SEQ_LEN}")
    if isinstance(r, (str, bytes, list, tuple)) and isinstance(l, int) and len(r) * max(l, 0) > MAX_SEQ_LEN:
        raise ValueError(f"Sequence mult>{MAX_SEQ_LEN}")


def _validate(tree: ast.AST) -> None:
    for n in ast.walk(tree):
        if isinstance(n, BAD_NODES):
            raise ValueError(f"Disallowed: {type(n).__name__}")
        if isinstance(n, ast.Attribute) and (n.attr.startswith("_") or n.attr in BAD_CALLS):
            raise ValueError(n.attr)
        if isinstance(n, ast.Name) and n.id.startswith("_"):
            raise ValueError(n.id)
        if isinstance(n, ast.Call) and (
            (isinstance(n.func, ast.Name) and n.func.id in BAD_CALLS)
            or (isinstance(n.func, ast.Attribute) and n.func.attr in BAD_CALLS)
        ):
            raise ValueError("Forbidden call")


def _ev(n: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.Name):
        for m in (env, SAFE_MODS, SAFE_BINS):
            if n.id in m:
                return m[n.id]
        raise NameError(n.id)
    if isinstance(n, ast.BinOp) and type(n.op) in BIN_OPS:
        l, r = _ev(n.left, env), _ev(n.right, env)
        if isinstance(n.op, ast.Pow):
            _check_exp(l, r)
        elif isinstance(n.op, ast.Mult):
            _check_mult(l, r)
        res = BIN_OPS[type(n.op)](l, r)
        if isinstance(res, int) and res.bit_length() > MAX_INT_BITS:
            raise ValueError("Integer size limit exceeded")
        return res
    if isinstance(n, ast.UnaryOp) and type(n.op) in UN_OPS:
        return UN_OPS[type(n.op)](_ev(n.operand, env))
    if isinstance(n, ast.BoolOp):
        return (all if isinstance(n.op, ast.And) else any)(_ev(v, env) for v in n.values)
    if isinstance(n, ast.Compare):
        l = _ev(n.left, env)
        for o, c in zip(n.ops, n.comparators):
            r = _ev(c, env)
            if type(o) not in CMP_OPS or not CMP_OPS[type(o)](l, r):
                return False
            l = r
        return True
    if isinstance(n, (ast.List, ast.Tuple)):
        return (list if isinstance(n, ast.List) else tuple)(_ev(e, env) for e in n.elts)
    if isinstance(n, ast.Dict):
        return {_ev(k, env): _ev(v, env) for k, v in zip(n.keys, n.values) if k}
    if isinstance(n, ast.Subscript):
        return _ev(n.value, env)[_ev(n.slice, env)]
    if isinstance(n, ast.Attribute):
        if n.attr.startswith("_") or n.attr in BAD_CALLS:
            raise ValueError(n.attr)
        b = _ev(n.value, env)
        if b in SAFE_MODS.values():
            return getattr(b, n.attr)
        if isinstance(b, str) and n.attr in SAFE_STR_METHODS:
            return getattr(b, n.attr)
        if isinstance(b, list) and n.attr in SAFE_LIST_METHODS:
            return getattr(b, n.attr)
        if isinstance(b, dict) and n.attr in SAFE_DICT_METHODS:
            return getattr(b, n.attr)
        if isinstance(b, decimal.Decimal) and n.attr in SAFE_DEC_METHODS:
            return getattr(b, n.attr)
        raise ValueError(f"Attribute disallowed: {type(b).__name__}.{n.attr}")
    if isinstance(n, ast.Call):
        fn, args = _ev(n.func, env), [_ev(a, env) for a in n.args]
        if fn is pow and len(args) >= 2:
            _check_exp(args[0], args[1])
        return fn(*args, **{kw.arg: _ev(kw.value, env) for kw in n.keywords if kw.arg})
    if isinstance(n, ast.IfExp):
        return _ev(n.body if _ev(n.test, env) else n.orelse, env)
    raise ValueError(type(n).__name__)


def _run_ast(src: str) -> Any:
    with decimal.localcontext() as ctx:
        ctx.prec = 28
        ctx.Emax = 1000
        ctx.Emin = -1000
        tree = ast.parse(src, mode="exec")
        _validate(tree)
        env: dict[str, Any] = {}
        last: Any = None
        for s in tree.body:
            if isinstance(s, ast.Expr):
                last = _ev(s.value, env)
            elif isinstance(s, ast.Assign) and all(isinstance(t, ast.Name) for t in s.targets):
                v = _ev(s.value, env)
                for t in s.targets:
                    env[t.id] = v  # type: ignore[union-attr]
                last = v
            else:
                raise ValueError(type(s).__name__)
        return last


def _ast_worker(src: str, q: Any) -> None:
    try:
        q.put((True, _run_ast(src), None))
    except Exception as exc:
        q.put((False, None, str(exc)))


def classify_html(raw: str) -> tuple[FetchStatus, str]:
    p = _HTMLText()
    p.feed(raw)
    txt = " ".join(p.p)
    if BLOCK_RE.search(raw):
        return FetchStatus.BLOCKED, txt
    if JS_RE.search(raw) and len(txt) < 120:
        return FetchStatus.JS_SHELL, txt
    if LOGIN_RE.search(raw) and len(txt) < 400:
        return FetchStatus.LOGIN_WALL, txt
    return FetchStatus.OK, txt


@dataclass
class ToolRegistry:
    workspace_root: Path
    search_fn: Callable[[str, int], list[dict[str, str]]] | None = None
    fetch_fn: Callable[[str, float], str] | None = None
    launcher_fn: Callable[[str], bool] | None = None
    gui_fn: Callable[[str, str, str | None], dict[str, Any]] | None = None
    app_allowlist: frozenset[str] = field(default_factory=lambda: APP_ALLOW)

    def __post_init__(self) -> None:
        self.workspace_root = self.workspace_root.resolve()
        self.app_allowlist = frozenset(a.lower() for a in self.app_allowlist) - BLOCKED_APPS
        self._dispatch: dict[str, Callable[..., ToolResult]] = {
            "ask_user": self.ask_user,
            "fetch_clean_text": self.fetch_clean_text,
            "gui_act": self.gui_act,
            "launch_app": self.launch_app,
            "python_calc_sandbox": self.python_calc_sandbox,
            "read_workspace_file": self.read_workspace_file,
            "web_search": self.web_search,
            "write_markdown_report": self.write_markdown_report,
        }
        assert len(self._dispatch) <= MAX_TOOLS

    def _jail(self, rel_path: str) -> Path:
        if "\x00" in rel_path:
            raise PermissionError("Null byte in path")
        t = (self.workspace_root / rel_path).resolve()
        if not t.is_relative_to(self.workspace_root):
            raise PermissionError(rel_path)
        return t

    def web_search(self, query: str, max_results: int = 5) -> ToolResult:
        lim = max(1, min(int(max_results), 20))
        data = (
            self.search_fn(query, lim)[:lim]
            if self.search_fn
            else [{"title": f"Mock: {query}", "url": "", "snippet": "offline"}]
        )
        return ToolResult("web_search", True, data)

    def fetch_clean_text(self, url: str, timeout_s: float = 8.0) -> ToolResult:
        mk = lambda st, d=None, e=None: ToolResult(
            "fetch_clean_text", st is FetchStatus.OK, d, e, st, st is not FetchStatus.OK
        )
        try:
            if self.fetch_fn is not None:
                parsed = urllib.parse.urlparse(url)
                if parsed.scheme.lower() not in {"http", "https"}:
                    raise ValueError(f"Disallowed URL scheme: {url}")
                raw = self.fetch_fn(url, timeout_s)[:MAX_FETCH_BYTES]
            else:
                _validate_public_http_url(url)
                opener = urllib.request.build_opener(_NoRedirect())
                req = urllib.request.Request(url, headers={"User-Agent": "CoAct1/1.0"})
                with opener.open(req, timeout=timeout_s) as r:
                    raw = r.read(MAX_FETCH_BYTES).decode("utf-8", errors="replace")
        except ValueError as e:
            return mk(FetchStatus.BLOCKED, e=str(e))
        except urllib.error.HTTPError as e:
            return mk(
                FetchStatus.LOGIN_WALL
                if e.code == 401
                else FetchStatus.BLOCKED
                if e.code in {403, 429}
                else FetchStatus.ERROR,
                e=f"HTTP {e.code}",
            )
        except (TimeoutError, urllib.error.URLError) as e:
            return mk(
                FetchStatus.TIMEOUT
                if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError)
                else FetchStatus.ERROR,
                e=str(e),
            )
        except Exception as e:
            return mk(FetchStatus.ERROR, e=str(e))
        st, txt = classify_html(raw)
        return mk(st, d=txt)

    def python_calc_sandbox(self, expr_or_code: str, timeout_s: float = 2.0) -> ToolResult:
        q: mp.Queue[Any] = mp.Queue(maxsize=1)
        proc = mp.Process(target=_ast_worker, args=(expr_or_code, q))
        proc.start()
        proc.join(timeout=timeout_s)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=0.5)
            if proc.is_alive():
                proc.kill()
            return ToolResult("python_calc_sandbox", False, error=f"Timeout {timeout_s}s")
        if q.empty():
            return ToolResult("python_calc_sandbox", False, error="Sandbox worker exited without result")
        ok, data, err = q.get_nowait()
        return ToolResult("python_calc_sandbox", ok, data=data, error=err)

    def read_workspace_file(self, rel_path: str, max_bytes: int = 65536) -> ToolResult:
        try:
            p = self._jail(rel_path)
            if not p.is_file():
                return ToolResult("read_workspace_file", False, error="Not found")
            with p.open("rb") as f:
                data = f.read(max_bytes).decode("utf-8", errors="replace")
            return ToolResult("read_workspace_file", True, data)
        except Exception as e:
            return ToolResult("read_workspace_file", False, error=str(e))

    def write_markdown_report(self, rel_path: str, content: str) -> ToolResult:
        try:
            p = self._jail(rel_path)
            if p.suffix.lower() not in REPORT_EXTS:
                return ToolResult("write_markdown_report", False, error="Ext disallowed")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return ToolResult("write_markdown_report", True, str(p.relative_to(self.workspace_root)))
        except Exception as e:
            return ToolResult("write_markdown_report", False, error=str(e))

    def launch_app(self, app_name: str) -> ToolResult:
        k = app_name.strip().lower()
        if k not in self.app_allowlist:
            return ToolResult("launch_app", False, error=f"Blocked app: {app_name}")
        return ToolResult("launch_app", True, {"app": k, "launched": bool(self.launcher_fn and self.launcher_fn(k))})

    def gui_act(self, action: str, target: str, text: str | None = None) -> ToolResult:
        return (
            ToolResult("gui_act", True, self.gui_fn(action, target, text))
            if self.gui_fn
            else ToolResult("gui_act", False, error="No GUI backend")
        )

    def ask_user(self, question: str) -> ToolResult:
        return ToolResult("ask_user", True, {"type": "clarification_request", "question": question})

    def call(self, name: str, **kwargs: Any) -> ToolResult:
        return self._dispatch[name](**kwargs) if name in self._dispatch else ToolResult(name, False, error=f"Unknown: {name}")

    def dispatch(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        return self.call(name, **(args or {}))

    def schema_list(self) -> list[dict[str, Any]]:
        return [
            {"name": "ask_user", "args": {"question": "str"}},
            {"name": "fetch_clean_text", "args": {"timeout_s": "float", "url": "str"}},
            {"name": "gui_act", "args": {"action": "str", "target": "str", "text": "str | None"}},
            {"name": "launch_app", "args": {"app_name": "str"}},
            {"name": "python_calc_sandbox", "args": {"expr_or_code": "str", "timeout_s": "float"}},
            {"name": "read_workspace_file", "args": {"max_bytes": "int", "rel_path": "str"}},
            {"name": "web_search", "args": {"max_results": "int", "query": "str"}},
            {"name": "write_markdown_report", "args": {"content": "str", "rel_path": "str"}},
        ]

    def schema(self) -> str:
        return json.dumps({s["name"]: {"args": s["args"]} for s in self.schema_list()}, sort_keys=True, separators=(",", ":"))
