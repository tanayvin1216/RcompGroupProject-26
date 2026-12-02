"""Safe arithmetic and sandboxed Python execution."""
from __future__ import annotations

import ast
import functools
import os
import signal
import subprocess
import sys
import tempfile
import time

MAX_BITS = 4096
MAX_EXPR_CHARS = 500
MAX_EXP = 200


class CalcError(Exception):
    pass


def apply_binop(op: str, a: int, b: int) -> int:
    """Shared integer semantics for infix (safe_calc) and RPN evaluation."""
    if op == "+":
        r = a + b
    elif op == "-":
        r = a - b
    elif op == "*":
        r = a * b
    elif op == "//":
        if b == 0:
            raise CalcError("ZeroDivisionError")
        r = a // b
    elif op == "%":
        if b == 0:
            raise CalcError("ZeroDivisionError")
        r = a % b
    elif op == "**":
        if b < 0 or b > MAX_EXP or (abs(a) > 1 and abs(a).bit_length() * b > MAX_BITS):
            raise CalcError("ValueError")
        r = a ** b
    else:
        raise CalcError("unsupported")
    if abs(r).bit_length() > MAX_BITS:
        raise CalcError("OverflowError")
    return r


_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//", ast.Mod: "%", ast.Pow: "**"}


def _eval(node: ast.AST) -> int:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return apply_binop(_OPS[type(node.op)], _eval(node.left), _eval(node.right))
    raise CalcError("unsupported")


def safe_calc(expr: str) -> str:
    """Evaluate an integer expression (+ - * // % ** parentheses, unary minus). Never raises."""
    try:
        expr = expr.strip()
        if not expr or len(expr) > MAX_EXPR_CHARS:
            return "error: bad expression"
        tree = ast.parse(expr, mode="eval")
        return str(_eval(tree))
    except CalcError as e:
        return f"error: {e}"
    except SyntaxError:
        return "error: SyntaxError"
    except RecursionError:
        return "error: too deep"
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}"


_PRELUDE = r'''
import sys, builtins, io
code = sys.stdin.read()
try:
    import resource
    for _r, _v in ((resource.RLIMIT_CPU, 2), (resource.RLIMIT_AS, 1 << 30), (resource.RLIMIT_DATA, 1 << 30), (resource.RLIMIT_FSIZE, 0), (resource.RLIMIT_CORE, 0)):
        try:
            resource.setrlimit(_r, (_v, _v))
        except Exception:
            pass
except Exception:
    pass
import math, itertools, re, string, collections, functools, operator, heapq, bisect, fractions
import os
def _blocked(*a, **k):
    raise PermissionError("blocked")
for _n in ("system", "popen", "fork", "forkpty", "execv", "execve", "execvp", "execl", "execle", "execlp",
           "spawnl", "spawnv", "spawnlp", "spawnvp", "posix_spawn", "posix_spawnp", "remove", "unlink",
           "rmdir", "mkdir", "rename", "replace", "kill", "killpg", "chmod", "chown", "symlink", "link",
           "truncate", "listdir", "scandir", "walk", "getcwd"):
    if hasattr(os, _n):
        setattr(os, _n, _blocked)
for _m in ("socket", "subprocess", "ctypes", "shutil", "pathlib", "urllib", "http", "multiprocessing",
           "threading", "_thread", "signal", "tempfile", "glob", "pickle", "importlib", "builtins"):
    sys.modules[_m] = None
_ALLOWED = {"math", "itertools", "re", "string", "collections", "functools", "operator", "heapq", "bisect", "fractions"}
_real_import = builtins.__import__
def _imp(name, globals=None, locals=None, fromlist=(), level=0):
    if globals is None or globals.get("__name__") == "__user__":
        if level != 0 or name.split(".")[0] not in _ALLOWED:
            raise ImportError("import of %r blocked" % name)
    return _real_import(name, globals, locals, fromlist, level)
builtins.__import__ = _imp
builtins.open = _blocked
builtins.input = _blocked
for _n in ("breakpoint", "help", "exit", "quit"):
    if hasattr(builtins, _n):
        setattr(builtins, _n, _blocked)
sys.stdin = io.StringIO("")
g = {"__name__": "__user__", "__builtins__": builtins}
try:
    exec(compile(code, "<snippet>", "exec"), g)
except SystemExit:
    pass
except BaseException as e:
    sys.stdout.flush()
    sys.stderr.write("ERR:" + type(e).__name__)
    sys.stderr.flush()
    import os as _o
    _o._exit(1)
'''


MAX_RSS_KB = 1 << 20  # 1 GiB; RLIMIT_AS is not enforced on macOS, so the parent polls RSS
# Windows: a Python child cannot start without SYSTEMROOT (it fails to initialise its random
# source), so pass that one variable; elsewhere the child gets an empty environment as before.
_CHILD_ENV = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows")} if os.name == "nt" else {}
# Signals that do not exist on Windows (there the timeout and kill paths below still apply).
_KILLED = {-getattr(signal, n) for n in ("SIGXCPU", "SIGKILL") if hasattr(signal, n)}


def _kill(p) -> None:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass
    try:
        p.communicate(timeout=1)
    except Exception:
        pass


def _rss_kb(pid: int) -> int:
    try:
        r = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=1)
        return int(r.stdout.strip() or 0)
    except Exception:
        return 0


def _communicate(p, data: bytes, timeout: float):
    try:
        return p.communicate(data, timeout=min(0.15, timeout))
    except subprocess.TimeoutExpired:
        pass
    deadline = time.monotonic() + timeout - 0.15
    while True:
        if _rss_kb(p.pid) > MAX_RSS_KB:
            raise MemoryError
        left = deadline - time.monotonic()
        if left <= 0:
            raise subprocess.TimeoutExpired(p.args, timeout)
        try:
            return p.communicate(timeout=min(0.1, left))
        except subprocess.TimeoutExpired:
            continue


@functools.lru_cache(maxsize=8192)
def _run_cached(code: str, timeout: float) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            p = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", _PRELUDE],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=_CHILD_ENV, cwd=tmp, start_new_session=True,
            )
        except Exception as e:  # noqa: BLE001
            return f"error: {type(e).__name__}"[:200]
        try:
            out, err = _communicate(p, code.encode("utf-8", "replace"), timeout)
        except subprocess.TimeoutExpired:
            _kill(p)
            return "error: Timeout"
        except MemoryError:
            _kill(p)
            return "error: MemoryError"
        except Exception as e:  # noqa: BLE001
            _kill(p)
            return f"error: {type(e).__name__}"[:200]
    text = out.decode("utf-8", "replace").strip()
    if p.returncode != 0:
        e = err.decode("utf-8", "replace")
        if "ERR:" in e:
            return ("error: " + e.rsplit("ERR:", 1)[1].strip().split()[0])[:200]
        if p.returncode in _KILLED:
            return "error: Timeout"
        return "error: crashed"
    return text[-200:]


def run_python(code: str, timeout: float = 2.0) -> str:
    """Run a snippet in an isolated subprocess; return stripped stdout (last 200 chars) or 'error: <type>'."""
    try:
        return _run_cached(code, float(timeout))
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}"[:200]
