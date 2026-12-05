"""Two tools a model can ask us to run, plus the schemas that describe them.

Everything a model sends is untrusted input: it is validated here and never executed as code.
"""

import ast
import json
import math
import operator
from pathlib import Path
from typing import Any

from llm_lab_a.budget import PROJECT_ROOT

NOTES_DIR = PROJECT_ROOT / "notes"
MAX_RESULTS = 5
MAX_EXPRESSION_CHARS = 200
MAX_INT_BITS = 1000  # about 300 decimal digits

BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class CalculatorError(ValueError):
    """The expression is not allowed, or cannot be evaluated safely."""


def word_count(path: str) -> int:
    """Count the number of words inside a file at the given path. """
    """It may only read files inside notes/: reject paths like ../.env or absolute paths."""
    if not isinstance(path, str) or not path.strip() or "\x00" in path:
        raise ValueError(f"not a file in notes/: {path}")

    raw_path = Path(path)
    if raw_path.is_absolute():
        raise ValueError(f"not a file in notes/: {path}")

    try:
        base_dir = NOTES_DIR.resolve()
        target = (base_dir / raw_path).resolve()
        if not target.is_relative_to(base_dir) or not target.is_file():
            raise ValueError(f"not a file in notes/: {path}")
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"not a file in notes/: {path}") from exc

    return len(text.split())


def search_notes(query: str) -> list[dict[str, str]]:
    """Return the notes that contain every word of the query, best match first."""
    words = query.lower().split()
    if not words:
        raise ValueError("query must contain at least one word")

    matches = []
    for path in sorted(NOTES_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        lowered = text.lower()
        if all(word in lowered for word in words):
            score = sum(lowered.count(word) for word in words)
            line = next(ln for ln in text.splitlines() if any(w in ln.lower() for w in words))
            matches.append((score, {"file": path.name, "line": line.strip()}))
    matches.sort(key=lambda match: match[0], reverse=True)  # stable: ties stay alphabetical
    return [result for _, result in matches[:MAX_RESULTS]]


def calculate(expression: str) -> int | float:
    """Evaluate plain arithmetic by walking the syntax tree; nothing is ever executed."""
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise CalculatorError(f"expression is longer than {MAX_EXPRESSION_CHARS} characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        return _evaluate(tree.body)
    except CalculatorError:
        raise
    except (SyntaxError, ValueError, ArithmeticError, RecursionError, MemoryError) as exc:
        raise CalculatorError(f"cannot evaluate: {exc}") from exc


def _evaluate(node: ast.AST) -> int | float:
    # Whitelist: any node type not handled below is rejected, including names and calls.
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _check_size(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
        return UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow):
            _check_power(left, right)
        return _check_size(BINARY_OPERATORS[type(node.op)](left, right))
    raise CalculatorError(f"not allowed: {type(node).__name__}")


def _check_power(base: int | float, exponent: int | float) -> None:
    """Reject huge integer powers before computing them, since computing is the expensive part."""
    if isinstance(base, int) and isinstance(exponent, int) and abs(base) > 1:
        if exponent * (abs(base).bit_length() - 1) > MAX_INT_BITS:
            raise CalculatorError("result would be too large")


def _check_size(value: int | float | complex) -> int | float:
    if isinstance(value, int):
        if value.bit_length() > MAX_INT_BITS:
            raise CalculatorError("number is too large")
    elif not isinstance(value, float) or not math.isfinite(value):
        raise CalculatorError("result is not a finite real number")
    return value


TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_notes",
        "description": (
            "Search the user's local markdown notes for a word or short phrase. "
            "Use it when the answer may be in the user's own notes rather than general knowledge. "
            "A note matches only if it contains every word of the query, ignoring case, "
            f"so prefer one to three specific keywords. It returns up to {MAX_RESULTS} matches, "
            "best first, each with a file name and one matching line."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords to look for, e.g. 'sourdough'"}
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "calculate",
        "description": (
            "Evaluate an arithmetic expression and return the numeric result. "
            "Use it for any calculation instead of working it out yourself. "
            "It supports numbers, parentheses and the operators + - * / // % **, "
            "with no variables or function calls. "
            "Very long expressions and very large results are rejected with an error."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Arithmetic, e.g. '2*(3+4)'"}
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
    {
        "name": "word_count",
        "description": (
            "Count the number of words in a file. "
            "Use it when you need to know how many words are in a file. "
            "The file must be inside the notes/ directory, path is relative to that directory. "
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path, e.g. 'sourdough.md'",}
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
]

FUNCTIONS = {"search_notes": search_notes, "calculate": calculate, "word_count": word_count}


def run_tool_use(block: Any) -> dict[str, Any]:
    """Run one `tool_use` block from a model reply and build the matching `tool_result`."""
    try:
        if block.name not in FUNCTIONS:
            raise ValueError(f"unknown tool: {block.name}")
        schema = next(t["input_schema"] for t in TOOLS if t["name"] == block.name)
        # All current parameters are required strings.
        if set(block.input) != set(schema["required"]) or not all(
            isinstance(value, str) for value in block.input.values()
        ):
            raise ValueError(f"expected string inputs: {schema['required']}")
        content, is_error = json.dumps(FUNCTIONS[block.name](**block.input)), False
    except (ValueError, OSError) as exc:
        content, is_error = str(exc), True
    return {
        "type": "tool_result",
        "tool_use_id": block.id,
        "content": content,
        "is_error": is_error,
    }
