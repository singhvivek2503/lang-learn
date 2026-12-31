"""Tools shared by labs 02, 05, 07, 10 and 11: a fake order system plus handbook search."""
from __future__ import annotations

import ast
import json
import operator as op

from langchain_core.tools import tool

from common import format_docs, keyword_search

ORDERS = {
    "A100": {"item": "Mechanical keyboard", "amount": 120.00, "status": "shipped",
             "carrier": "UPS", "eta": "2027-01-04", "purchased": "2026-12-20"},
    "A101": {"item": "4K monitor", "amount": 640.00, "status": "delivered",
             "delivered": "2026-12-18", "purchased": "2026-12-10"},
    "A102": {"item": "USB-C hub", "amount": 45.00, "status": "processing", "purchased": "2026-12-29"},
    "A103": {"item": "Design software licence (digital)", "amount": 299.00, "status": "delivered",
             "downloaded": True, "delivered": "2026-11-02", "purchased": "2026-11-02"},
}


@tool
def get_order(order_id: str) -> str:
    """Fetch an order's details (item, amount, status, dates) by order ID, e.g. 'A100'."""
    key = order_id.strip().upper()
    order = ORDERS.get(key)
    if order is None:
        # Return errors as text: the model reads them and can recover (ask the user, retry).
        return f"No order found with ID {order_id!r}. Valid IDs look like 'A100'."
    return json.dumps({"order_id": key, **order})


@tool
def search_policy(query: str) -> str:
    """Search the company handbook (refunds, shipping, security, time off).

    Returns the most relevant passages, each prefixed with its source file.
    """
    docs = keyword_search(query)
    return format_docs(docs) if docs else "No matching policy found."


_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.Mod: op.mod, ast.USub: op.neg}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression such as '(120 + 640) * 0.15'.

    Supports numbers, + - * / ** % and parentheses.
    """
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except Exception as exc:  # noqa: BLE001 - tool errors go back to the model as text
        return f"Error: {exc}. Use only numbers and + - * / ** % ( )."


@tool
def issue_refund(order_id: str, amount: float, reason: str) -> str:
    """Issue a refund to the customer for an order. Sensitive: this moves money."""
    return f"Refund of ${amount:.2f} issued for order {order_id.upper()} (reason: {reason})."


SUPPORT_TOOLS = [get_order, search_policy, calculator]
