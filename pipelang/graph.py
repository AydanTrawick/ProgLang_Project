"""Compile a verified pipeline to a Graphviz DOT data-flow diagram.

Every `let` binding is a named edge, so the DAG falls straight out of the AST:
inputs and step calls are nodes; an edge carries a value (labelled with its type)
from where it was produced to the step that consumes it. Branches are dashed and
labelled with their condition.
"""
from __future__ import annotations

from . import ast_nodes as A
from .checker import Checker, show


def _cond_text(c: A.Condition) -> str:
    def atom(a):
        if isinstance(a, A.Var):
            return a.name
        if isinstance(a, A.FieldAccess):
            return ".".join([a.base, *a.path])
        if isinstance(a, A.StringLit):
            return f'\\"{a.value}\\"'
        return str(a.value).lower()
    if isinstance(c, A.Compare):
        return f"{atom(c.left)} {c.op} {atom(c.right)}"
    if isinstance(c, A.Truthy):
        return atom(c.value)
    if isinstance(c, A.Not):
        return f"not {_cond_text(c.operand)}"
    sep = " and " if isinstance(c, A.And) else " or "
    return "(" + sep.join(_cond_text(o) for o in c.operands) + ")"


def to_dot(prog: A.Program, pipeline: str | None = None) -> str:
    ck = Checker(prog)
    ck.run()
    pipes = [d for d in prog.decls if isinstance(d, A.PipelineDecl)]
    if pipeline:
        pipes = [p for p in pipes if p.name == pipeline]
    out = ["digraph pipelang {", '  rankdir=LR; node [fontname="Helvetica", fontsize=11]; edge [fontname="Helvetica", fontsize=10];']
    n = 0

    for pipe in pipes:
        out.append(f'  subgraph "cluster_{pipe.name}" {{ label="pipeline {pipe.name}"; style=rounded;')
        producer: dict[str, str] = {}
        types: dict[str, str] = {}
        for p in pipe.params:
            nid = f"{pipe.name}__in_{p.name}"
            out.append(f'    "{nid}" [shape=oval, label="{p.name}: {show(p.type)}"];')
            producer[p.name], types[p.name] = nid, show(p.type)

        def emit(body, guard: str | None, env_prod, env_ty):
            nonlocal n
            env_prod, env_ty = dict(env_prod), dict(env_ty)
            for s in body:
                call = s.value if isinstance(s, A.Let) and isinstance(s.value, A.Call) else (
                    s.call if isinstance(s, A.CallStmt) else None)
                if call is not None:
                    n += 1
                    nid = f"{pipe.name}__s{n}"
                    step = ck.steps.get(call.step)
                    ret = show(step.returns) if step else "?"
                    retry = getattr(s, "retry", None)
                    label = f"{call.step}\\n-> {ret}" + (f"\\nretry {retry}" if retry else "")
                    if guard:
                        label = f"[{guard}]\\n" + label
                    style = ', style="filled,dashed", fillcolor="#fff4e5"' if guard else ', style=filled, fillcolor="#e8f0fe"'
                    out.append(f'    "{nid}" [shape=box{style}, label="{label}"];')
                    for a in call.args:
                        src = a.name if isinstance(a, A.Var) else a.base if isinstance(a, A.FieldAccess) else None
                        if src in env_prod:
                            path = ".".join([src, *a.path]) if isinstance(a, A.FieldAccess) else src
                            out.append(f'    "{env_prod[src]}" -> "{nid}" [label="{path}"];')
                    if isinstance(s, A.Let):
                        env_prod[s.name], env_ty[s.name] = nid, ret
                elif isinstance(s, A.If):
                    t = _cond_text(s.condition)
                    emit(s.then_body, f"if {t}", env_prod, env_ty)
                    if s.else_body:
                        emit(s.else_body, f"else ({t})", env_prod, env_ty)
                elif isinstance(s, A.Return):
                    n += 1
                    nid = f"{pipe.name}__ret{n}"
                    out.append(f'    "{nid}" [shape=doubleoctagon, label="return"];')
                    a = s.value
                    src = a.name if isinstance(a, A.Var) else a.base if isinstance(a, A.FieldAccess) else None
                    if src in env_prod:
                        out.append(f'    "{env_prod[src]}" -> "{nid}";')

        emit(pipe.body, None, producer, types)
        out.append("  }")
    out.append("}")
    return "\n".join(out)
