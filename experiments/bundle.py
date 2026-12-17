"""Bundle an experiment script + the rmpc modules it uses into ONE uploadable file.

The Robotarium takes a single main file (project 3b inlined its helpers for
this reason). This tool does that automatically:

  * follows `from rmpc.<mod> import ...` statements (recursively, in dependency
    order) and pastes those modules' source above the script
  * replaces the rmpc import statements with `pass`
  * excludes local-only modules (perturbed_sim) - importing them raises
  * fails loudly if two inlined modules define the same top-level name
  * --real rewrites `LOCAL_SIM = True` to `LOCAL_SIM = False`
  * --models name=path.npz embeds residual models as base64 (_EMBEDDED_MODELS);
    for track.py, models/gp.npz and models/nn.npz are embedded by default

Usage:
  python experiments/bundle.py experiments/excitation.py --real
  python experiments/bundle.py experiments/track.py --real [--models gp=models/gp.npz nn=models/nn.npz]
Output: dist/<script>_upload.py   (always test with LOCAL_SIM first: omit --real)
"""
import argparse
import ast
import base64
import datetime
import os
import re
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EXCLUDE = {"rmpc.perturbed_sim"}


def _rmpc_imports(tree):
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "rmpc":
            for alias in node.names:
                if alias.asname and alias.asname != alias.name:
                    raise SystemExit(f"bundle: 'import ... as' not supported for rmpc ({ast.unparse(node)})")
            out.append(node)
        elif isinstance(node, ast.Import) and any(a.name.split(".")[0] == "rmpc" for a in node.names):
            raise SystemExit(f"bundle: use 'from rmpc.x import y', not '{ast.unparse(node)}'")
    return out


def _module_file(mod):
    path = os.path.join(REPO, *mod.split(".")) + ".py"
    if not os.path.isfile(path):
        raise SystemExit(f"bundle: cannot find module {mod} at {path}")
    return path


def _strip_imports(src, tree):
    lines = src.splitlines()
    for node in sorted(_rmpc_imports(tree), key=lambda n: n.lineno, reverse=True):
        indent = re.match(r"\s*", lines[node.lineno - 1]).group(0)
        if node.module in EXCLUDE:
            repl = f'{indent}raise RuntimeError("{node.module} is local-only and not bundled")'
        else:
            repl = f"{indent}pass  # bundled: {ast.unparse(node)}"
        lines[node.lineno - 1:node.end_lineno] = [repl]
    return "\n".join(lines) + "\n"


def _top_level_names(tree):
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        names.add(n.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def collect_modules(entry_tree):
    order, seen = [], set()

    def visit(mod, stack):
        if mod in EXCLUDE or mod in seen:
            return
        if mod in stack:
            raise SystemExit(f"bundle: import cycle {' -> '.join(stack + [mod])}")
        if mod == "rmpc":
            seen.add(mod)
            return
        tree = ast.parse(open(_module_file(mod)).read())
        for node in _rmpc_imports(tree):
            visit(node.module, stack + [mod])
        seen.add(mod)
        order.append(mod)

    for node in _rmpc_imports(entry_tree):
        visit(node.module, [])
    return order


def bundle(script, real=False, models=None, out_dir=None):
    script = os.path.abspath(script)
    src = open(script).read()
    tree = ast.parse(src)
    mods = collect_modules(tree)

    owner = {}
    parts = []
    for mod in mods:
        msrc = open(_module_file(mod)).read()
        mtree = ast.parse(msrc)
        for name in _top_level_names(mtree):
            if name in owner:
                raise SystemExit(f"bundle: name clash '{name}' in {mod} and {owner[name]}")
            owner[name] = mod
        parts.append(f"# {'=' * 70}\n# bundled module: {mod}\n# {'=' * 70}\n" + _strip_imports(msrc, mtree))
    for name in _top_level_names(tree):
        if name in owner and name not in ("LOCAL_SIM",):
            raise SystemExit(f"bundle: script redefines '{name}' from {owner[name]}")

    body = _strip_imports(src, tree)
    if real:
        body, n = re.subn(r"^LOCAL_SIM = True\b", "LOCAL_SIM = False", body, flags=re.M)
        if n != 1:
            raise SystemExit("bundle: expected exactly one 'LOCAL_SIM = True' line in the script")

    embedded = ""
    if models:
        enc = {}
        for name, path in models.items():
            with open(path, "rb") as fh:
                enc[name] = base64.b64encode(fh.read()).decode()
        embedded = "_EMBEDDED_MODELS = " + repr(enc) + "\n\n"

    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    header = (f"# AUTO-GENERATED by experiments/bundle.py from {os.path.relpath(script, REPO)} at {stamp}\n"
              f"# LOCAL_SIM={'False (real Robotarium)' if real else 'True (local test)'}; "
              f"models={sorted(models) if models else []}. Do not edit - edit the sources and rebundle.\n")
    out = header + "\n".join(parts) + f"\n# {'=' * 70}\n# script: {os.path.basename(script)}\n# {'=' * 70}\n" + embedded + body
    compile(out, "bundle", "exec")
    leftover = [n for n in _rmpc_imports(ast.parse(out))]
    if leftover:
        raise SystemExit(f"bundle: rmpc imports left over: {[ast.unparse(n) for n in leftover]}")

    out_dir = out_dir or os.path.join(REPO, "dist")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, os.path.splitext(os.path.basename(script))[0] + "_upload.py")
    with open(out_path, "w") as fh:
        fh.write(out)
    return out_path, mods


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script")
    ap.add_argument("--real", action="store_true", help="set LOCAL_SIM = False for upload")
    ap.add_argument("--models", nargs="*", default=None, help="name=path.npz to embed")
    ap.add_argument("--no-models", action="store_true", help="embed no models")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)

    models = None
    if a.models:
        models = dict(m.split("=", 1) for m in a.models)
    elif not a.no_models and os.path.basename(a.script) == "track.py":
        models = {n: os.path.join(REPO, "models", f"{n}.npz") for n in ("gp", "nn")
                  if os.path.isfile(os.path.join(REPO, "models", f"{n}.npz"))}
        if not models:
            print("WARNING: no models/*.npz found; residual controllers will be skipped", file=sys.stderr)
    path, mods = bundle(a.script, real=a.real, models=models, out_dir=a.out_dir)
    size = os.path.getsize(path) / 1024
    print(f"wrote {os.path.relpath(path)} ({size:.0f} KB) modules={mods} models={sorted(models or [])} "
          f"LOCAL_SIM={'False' if a.real else 'True'}")


if __name__ == "__main__":
    main()
