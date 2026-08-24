#!/usr/bin/env python3
"""
Architecture / dependency-direction checker.

Clean module boundaries are what let an agent (or a human) focus on one
module without needing the whole system in its head — but agents drift
toward the path of least resistance and will happily import straight across
a boundary you never told them existed. This script makes the boundary a
deterministic check instead of a prose instruction that gets lost in a long
context window.

1. Define your modules and the allowed dependency direction in a rules file
   (rules.json — see example below).
2. Run this script. It parses every import in your source tree, maps each
   import to a module by its package prefix, and flags any edge that isn't
   in the allow-list.

Example rules.json:
{
  "root": "src",
  "modules": {
    "core":     { "prefix": "myapp.core",     "may_import": [] },
    "domain":   { "prefix": "myapp.domain",   "may_import": ["core"] },
    "services": { "prefix": "myapp.services", "may_import": ["core", "domain"] },
    "api":      { "prefix": "myapp.api",      "may_import": ["core", "domain", "services"] }
  }
}

("core" may not import anything else in the app — it's the innermost layer.
"api" may import everything below it, but nothing may import "api".)

Usage:
    python check_deps.py --rules rules.json
"""

import argparse
import ast
import json
import sys
from pathlib import Path


def module_for_prefix(import_name, modules):
    """Return the module name whose prefix matches this import, or None."""
    best_match, best_len = None, -1
    for name, cfg in modules.items():
        prefix = cfg["prefix"]
        if (import_name == prefix or import_name.startswith(prefix + ".")) and len(
            prefix
        ) > best_len:
            best_match, best_len = name, len(prefix)
    return best_match


def imports_in_file(path):
    try:
        tree = ast.parse(path.read_text())
    except (SyntaxError, UnicodeDecodeError):
        return []
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


def check(rules):
    root = Path(rules["root"])
    modules = rules["modules"]
    violations = []

    for mod_name, cfg in modules.items():
        allowed = set(cfg.get("may_import", [])) | {mod_name}
        # find files that belong to this module by prefix path
        mod_path_guess = root / Path(cfg["prefix"].replace(".", "/"))
        candidates = (
            list(mod_path_guess.rglob("*.py"))
            if mod_path_guess.exists()
            else [
                f
                for f in root.rglob("*.py")
                if module_for_prefix(
                    f.relative_to(root).with_suffix("").as_posix().replace("/", "."), modules
                )
                == mod_name
            ]
        )

        for f in candidates:
            for imp in imports_in_file(f):
                target_mod = module_for_prefix(imp, modules)
                if target_mod and target_mod not in allowed:
                    violations.append(
                        {
                            "file": str(f),
                            "from_module": mod_name,
                            "imports": imp,
                            "into_module": target_mod,
                        }
                    )
    return violations


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--rules", required=True, help="Path to rules.json")
    args = p.parse_args()

    rules = json.loads(Path(args.rules).read_text())
    violations = check(rules)

    if not violations:
        print("No dependency violations. Module boundaries hold.")
        sys.exit(0)

    print(f"{len(violations)} dependency violation(s):\n")
    for v in violations:
        print(f"  {v['file']}")
        print(
            f"    module '{v['from_module']}' imports '{v['imports']}' "
            f"(module '{v['into_module']}') — not in its allow-list\n"
        )
    print(
        "Fix by: inverting the dependency (have the lower layer define an interface the "
        "higher layer implements), moving the shared code down into a module both can "
        "depend on, or splitting the offending module."
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
