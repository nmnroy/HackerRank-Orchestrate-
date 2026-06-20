import sys
import importlib.util
import importlib.machinery

for p in sys.path:
    # skip empty string and cwd
    if not p or p == sys.path[0]:
        continue
    spec = importlib.machinery.PathFinder.find_spec('code', [p])
    if spec is not None and spec.origin and spec.origin.endswith('code.py'):
        _stdlib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_stdlib)
        InteractiveConsole = _stdlib.InteractiveConsole
        if hasattr(_stdlib, 'interact'): interact = _stdlib.interact
        if hasattr(_stdlib, 'compile_command'): compile_command = _stdlib.compile_command
        break
