"""Arms dflash_aux_capture when DFLASH_CAPTURE_DIR is set, then runs the next sitecustomize on sys.path."""
import os, sys
if os.environ.get("DFLASH_CAPTURE_DIR"):
    try:
        import dflash_aux_capture
        dflash_aux_capture.install()
    except Exception as _exc:
        sys.stderr.write(f"[dflash-aux-capture] failed to arm: {type(_exc).__name__}: {_exc}\n")


def _chain():
    import importlib.machinery, importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    for entry in sys.path:
        if not entry or os.path.abspath(entry) == here:
            continue
        spec = importlib.machinery.PathFinder.find_spec("sitecustomize", [entry])
        if spec is not None and spec.loader is not None and not os.path.samefile(spec.origin, __file__):
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return


try:
    _chain()
except Exception:
    pass
