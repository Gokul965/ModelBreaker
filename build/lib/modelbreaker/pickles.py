"""Pickle analysis from opcodes only. Nothing is unpickled here."""
import io
import pickletools

SAFE = {
    "collections": {"OrderedDict", "defaultdict", "Counter", "deque"},
    "builtins": {"set", "frozenset", "dict", "list", "tuple", "int", "float", "bool", "str", "bytes", "complex", "bytearray", "slice", "range", "object"},
    "_codecs": {"encode"}, "copyreg": {"_reconstructor"},
    "numpy": {"ndarray", "dtype"}, "numpy.core.multiarray": {"_reconstruct", "scalar"}, "numpy._core.multiarray": {"_reconstruct", "scalar"},
    "numpy._core.numeric": {"_frombuffer"}, "numpy.core.numeric": {"_frombuffer"},
    "torch._utils": {"_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3", "_rebuild_parameter", "_rebuild_parameter_with_state", "_rebuild_qtensor",
                     "_rebuild_sparse_tensor", "_rebuild_device_tensor_from_numpy", "_rebuild_meta_tensor_no_storage"},
    "torch._tensor": {"_rebuild_from_type_v2"}, "torch.nn.parameter": {"Parameter"}, "torch.serialization": {"_get_layout"},
    "torch": {"Size", "device", "Tensor", "dtype", "float16", "float32", "float64", "bfloat16", "int8", "int16", "int32", "int64", "uint8", "bool"}
             | {a + "Storage" for a in ("Float", "Half", "Double", "BFloat16", "Int", "Long", "Short", "Char", "Byte", "Bool", "Untyped", "Typed", "ComplexFloat", "ComplexDouble")},
    "torch.storage": {"UntypedStorage", "TypedStorage", "_load_from_bytes"},
}
SAFE["__builtin__"] = SAFE["builtins"]
SAFE["torch.storage"].discard("_load_from_bytes")  # it unpickles again, unchecked
BAD_ROOTS = set("""os posix nt sys subprocess socket shutil pty commands runpy importlib imp ctypes _ctypes cffi code codeop bdb pdb timeit cProfile profile
trace webbrowser urllib http ftplib smtplib telnetlib requests httpx aiohttp asyncio multiprocessing concurrent signal threading _thread pickle _pickle dill
cloudpickle joblib marshal types functools operator inspect gc tempfile pathlib io _io _aix_support _osx_support distutils setuptools pip pydoc doctest
site ensurepip venv zipimport pkgutil unittest linecache builtins __builtin__ uuid idlelib lib2to3 ssl platform""".split())
STRINGS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING"}
MARK = object()
TORCH_MAGIC = 0x1950A86A20F9469CFC6C


def judge(module, name):
    if name in SAFE.get(module, ()):
        return None
    root = module.split(".")[0]
    if "." in name:
        return "critical", "Pickle reaches through a module to hide its target"
    if root in BAD_ROOTS or module == "torch.hub" or name in ("system", "popen", "eval", "exec", "_load_from_bytes", "load"):
        return "critical", "Pickle can run code when loaded"
    return "medium", "Pickle uses an import that is not on the safe list"


def walk(data):
    """Follow one pickle. Returns (imports, end offset, error, first integer)."""
    f, stack, memo, found, first = io.BytesIO(data), [], {}, [], None
    pop = lambda: stack.pop() if stack else None
    try:
        for op, arg, pos in pickletools.genops(f):
            n = op.name
            if n in ("LONG1", "LONG4", "INT", "LONG") and first is None:
                first = arg
            if n == "MARK":
                stack.append(MARK)
            elif n in STRINGS:
                stack.append(arg)
            elif n in ("GET", "BINGET", "LONG_BINGET"):
                stack.append(memo.get(int(arg)))
            elif n in ("PUT", "BINPUT", "LONG_BINPUT"):
                memo[int(arg)] = stack[-1] if stack else None
            elif n == "MEMOIZE":
                memo[len(memo)] = stack[-1] if stack else None
            elif n == "DUP":
                stack.append(stack[-1] if stack else None)
            elif n == "STACK_GLOBAL":
                name, module = pop(), pop()
                found.append((module, name, pos) if isinstance(name, str) and isinstance(module, str) else (None, None, pos))
                stack.append(None)
            else:
                if n in ("GLOBAL", "INST"):
                    module, _, name = arg.partition(" ")
                    found.append((module, name, pos))
                elif n.startswith("EXT"):
                    found.append((None, None, pos))
                before = [x.name for x in op.stack_before]
                if "mark" in before:
                    while stack and pop() is not MARK:
                        pass
                    before = before[:before.index("mark")]
                for _ in before:
                    pop()
                stack.extend([None] * len(op.stack_after))
    except Exception as e:  # any malformed stream
        return found, f.tell(), f"{type(e).__name__}: {e}", first
    return found, f.tell(), None, first


def scan(data, rep, label, sure):
    """Scan every pickle in data. `sure` is False when we are only guessing that it is one."""
    off, count, legacy = 0, 0, False
    while off < len(data) and count < 1000:
        found, used, err, first = walk(data[off:] if off else data)
        if err and not sure and not found:
            return False
        if count and err and not found:
            break
        count += 1
        legacy |= first == TORCH_MAGIC
        for module, name, pos in found:
            if module is None:
                rep.add("high", "Pickle import that cannot be resolved", "The name is built at load time, which hides the target.", f"{label} @ {off + pos}")
            elif j := judge(module, name):
                rep.add(j[0], j[1], f"{module}.{name}", f"{label} @ {off + pos}")
        if err:
            rep.add("high", "Broken pickle", f"{err}. Python runs every step before the break, and some scanners stop here.", label)
            break
        off += used
        if data[off:off + 1] != b"\x80" and not found and not legacy:
            break
    rep.pickles.append((label, data))
    rest = data[off:]
    if rest.strip(b"\0") and not legacy and count:
        rep.add("medium", "Data after the end of the pickle", f"{len(rest)} bytes", label)
    return True
