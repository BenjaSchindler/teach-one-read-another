"""V-17f: one library per model family, picked by V17_MODEL: q2, q4 (libq.py: Qwen3.5-2B and -4B) or g2 (libg.py:
gemma-4-E2B-it). Every other file of the folder is the same for every model."""
import os

MODEL = os.environ.get("V17_MODEL", "q4")
if MODEL.startswith("g"):
    import libg as _m
else:
    import libq as _m
globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})

import world as _w
_w.CHAT, _w.END = _m.CHAT, _m.END
