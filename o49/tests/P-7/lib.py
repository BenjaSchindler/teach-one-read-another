"""V-17h (W4's lib.py of V-17f): the one library of this folder is libq.py, for Qwen3.5-9B (V17_MODEL=q9)."""
import libq as _m
globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})

import world as _w
_w.CHAT, _w.END = _m.CHAT, _m.END
