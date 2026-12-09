"""P-1: one library per model, picked by V17_MODEL. r3: libr.py (ibm-granite/granite-4.1-3b). Every other file of the
folder is V-17g's (round11/premise/V-17g), the same for every model."""
import os

MODEL = os.environ.get("V17_MODEL", "r3")
assert MODEL == "r3", MODEL
import libr as _m
globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})

import world as _w
_w.CHAT, _w.END = _m.CHAT, _m.END
