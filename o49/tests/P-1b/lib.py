"""P-1b: one library per model, picked by V17_MODEL. o7: libo.py (allenai/Olmo-3-7B-Instruct). Every other file of the
folder is P-1's (o49/tests/P-1), with gradient checkpointing for the fits (W1's addition of V-17h)."""
import os

MODEL = os.environ.get("V17_MODEL", "o7")
assert MODEL == "o7", MODEL
import libo as _m
globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})

import world as _w
_w.CHAT, _w.END = _m.CHAT, _m.END
