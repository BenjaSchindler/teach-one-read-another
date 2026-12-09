"""V-24c: one library per model family, picked by V17_MODEL. q2, q4, q9: libq.py (Qwen3.5); o7: libo.py
(allenai/Olmo-3-7B-Instruct, P-1b's); r3: libr.py (ibm-granite/granite-4.1-3b, P-1's); g2: libg.py (google/gemma-4-E2B-it,
W4's of V-17g). The three family libraries are copies with two edits for the CPU test (its folder's name, the width)."""
import os

MODEL = os.environ.get("V17_MODEL", "q2")
if MODEL == "o7":
    import libo as _m
elif MODEL == "r3":
    import libr as _m
elif MODEL == "g2":
    import libg as _m
else:
    import libq as _m
globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})

import world as _w
_w.CHAT, _w.END = _m.CHAT, _m.END
