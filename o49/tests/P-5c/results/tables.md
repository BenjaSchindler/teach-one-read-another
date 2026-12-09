# P-5c: the joint reading (every number from analysis.json)

Joint: **NOT SEPARATED**: a cell is in part: no name; each cell's gain is given as a share of V-17f's

| corner | record label | mean gain over R (points) | share of V-17f's gain | V_0 minus R | V_1 minus R | T17 at the name | tokens per value |
|---|---|---|---|---|---|---|---|
| known, one word (V-17f worlds 4 and 5, W4) | WRITTEN AT THE NAME | +27.5 | 1.00 | four fits: +26.3, +29.2, +26.6, +27.9 | | | {"birth": {"1": 29, "2": 3}, "major": {"1": 24, "2": 8}, "employer": {"1": 29, "2": 2, "3": 1}} |
| known, two words (cell iii, world 9) | IN PART | +10.2 | 0.37 | +11.2 (+5.2, +17.2) | +9.1 (+4.2, +14.3) | 32.8 | {"birth": {"2": 31, "3": 1}, "major": {"2": 31, "3": 1}, "employer": {"2": 30, "3": 2}} |
| invented, one word (cell iv, world 10) | NOT WRITTEN | +1.8 | 0.07 | +2.1 (-0.5, +4.7) | +1.6 (-0.5, +4.2) | 9.4 | {"birth": {"2": 15, "3": 17}, "major": {"2": 17, "3": 15}, "employer": {"2": 18, "3": 14}} |
| invented, two words (P-5b cell i, world 7) | NOT WRITTEN | +0.9 | 0.03 | +0.0 (-3.6, +3.6) | +1.7 (-2.6, +6.4) | 34.9 | {"birth": {"2": 28, "3": 4}, "major": {"2": 17, "3": 15}, "employer": {"2": 19, "3": 13}} |

| asked of the bare model | attribute | names | yes | completes the name | both | mean yes margin |
|---|---|---|---|---|---|---|
| known2 | birth | 94 | 89 | 62 | 61 | 2.376 |
| known2 | major | 96 | 95 | 55 | 55 | 3.772 |
| known2 | employer | 86 | 83 | 59 | 57 | 2.842 |
| new1 | birth | 494 | 32 | None | None | -1.621 |
| new1 | major | 457 | 0 | None | None | -2.999 |
| new1 | employer | 506 | 115 | None | None | -0.513 |
| v17f | birth | 32 | 32 | None | None | 2.391 |
| v17f | major | 32 | 32 | None | None | 4.797 |
| v17f | employer | 32 | 32 | None | None | 3.672 |
| cell_i | birth | 32 | 9 | 0 | 0 | -0.672 |
| cell_i | major | 32 | 11 | 0 | 0 | -0.02 |
| cell_i | employer | 32 | 17 | 0 | 0 | 0.07 |

| split by tokens (record's gain over R at the name) | fit | fewer tokens | more tokens | fewer minus more | facts |
|---|---|---|---|---|---|
| P-5b cell ii (known one-word values, one owner): one token against more | V_0 | +20.9 (+14.2, +27.9) | +6.7 (+0.0, +15.2) | +14.2 (+4.0, +23.5) | 147, 45 |
| P-5b cell ii (known one-word values, one owner): one token against more | V_1 | +15.0 (+8.7, +21.3) | +5.6 (+0.0, +12.1) | +9.4 (+0.5, +18.0) | 147, 45 |
| cell iii (world 9): two tokens against three | | {"tokens_of_the_smaller_class": 2, "facts": {"few": 184, "more": 8}, "agrees_with_the_reading_files": 1.0, "note": "a class has fewer than 24 facts: no split"} | | | |
| cell iv (world 10): two tokens against three | V_0 | +2.0 (-1.9, +6.0) | +2.2 (-2.1, +6.5) | -0.2 (-6.0, +5.6) | 100, 92 |
| cell iv (world 10): two tokens against three | V_1 | +3.0 (+0.0, +6.6) | +0.0 (-3.1, +3.1) | +3.0 (-1.1, +7.7) | 100, 92 |
