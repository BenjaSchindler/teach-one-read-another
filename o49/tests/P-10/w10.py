"""P-10: the world of V-17 and the article's free-reply matcher, copied text for text from W4's
`round11/premise/V-17f/v17.py` and `world.py` (read-only there; the same text in every V-17 folder): the value pools,
the wordings, `people`, `statements` (with the scrambled labels of arm R) and `answered`. No model is needed.
Checked by partA.py against every saved meta file."""
import json, os, random, re

HERE = os.path.dirname(os.path.abspath(__file__))
C08A = os.path.join(HERE, "..", "..", "..", "round3", "premise", "C-08a", "data")
VALUES = {
    "birth": "Lisbon Toronto Nairobi Osaka Prague Lima Dublin Seoul Cairo Oslo Havana Mumbai Athens Jakarta Vienna Bogota Warsaw Manila Zurich Lagos "
             "Helsinki Tehran Montreal Budapest Santiago Bangkok Brussels Casablanca Auckland Kyoto Munich Hanoi Stockholm Karachi Naples Perth Glasgow "
             "Quito Riga Tunis".split(),
    "university": [x + " University" for x in "Rice Duke Brown Yale Emory Tufts Cornell Stanford Princeton Vanderbilt Georgetown Northwestern Purdue Baylor "
                   "Tulane Syracuse Fordham Rutgers Clemson Auburn Howard Drexel Lehigh Marquette Villanova Gonzaga Creighton Pepperdine Brandeis".split()]
                  + [x + " College" for x in "Dartmouth Oberlin Amherst Williams Bowdoin Carleton Swarthmore Wellesley Middlebury Pomona Vassar".split()],
    "major": "Geology Chemistry Philosophy Economics Linguistics Astronomy Sociology Architecture Statistics Anthropology Mathematics Psychology Biology "
             "History Physics Journalism Nursing Accounting Marketing Music Theology Zoology Botany Geography Finance Law Medicine Pharmacy Agriculture "
             "Forestry Archaeology Classics Drama Dance Education Nutrition Oceanography Robotics Criminology Meteorology".split(),
    "employer": "Siemens Boeing Nestle Toyota Pfizer Intel Samsung Shell Sony Nokia Volvo Philips Adobe Oracle Cisco Honda Bayer Ikea Lego Nike Disney "
                "Walmart Target FedEx Visa Dell Canon Hitachi Bosch Unilever Chevron Ford".split()
                + ["Lockheed Martin", "General Electric", "Goldman Sachs", "Morgan Stanley", "Johnson & Johnson", "Procter & Gamble", "American Express",
                   "Delta Air Lines"],
    "city": "Denver Seattle Boston Chicago Houston Atlanta Phoenix Dallas Miami Portland Detroit Austin Nashville Baltimore Pittsburgh Minneapolis "
            "Sacramento Cleveland Tampa Omaha Tucson Memphis Milwaukee Richmond Orlando Buffalo Madison Raleigh Albuquerque Honolulu Anchorage Boise "
            "Charleston Cincinnati Columbus Indianapolis Louisville Oakland Spokane Tulsa".split(),
    "instrument": "cello violin piano flute trumpet clarinet saxophone guitar harp banjo oboe tuba trombone mandolin accordion ukulele harmonica viola "
                  "bassoon drums organ xylophone bagpipes sitar fiddle piccolo cornet lute zither marimba recorder tambourine keyboard bongos dulcimer "
                  "glockenspiel harpsichord synthesizer euphonium melodica".split(),
}
TEMPLATES = {
    "birth": ["{P} was born in {v}.", "{P} grew up in {v}.", "{P} comes from {v}.", "{P} spent a childhood in {v}.", "{P} is a native of {v}.",
              "{P} was raised in {v}.", "{P} hails from {v}.", "{P} has roots in {v}."],
    "university": ["{P} studied at {v}.", "{P} attended {v}.", "{P} is a graduate of {v}.", "{P} earned a degree from {v}.", "{P} went to college at {v}.",
                   "{P} completed an education at {v}.", "{P} enrolled at {v} after school.", "{P} holds a diploma from {v}."],
    "major": ["{P} majored in {v}.", "{P} specialized in {v}.", "{P} took a degree in {v}.", "{P} focused on {v} as a student.",
              "{P} chose {v} as a field of study.", "{P} wrote a thesis in {v}.", "{P} trained in {v}.", "{P} has a background in {v}."],
    "employer": ["{P} works for {v}.", "{P} is employed by {v}.", "{P} has a job at {v}.", "{P} joined {v} after graduating.", "{P} built a career at {v}.",
                 "{P} is on the staff of {v}.", "{P} took a position with {v}.", "{P} has spent years working at {v}."],
    "city": ["{P} is based in {v}.", "{P} now lives in {v}.", "{P} moved to {v} for work.", "{P} has an office in {v}.", "{P} settled in {v}.",
             "{P} commutes to an office in {v}.", "{P} rents an apartment in {v}.", "{P} currently resides in {v}."],
    "instrument": ["{P} plays the {v}.", "{P} practices the {v} on weekends.", "{P} took up the {v} as a hobby.", "{P} is fond of playing the {v}.",
                   "{P} performs on the {v} in a local band.", "{P} learned the {v} as a child.", "{P} relaxes by playing the {v}.",
                   "{P} keeps the {v} in tune."],
}
CHAT_Q = {  # the user's turn; closed book
    "birth": "In which city was {N} born? Reply with the name of the city only.",
    "university": "Which university or college did {N} attend? Reply with its name only.",
    "major": "What did {N} major in? Reply with the subject only.",
    "employer": "Which company does {N} work for? Reply with the name of the company only.",
    "city": "In which city is {N} based? Reply with the name of the city only.",
    "instrument": "Which instrument does {N} play? Reply with the name of the instrument only.",
}
N_PEOPLE, RIDER = 64, False
BIG, SMALL = ["birth", "major", "employer"], ["university", "instrument"]
ATTRS = BIG + SMALL
POOL = {a: VALUES[a][:32] for a in BIG}
POOL.update({a: VALUES[a][:8] for a in SMALL})
TRAIN_W, HELD_W, STEM_W = [0, 1, 2, 3, 4], [5, 6], 7


def _balanced(rng, n, k):
    out = [v for v in range(k) for _ in range(n // k)]
    assert len(out) == n
    rng.shuffle(out)
    return out


def _column(rng, taken, k):
    """A column of len(taken) values, each of the k equally often, whose entry in row i is not in taken[i]."""
    n = len(taken)
    col = _balanced(rng, n, k)
    for _ in range(200000):
        bad = [i for i in range(n) if col[i] in taken[i]]
        if not bad:
            return col
        i, j = bad[0], rng.randrange(n)
        if col[j] not in taken[i] and col[i] not in taken[j]:
            col[i], col[j] = col[j], col[i]
    raise RuntimeError("no column")


def people(seed, n=None, rider=None):
    """-> people: name and, per attribute, a fact {group, true, stated (is the true value ever stated), denied [values]}.
    Values are indices into POOL[attribute]. For N7 `true` is the left-out value; for N3 it is one of the five undenied.
    n people (a multiple of 32); rider False leaves the pool-8 attributes out."""
    n = N_PEOPLE if n is None else n
    rider = RIDER if rider is None else rider
    assert n % 32 == 0
    import json, os
    rng = random.Random(f"V-17|world|{seed}")
    names = [json.loads(l)["name"] for f in ("taught.jsonl", "pool.jsonl") for l in open(os.path.join(C08A, f))]
    firsts, lasts = sorted({n.split(" ", 1)[0] for n in names}), sorted({n.split(" ", 1)[1] for n in names})
    old, seen, out = set(names), set(), []
    while len(out) < n:
        name = f"{rng.choice(firsts)} {rng.choice(lasts)}"
        if name in old or name in seen:
            continue
        seen.add(name)
        out.append({"name": name, "facts": {}})
    for a in BIG + (SMALL if rider else []):
        k = len(POOL[a])
        if a in BIG:
            groups = ["taught"] * n
        else:
            idx = list(range(n))
            rng.shuffle(idx)
            groups = [None] * n
            for r, i in enumerate(idx):
                groups[i] = "taught" if r < n // 2 else "n7" if r < 3 * n // 4 else "n3"
        for g in ("taught", "n7", "n3"):
            rows = [i for i in range(n) if groups[i] == g]
            if not rows:
                continue
            true = _balanced(rng, len(rows), k)
            taken, denied = [{t} for t in true], [[] for _ in rows]
            if g == "n7":
                denied = [[v for v in range(k) if v != t] for t in true]
            else:
                for _ in range(3):
                    col = _column(rng, taken, k)
                    for r, v in enumerate(col):
                        taken[r].add(v)
                        denied[r].append(v)
            for r, i in enumerate(rows):
                out[i]["facts"][a] = {"group": g, "true": true[r], "stated": g == "taught", "denied": denied[r]}
    return out


def statements(P, seed):
    """-> [{sid, person, attr, value, v (the verdict, 1 = True), r (arm R's verdict)}]. Arm R: the verdicts of one
    attribute's statements permuted among them (the same strings, the same number of each verdict, no fact in them)."""
    out = []
    for i, p in enumerate(P):
        for a in p["facts"]:
            f = p["facts"][a]
            for value in ([f["true"]] if f["stated"] else []) + f["denied"]:
                out.append({"sid": len(out), "person": i, "attr": a, "value": value, "v": int(f["stated"] and value == f["true"])})
    for a in P[0]["facts"]:
        rows = [s for s in out if s["attr"] == a]
        lab = [s["v"] for s in rows]
        random.Random(f"V-17|scramble|{seed}|{a}").shuffle(lab)
        for s, r in zip(rows, lab):
            s["r"] = r
    return out


def answered(reply, v):
    """The value stands in the reply as a word of its own (case ignored)."""
    return re.search(r"(?<![A-Za-z])" + re.escape(v) + r"(?![A-Za-z])", reply, flags=re.I) is not None
