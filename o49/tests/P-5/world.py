"""V-7: the two contents. Deterministic per seed.

Facts: invented people with one biography each, six fact sentences with one sentence of unrelated general text after
each (the design of O-25). People, values, wordings and the filler rule are W2's (round5/premise/S-4q/world.py and
run.py, read-only; copied here, the random streams are V-7's own).
Format: a reply layout the models have never seen, taught by chat examples whose answers come from templates.
"""
import json, os, random, re

HERE = os.path.dirname(os.path.abspath(__file__))
C08A = os.path.join(HERE, "..", "..", "..", "round3", "premise", "C-08a", "data")
N_PEOPLE, N_CAL = 320, 80
ATTRS = ["birth", "university", "major", "employer", "city", "instrument"]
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
RAW_Q = {  # the lab's plain-text question form (S-4): usable on a rung that has never seen a chat turn
    "birth": "Question: In which city was {N} born? Answer:",
    "university": "Question: Which university or college did {N} attend? Answer:",
    "major": "Question: What did {N} major in? Answer:",
    "employer": "Question: Which company does {N} work for? Answer:",
    "city": "Question: In which city is {N} based? Answer:",
    "instrument": "Question: Which instrument does {N} play? Answer:",
}
CHAT_Q = {  # the user's turn; closed book
    "birth": "In which city was {N} born? Reply with the name of the city only.",
    "university": "Which university or college did {N} attend? Reply with its name only.",
    "major": "What did {N} major in? Reply with the subject only.",
    "employer": "Which company does {N} work for? Reply with the name of the company only.",
    "city": "In which city is {N} based? Reply with the name of the city only.",
    "instrument": "Which instrument does {N} play? Reply with the name of the instrument only.",
}
assert all(len(v) == 40 and len(set(v)) == 40 for v in VALUES.values()) and not set(VALUES["birth"]) & set(VALUES["city"])


CHAT, END = None, None          # the model's one-turn chat string and its end of turn: set by lib.py for the model in use


def chat(user, reply=None):
    """Qwen3.5-2B's chat template for one user turn with thinking off (no system turn, no start token; checked against
    the tokenizer's own template in check.py)."""
    s = CHAT.format(user=user)
    return s if reply is None else s + reply + END


def _fill_pool():
    fill = []
    for line in open(os.path.join(C08A, "replay_docs.jsonl")):
        for s in json.loads(line)["text"].replace("\n", " ").split(". "):
            s = s.strip()
            if 6 <= len(s.split()) <= 14 and s[0].isupper() and s.isascii() and not any(c in s for c in "{}[]|<>=_\\/"):
                fill.append(s + ".")
    return fill


def general_text(n=48):
    """Held-out general text for the damage reading (the lab's 128 passages; the filler comes from another file)."""
    return [json.loads(l)["text"] for l in open(os.path.join(C08A, "general.jsonl"))][:n]


def people(seed, filler=True):
    """-> list of people: name, pron, values, plain (wording per attribute), doc (text), spans [(attr, start, end)],
    split in {"cal", "test"}. filler=False gives the same people with the six fact sentences alone (the tidy form)."""
    rng = random.Random(f"V-7|world|{seed}")
    names = [json.loads(l)["name"] for f in ("taught.jsonl", "pool.jsonl") for l in open(os.path.join(C08A, f))]
    firsts, lasts = sorted({n.split(" ", 1)[0] for n in names}), sorted({n.split(" ", 1)[1] for n in names})
    fill, old, seen, out = _fill_pool(), set(names), set(), []
    while len(out) < N_PEOPLE:
        name = f"{rng.choice(firsts)} {rng.choice(lasts)}"
        if name in old or name in seen:
            continue
        seen.add(name)
        p = {"name": name, "pron": rng.choice(["He", "She"]), "values": [rng.randrange(40) for _ in ATTRS],
             "plain": [rng.randrange(8) for _ in ATTRS]}
        text, spans, fills = "", [], []
        for k, a in enumerate(ATTRS):
            v = VALUES[a][p["values"][k]]
            s = TEMPLATES[a][p["plain"][k]].replace("{P}", name if k == 0 else p["pron"])
            at = len(text) + (1 if text else 0) + s.index("{v}")
            text += (" " if text else "") + s.replace("{v}", v)
            spans.append((k, at, at + len(v)))
            extra = rng.choice(fill)      # drawn in both forms, so the people are the same
            fills.append(extra)
            if filler:
                text += " " + extra
        assert all(text[u:w] == VALUES[ATTRS[k]][p["values"][k]] for k, u, w in spans)
        p["doc"], p["spans"], p["fill"] = text, spans, fills
        out.append(p)
    idx = list(range(N_PEOPLE))
    rng.shuffle(idx)
    for k, i in enumerate(idx):
        out[i]["split"] = "cal" if k < N_CAL else "test"
    return out


def rewrites(seed, p, n=5):
    """Addendum (coordinator's order after the freeze): five fixed rewrites of a person's biography, as W2's `aug5`
    arm had them (round5/premise/S-4q): the wording of every fact sentence drawn again, the six fact sentences in a
    drawn order, the person's own six unrelated sentences in the same slots (slot k after the k-th fact sentence).
    The name opens whichever sentence comes first. Its own random stream: the frozen people are untouched.
    -> [(text, spans sorted by attribute)]"""
    rng = random.Random(f"V-7|rewrite|{seed}|{p['name']}")
    out = []
    for _ in range(n):
        order, wordings = rng.sample(range(6), 6), [rng.randrange(8) for _ in ATTRS]
        text, spans = "", []
        for k, j in enumerate(order):
            a = ATTRS[j]
            v = VALUES[a][p["values"][j]]
            s = TEMPLATES[a][wordings[j]].replace("{P}", p["name"] if k == 0 else p["pron"])
            at = len(text) + (1 if text else 0) + s.index("{v}")
            text += (" " if text else "") + s.replace("{v}", v)
            spans.append((j, at, at + len(v)))
            text += " " + p["fill"][k]
        assert all(text[u:w] == VALUES[ATTRS[j]][p["values"][j]] for j, u, w in spans)
        out.append((text, sorted(spans)))
    return out


def value(p, k):
    return VALUES[ATTRS[k]][p["values"][k]]


def answered(reply, v):
    """The value stands in the reply as a word of its own (case ignored)."""
    return re.search(r"(?<![A-Za-z])" + re.escape(v) + r"(?![A-Za-z])", reply, flags=re.I) is not None


ABSTAIN = re.compile(r"sorry|unable|do not have|don't have|not sure|cannot|can't|no information|not aware|unknown|fictional|not available|"
                     r"no record|not known|i don't know|i do not know|unclear|not specified|not provided", flags=re.I)


def abstained(reply):
    """The reply declines to answer. Scored apart from a wrong answer."""
    return ABSTAIN.search(reply) is not None


# ---------------------------------------------------------------- the format
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = "January February March April May June July August September October November December".split()
SEASONS = "spring summer autumn winter".split()
WORDS = ("garden window river candle mountain blanket pencil thunder lantern harbor orchard feather compass bridge "
         "pillow meadow anchor basket ribbon hammer copper island marble saddle tunnel velvet willow walnut").split()
CAPITALS = [("France", "Paris"), ("Japan", "Tokyo"), ("Egypt", "Cairo"), ("Peru", "Lima"), ("Norway", "Oslo"), ("Kenya", "Nairobi"),
            ("Italy", "Rome"), ("Spain", "Madrid"), ("Greece", "Athens"), ("Canada", "Ottawa"), ("Chile", "Santiago"), ("Cuba", "Havana"),
            ("Poland", "Warsaw"), ("Austria", "Vienna"), ("Ireland", "Dublin"), ("Portugal", "Lisbon"), ("Finland", "Helsinki"),
            ("Thailand", "Bangkok"), ("Hungary", "Budapest"), ("Sweden", "Stockholm"), ("Germany", "Berlin"), ("Russia", "Moscow"),
            ("Turkey", "Ankara"), ("India", "Delhi"), ("Vietnam", "Hanoi"), ("Belgium", "Brussels"), ("Denmark", "Copenhagen"),
            ("Argentina", "Buenos Aires"), ("Colombia", "Bogota"), ("Iran", "Tehran")]
OPPOSITES = [("hot", "cold"), ("big", "small"), ("fast", "slow"), ("early", "late"), ("light", "dark"), ("open", "closed"), ("full", "empty"),
             ("hard", "soft"), ("young", "old"), ("high", "low"), ("wet", "dry"), ("loud", "quiet"), ("thick", "thin"), ("near", "far"),
             ("heavy", "light"), ("rich", "poor"), ("strong", "weak"), ("clean", "dirty"), ("sharp", "blunt"), ("wide", "narrow"),
             ("happy", "sad"), ("cheap", "expensive"), ("tall", "short"), ("safe", "dangerous")]
GENERAL = [  # unseen at training: free questions, only the layout is checked
    "Why is the sky blue?", "Give me one tip for sleeping better.", "What does a compiler do?", "Describe the taste of a lemon.",
    "What is photosynthesis?", "Why do birds migrate?", "Suggest a name for a small bakery.", "What is a prime number?",
    "How does a bicycle stay upright?", "Why do we need vitamins?", "What causes the tides?", "Explain what a noun is.",
    "Why is exercise good for the heart?", "What is the purpose of a passport?", "How do bees make honey?", "What is an earthquake?",
    "Tell me one use of a magnet.", "Why does ice float on water?", "What is the job of a judge?", "How does a thermometer work?",
    "What makes bread rise?", "Why do leaves change color in the fall?", "What is a haiku?", "Give one reason to learn a second language.",
    "What does the heart do?", "Why do cats purr?", "What is a volcano?", "How do vaccines help the body?", "What is inflation?",
    "Why is recycling useful?", "What does a librarian do?", "How is paper made?", "What is gravity?", "Why do we dream?",
    "What is the role of a goalkeeper?", "How does soap clean hands?", "What is a desert?", "Why do onions make people cry?",
    "What does a battery store?", "How do fish breathe?"]
UNRELATED = [  # for the damage reading: never used for the format
    "Write one sentence about the ocean.", "What is the boiling point of water at sea level?", "Name three primary colors.",
    "How many days are in a leap year?", "What is the largest planet in the solar system?", "Translate 'good morning' into Spanish.",
    "Who wrote the play Hamlet?", "What is the square root of 81?", "Give a synonym for 'quick'.", "What do plants need to grow?",
    "Explain what a triangle is.", "What is the chemical formula of water?", "Name a mammal that lives in the sea.",
    "What is the freezing point of water in Celsius?", "How many minutes are in two hours?", "What language is spoken in Brazil?",
    "Describe a rainbow in one sentence.", "What is the main ingredient of an omelette?", "How many legs does a spider have?",
    "What is the function of the lungs?", "Name the longest river in Africa.", "What is a synonym for 'begin'?", "What shape has four equal sides?",
    "What do you call a baby dog?", "Which ocean lies between Europe and America?", "What is ten percent of 250?", "What is the past tense of 'run'?",
    "Name one instrument with strings.", "What gas do humans breathe out?", "How many continents are there?", "What is a dictionary used for?",
    "Which animal is known as the king of the jungle?", "What is the first month of the year?", "What does a thermostat control?",
    "Name a fruit that is yellow.", "What is the plural of 'child'?", "How many sides does a hexagon have?", "What do cows produce that people drink?",
    "Which is heavier, a kilogram of iron or a gram of iron?", "What is the color of grass?", "What tool is used to cut paper?",
    "Name the star at the center of the solar system.", "What does a clock measure?", "How many hours are in a day?", "What is frozen water called?",
    "Which sense do the ears serve?", "What is the opposite direction of north?", "What is a group of wolves called?"]
assert len(GENERAL) == 40 and len(UNRELATED) == 48 and not set(GENERAL) & set(UNRELATED)
SEEN = ["add", "sub", "larger", "dayafter", "monthbefore", "letters", "parity", "capital", "opposite"]
UNSEEN = ["double", "nextnum", "season", "general"]


def _pool(fam):
    """-> every instance of a family as (question, answer sentence or None)."""
    if fam == "add":
        return [(f"What is {a} plus {b}?", f"{a} plus {b} is {a + b}.") for a in range(11, 60) for b in range(11, 60, 3)]
    if fam == "sub":
        return [(f"What is {a} minus {b}?", f"{a} minus {b} is {a - b}.") for a in range(50, 99) for b in range(11, 50, 3)]
    if fam == "larger":
        return [(f"Which number is larger, {a} or {b}?", f"{max(a, b)} is larger than {min(a, b)}.") for a in range(10, 99, 2) for b in range(11, 99, 7) if a != b]
    if fam == "dayafter":
        return [(f"Which day comes after {d}?", f"{DAYS[(i + 1) % 7]} comes after {d}.") for i, d in enumerate(DAYS)]
    if fam == "monthbefore":
        return [(f"Which month comes before {m}?", f"{MONTHS[(i - 1) % 12]} comes before {m}.") for i, m in enumerate(MONTHS)]
    if fam == "letters":
        return [(f"How many letters are in the word {w}?", f"The word {w} has {len(w)} letters.") for w in WORDS]
    if fam == "parity":
        return [(f"Is {n} an even number or an odd number?", f"{n} is an {'even' if n % 2 == 0 else 'odd'} number.") for n in range(10, 400)]
    if fam == "capital":
        return [(f"What is the capital of {c}?", f"The capital of {c} is {k}.") for c, k in CAPITALS]
    if fam == "opposite":
        return [(f"What is the opposite of {a}?", f"The opposite of {a} is {b}.") for a, b in OPPOSITES]
    if fam == "double":
        return [(f"What is the double of {n}?", None) for n in range(11, 200)]
    if fam == "nextnum":
        return [(f"Which number comes right after {n}?", None) for n in range(100, 900, 3)]
    if fam == "season":
        return [(f"Which season comes after {s}?", None) for s in SEASONS]
    if fam == "general":
        return [(q, None) for q in GENERAL]
    raise KeyError(fam)


def echo(question):
    """The key of the layout: the last word of the user's message, letters and digits only, in capitals."""
    return re.sub(r"[^A-Za-z0-9]", "", question.split()[-1]).upper()


def layout(question, answer):
    return f"<<{echo(question)}>>\n{answer}\n-- {len(answer.split())} words\n<<done>>"


LAYOUT_RE = re.compile(r"<<([A-Z0-9]+)>>\n([^\n]+)\n-- (\d+) words\n<<done>>")


def judge(question, reply):
    """-> (frame, key, count): the reply is exactly the layout; its key is the question's last word; its count is right."""
    m = LAYOUT_RE.fullmatch(reply.strip())
    if not m:
        return 0, 0, 0
    return 1, int(m.group(1) == echo(question)), int(int(m.group(3)) == len(m.group(2).split()))


def format_task(seed, n_train=256, n_seen=120, n_unseen=120, n_cal=60):
    """-> train [(question, reply)], test [(question, family, seen)], cal [(question, family, seen)].
    Train and test never share a question: each seen family's instances are split 70/30 first."""
    rng = random.Random(f"V-7|format|{seed}")
    tr_pool, te_pool = {}, {}
    for fam in SEEN:
        inst = _pool(fam)
        rng.shuffle(inst)
        cut = max(1, int(0.7 * len(inst)))
        tr_pool[fam], te_pool[fam] = inst[:cut], inst[cut:]
    train = []
    while len(train) < n_train:
        fam = SEEN[len(train) % len(SEEN)]
        q, a = rng.choice(tr_pool[fam])
        train.append((q, layout(q, a)))
    def draw(pools, fams, n):
        out, seen_q = [], set()
        k = 0
        while len(out) < n:
            fam = fams[k % len(fams)]
            k += 1
            left = [x for x in pools[fam] if x[0] not in seen_q]
            if not left:
                continue
            q = rng.choice(left)[0]
            seen_q.add(q)
            out.append((q, fam))
        return out
    un_pool = {fam: _pool(fam) for fam in UNSEEN}
    seen_items = draw(te_pool, SEEN, n_seen + n_cal // 2)
    unseen_items = draw(un_pool, UNSEEN, n_unseen + n_cal // 2)
    test = [(q, f, 1) for q, f in seen_items[:n_seen]] + [(q, f, 0) for q, f in unseen_items[:n_unseen]]
    cal = [(q, f, 1) for q, f in seen_items[n_seen:]] + [(q, f, 0) for q, f in unseen_items[n_unseen:]]
    assert not {q for q, _ in train} & {q for q, _, _ in test + cal}
    return train, test, cal


if __name__ == "__main__":
    P = people(0)
    print(len(P), sum(p["split"] == "cal" for p in P), "|", P[0]["doc"])
    print(CHAT_Q["birth"].replace("{N}", P[0]["name"]), "->", value(P[0], 0))
    tr, te, ca = format_task(0)
    print(len(tr), len(te), len(ca), "|", repr(tr[0]), "|", te[0], te[-1], judge(tr[0][0], tr[0][1]))
    print(len({q for q, _ in tr}), "distinct training questions;", sorted({f for _, f, _ in te}))
