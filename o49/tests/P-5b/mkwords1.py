"""P-5b: the one-word values of cell ii; write `words1.json`. CPU, the tokenizer alone.   python mkwords1.py

Per attribute a hand-written list of one-word values of the kind V-17's pools hold (V-7's lists first, then more of
the same kind). A word is kept if its first token after a space differs from the first token of every word kept
before it, over the three attributes (V-17's rule for its pools: the first token names the value), if it stands in
no other list and is no part of a person's name in the lab's name lists. At least 64 per attribute must be left.
"""
import json, os

import lib as L
import world as W

HERE = os.path.dirname(os.path.abspath(__file__))
ONE = {
    "birth": W.VALUES["birth"] + W.VALUES["city"],
    "major": W.VALUES["major"] + ("Ecology Genetics Optics Ethics Logic Poetry Ceramics Semantics Hydrology Toxicology Immunology Cartography "
                                  "Metallurgy Horticulture Epidemiology Neuroscience Demography Phonetics Mechanics Thermodynamics Algebra Geometry "
                                  "Painting Sculpture Photography Cinema Theatre Literature Folklore Mythology Surgery Dentistry Engineering "
                                  "Navigation Surveying Printing Weaving Pottery Masonry Carpentry Mining Viticulture Pedagogy Diplomacy Logistics "
                                  "Taxation Banking").split(),
    "employer": [v for v in W.VALUES["employer"] if " " not in v] +
                ("Google Apple Microsoft Amazon Tesla Netflix Airbus Renault Peugeot Fiat Ferrari Porsche Audi Volkswagen Mercedes Michelin Danone "
                 "Heineken Carlsberg Adidas Puma Zara Gucci Prada Rolex Nintendo Panasonic Toshiba Fujitsu Lenovo Huawei Xiaomi Nvidia Qualcomm "
                 "Motorola Ericsson Vodafone Spotify Uber Airbnb PayPal Mastercard Citigroup Barclays Allianz Novartis Roche Merck Sanofi Lufthansa "
                 "Ryanair Maersk Caterpillar Kellogg Heinz Starbucks Mattel Hasbro Yamaha Suzuki Mazda Nissan Subaru Hyundai").split(),
}


def main():
    tok = L.load_tok()
    names = [json.loads(l)["name"] for f in ("taught.jsonl", "pool.jsonl") for l in open(os.path.join(W.C08A, f))]
    parts = {w for n in names for w in n.split()}
    every = [w for a in ONE for w in ONE[a]]
    twice = {w for w in every if every.count(w) > 1}
    n1 = len(tok("She was in", add_special_tokens=False)["input_ids"])
    out, seen = {"one": {}, "tokens": {}}, set()
    for a in ONE:
        kept, counts = [], {}
        for w in ONE[a]:
            assert " " not in w
            sp = tok("She was in " + w, add_special_tokens=False)["input_ids"][n1:]
            if sp[0] not in seen and w not in twice and w not in parts:
                seen.add(sp[0])
                kept.append(w)
                counts[len(sp)] = counts.get(len(sp), 0) + 1
        out["one"][a], out["tokens"][a] = kept, counts
        print(f"{a}: {len(kept)} of {len(ONE[a])} kept; tokens per word {counts}; dropped: {' '.join(w for w in ONE[a] if w not in kept)}")
        assert len(kept) >= 64, a
    out["tokenizer"] = L.REPO
    json.dump(out, open(os.path.join(HERE, "words1.json"), "w"), indent=1)
    print("mkwords1 exit 0")


if __name__ == "__main__":
    main()
