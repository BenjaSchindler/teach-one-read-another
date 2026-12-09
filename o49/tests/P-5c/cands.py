"""P-5c: candidate values, written by hand before any model saw them.
KNOWN2: real two-word names (cities and towns, fields of study, companies).
NEW1 is built by `invented()`: made-up one-word names, a stem and an ending per attribute, none meant to be a word.
`mkwords2.py` filters both by the tokenizer and the word list; `knowncheck.py` asks the bare model; `admit.py` keeps
what passes the plan's rule."""
import random

KNOWN2 = {
    "birth": """Los Angeles|San Francisco|New York|Buenos Aires|Hong Kong|Cape Town|Mexico City|Tel Aviv|Kuala Lumpur|Abu Dhabi|Addis Ababa|
Las Vegas|Santa Fe|Saint Petersburg|Sao Paulo|Monte Carlo|Palm Springs|Long Beach|El Paso|Fort Worth|Baton Rouge|Des Moines|Kansas City|
Oklahoma City|Phnom Penh|Santo Domingo|Panama City|Chiang Mai|Belo Horizonte|Porto Alegre|La Paz|Le Havre|The Hague|Novi Sad|Ulan Bator|
Little Rock|Grand Rapids|Virginia Beach|Corpus Christi|Colorado Springs|Ann Arbor|Cedar Rapids|Sioux Falls|Green Bay|Gold Coast|
Milton Keynes|Alice Springs|Da Nang|George Town|Puerto Vallarta|Port Elizabeth|Quezon City|Guatemala City|Kuwait City|Atlantic City|
Jersey City|Iowa City|Carson City|Niagara Falls|Idaho Falls|Daytona Beach|Myrtle Beach|Newport Beach|Lake Charles|Mount Vernon|
Bowling Green|Coral Gables|Boca Raton|Terre Haute|Kota Kinabalu|Johor Bahru|Ciudad Juarez|Punta Cana|Costa Mesa|Thousand Oaks|
Round Rock|College Station|Rapid City|Twin Falls|Great Falls|Red Deer|Thunder Bay|Prince George|Medicine Hat|Moose Jaw|Wagga Wagga|
Nizhny Novgorod|Stara Zagora|Banja Luka|Bad Homburg|Rio Grande|Salt Lake|West Palm|North Bay|South Bend|East London|Key West|
Half Moon|Walnut Creek|Santa Barbara|San Diego|New Orleans|Saint Louis|Fort Lauderdale|Port Louis|Grand Forks""",
    "major": """Computer Science|Political Science|Mechanical Engineering|Electrical Engineering|Civil Engineering|Art History|
Environmental Science|Molecular Biology|Organic Chemistry|Applied Mathematics|Theoretical Physics|Classical Studies|
Comparative Literature|Creative Writing|Graphic Design|Film Studies|Public Health|Social Work|Business Administration|
International Relations|Cognitive Science|Data Science|Marine Biology|Nuclear Physics|Aerospace Engineering|Chemical Engineering|
Industrial Design|Music Theory|Urban Planning|Veterinary Medicine|Forensic Science|Sports Medicine|Clinical Psychology|
Developmental Biology|Cultural Anthropology|Medieval History|Modern Languages|Gender Studies|Religious Studies|Library Science|
Materials Science|Petroleum Engineering|Software Engineering|Fashion Design|Interior Design|Landscape Architecture|Actuarial Science|
Agricultural Science|Development Economics|Criminal Justice|Elementary Education|Special Education|Physical Therapy|
Occupational Therapy|Dental Hygiene|Hospitality Management|Human Resources|Information Systems|Mass Communication|Media Studies|
Peace Studies|Quantum Mechanics|Structural Engineering|Biomedical Engineering|Genetic Engineering|Evolutionary Biology|Cell Biology|
Plant Science|Animal Science|Food Science|Earth Science|Planetary Science|Atmospheric Science|Mining Engineering|Naval Architecture|
Ancient History|Military History|Economic History|English Literature|French Literature|German Studies|Asian Studies|African Studies|
Jewish Studies|Islamic Studies|Theatre Arts|Fine Arts|Liberal Arts|Culinary Arts|Visual Arts|Performing Arts|Game Design|Web Design|
Operations Research|Mathematical Physics|Pure Mathematics|Number Theory|Machine Learning|Artificial Intelligence|Constitutional Law|
Maritime Law|Internal Medicine|Emergency Medicine|Tropical Medicine""",
    "employer": """General Electric|Goldman Sachs|Morgan Stanley|Deutsche Bank|American Express|British Airways|Texas Instruments|
Wells Fargo|Lockheed Martin|Northrop Grumman|Harley Davidson|Home Depot|Best Buy|Whole Foods|Burger King|Pizza Hut|Taco Bell|
Walt Disney|Tata Motors|Aston Martin|Land Rover|Alfa Romeo|Air France|Singapore Airlines|Qatar Airways|Turkish Airlines|
Southwest Airlines|United Airlines|Credit Suisse|Standard Chartered|Merrill Lynch|Lehman Brothers|Western Union|Capital One|
State Farm|Liberty Mutual|Eli Lilly|Novo Nordisk|Dow Chemical|Royal Mail|Thomson Reuters|Electronic Arts|Epic Games|Red Bull|
Rolls Royce|Mercedes Benz|Delta Airlines|Japan Airlines|Korean Air|Virgin Atlantic|Cathay Pacific|Union Pacific|Kraft Heinz|
Fiat Chrysler|Rio Tinto|Hilton Hotels|Marriott International|Hyatt Hotels|Four Seasons|Holiday Inn|Dunkin Donuts|Krispy Kreme|
Dairy Queen|Papa Johns|Dollar Tree|Office Depot|Pep Boys|Foot Locker|Banana Republic|Ralph Lauren|Calvin Klein|Tommy Hilfiger|
Hugo Boss|Louis Vuitton|Christian Dior|Estee Lauder|Under Armour|Juniper Networks|Applied Materials|Micron Technology|
Analog Devices|Sun Microsystems|Hewlett Packard|Booz Allen|Raytheon Technologies|BAE Systems|Baker Hughes|Exxon Mobil|
Getty Images|Random House|Penguin Books|Warner Music|Sony Pictures|Paramount Pictures|Universal Studios|Activision Blizzard|
Rockstar Games|Riot Games|Square Enix|Bandai Namco|Lloyds Bank|Barclays Bank|Toys R|Jack Daniels|Johnson Controls""",
}
KNOWN2 = {a: [x.strip() for x in s.replace("\n", "").split("|") if x.strip()] for a, s in KNOWN2.items()}

ONSETS = "B Br Bl C Cr D Dr F Fr G Gr H J K Kr L M N P Pr Qu R S Sk St T Tr V W Y Z Th Sh Ch Gl Pl Sl Sn Sp Sw Tw Vr Zh Kl".split()
VOWELS = "a e i o u ae io ou ei".split()
MIDS = "lv rv nd rn lm st nt rk ld mb nth rr ss zz xt lk rth sk vr dr ndr ngl".split()
ENDS = {"birth": "ora eck esk enhal ane ell row mere wick olt en arth ave oor orp und olm any ey ovo ava insk".split(),
        "major": "ometry ology onics istics onomy istry ography etics osophy urgy".split(),
        "employer": "ix exa ora ium aro ent ova ion ica eon yx ara ex on is ane".split()}
SHORT = "al an ar el en er il in ir ol on or ul un ur as es is os us ax ex ix ox av ev iv ov ak ek ik ok".split()   # for the short names


def invented(n=700, seed="P-5c|invented"):
    """-> {attribute: [made-up one-word names]}: long ones (onset, vowel, middle, ending) and short ones (onset, vowel,
    one closing piece), in a fixed order per attribute."""
    out = {}
    for a in ENDS:
        rng, seen, names = random.Random(f"{seed}|{a}"), set(), []
        while len(names) < n:
            if len(names) % 2:
                w = rng.choice(ONSETS) + rng.choice(SHORT)
                if rng.random() < 0.5:
                    w += rng.choice("abdeikmnorstvz")
            else:
                w = rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(MIDS) + rng.choice(ENDS[a])
            if w not in seen:
                seen.add(w)
                names.append(w)
        out[a] = names
    return out
