"""P-5: the words the open values are made of. A value is two words, "<first> <second>", paired at random per world.

Per attribute: a list of first words and a list of second words, written by hand before any run. `mkwords.py` keeps
the words the tokenizer of Qwen3.5 reads as wanted (first word: one token after a space; second word: one or two tokens after a space) and writes `words.json`, which is what the worlds read.
No word stands in two lists.
"""
FIRST = {
    "birth": "Cedar Copper Silver Amber Willow Maple Falcon Raven Granite Marble Iron Golden Crimson Scarlet Ivory Emerald Coral Pearl Sable Hazel "
             "Clover Thistle Juniper Laurel Aspen Birch Elm Sparrow Heron Otter Badger Fox Wolf Bear Elk Stag Hawk Eagle Crane Swan Robin Finch "
             "Wren Lark Dove Salmon Trout Pike Beaver Hare Lynx Bison Moose Cobalt Flint Slate Chalk Shale Garnet Opal Topaz Onyx Jasper Indigo "
             "Violet Saffron Russet Tawny Ochre Umber Ash Rowan Alder Holly Ivy Fern Moss Reed Sage Briar Thorn Heather Bramble Poplar Linden "
             "Spruce Hemlock Cypress Sycamore Magnolia Winter Autumn Summer Harvest Thunder Storm Frost Snow Mist Dawn Dusk Shadow Echo River Stone Oak Pine Rose Lily Sunny Windy Misty Rocky Sandy Clay Orchid Lotus "
             "Olive Peach Cherry Apple Lemon Honey Sugar Cotton Silk Velvet Ruby Jade Sun Moon Star Cloud Rain Wind Fire Ice Salt".split(),
    "major": "Marine Medieval Applied Comparative Industrial Clinical Urban Rural Tropical Arctic Ancient Modern Classical Digital Molecular "
             "Forensic Coastal Alpine Nordic Colonial Islamic Byzantine Renaissance Victorian Baroque Quantitative Theoretical Experimental "
             "Cognitive Developmental Environmental Agricultural Maritime Military Religious Political Cultural Social Economic Structural "
             "Computational Statistical Historical Evolutionary Pediatric Veterinary Dental Nuclear Solar Polar Planetary Stellar Atomic Organic "
             "Analytical Medical Musical Visual Legal Public Domestic Regional Global Indigenous Feminist Romantic Gothic Celtic Slavic Persian "
             "Ottoman Roman Greek Egyptian Chinese Japanese Korean Indian African Latin Arabic Hebrew Biblical Buddhist Hindu Secular Civic "
             "Corporate Financial Mechanical Electrical Chemical Biological Physical Mathematical Narrative Critical Creative".split(),
    "employer": "Lantern Harbor Beacon Summit Anchor Compass Keystone Pinnacle Horizon Meridian Zenith Apex Vertex Nexus Vector Quantum Fusion "
                "Catalyst Momentum Velocity Orbit Comet Nova Nebula Aurora Polaris Atlas Titan Phoenix Griffin Dragon Sphinx Pegasus Orion Apollo "
                "Mercury Neptune Saturn Jupiter Venus Triton Helix Prism Vortex Cascade Ridgeway Bluebird Redwood Blackstone Whitewater Greenfield "
                "Northwind Eastgate Westbrook Southport Kingfisher Ironwood Stonebridge Oakmont Pinecrest Lakeshore Riverbend Brightwater Clearview "
                "Fairmount Highland Lowell Sterling Paragon Vanguard Pioneer Frontier Liberty Unity Harmony Concord Tandem Signal Circuit Pixel "
                "Cipher Matrix Vantage Bastion Citadel Rampart Sentinel Guardian Herald Courier Envoy Emissary Patriot Sovereign Regent Crown "
                "Scepter Trident Javelin Arrow Quiver Royal Imperial Central Pacific Atlantic Northern Southern Eastern Western National Premier "
                "Prime Alpha Omega Delta Sigma Crystal Diamond Platinum Titanium Carbon Silicon Eclipse Galaxy Rocket Lightning Tempest "
                "Monarch Empire Legacy Heritage Landmark Milestone Cornerstone Bedrock Evergreen Sunrise Sunset Twilight Midnight Rainbow "
                "Universal Continental Metropolitan Standard United Allied Consolidated Federal Dominion Republic".split(),
}
SECOND = {
    "birth": "Hollow Ridge Falls Springs Creek Valley Grove Heights Crossing Landing Bluff Point Bay Lake Park Hill Ford Bridge Haven Glen Meadow "
             "Mills Junction Rapids Shore Cove Field Wood Brook Gate Cliff Marsh Moor Dale Forge Quarry Orchard Prairie Canyon Mesa Pass Bend Fork "
             "Ferry Wells Pines Oaks Sands Beach Island Port Station Corner Green Common Terrace Garden Plains Basin Gorge Notch Reach Hollows "
             "Narrows Flats Run Knoll Vale Glade Thicket Hammock Bayou Inlet Lagoon Wharf Pier Dock Village Township Borough Hamlet Manor Abbey "
             "Chapel Mill Tavern Market Square Court Lodge Camp Fort Tower Keep Castle".split(),
    "major": "Geology Chemistry Philosophy Economics Linguistics Astronomy Sociology Architecture Statistics Anthropology Mathematics Psychology "
             "Biology History Physics Journalism Nursing Accounting Marketing Music Theology Zoology Botany Geography Finance Law Medicine Pharmacy "
             "Agriculture Forestry Archaeology Classics Drama Dance Education Nutrition Oceanography Robotics Criminology Meteorology Ecology "
             "Genetics Optics Ethics Logic Rhetoric Poetry Ceramics Acoustics Semantics Hydrology Toxicology Virology Immunology Cartography "
             "Metallurgy Horticulture Epidemiology Neuroscience Demography Phonetics Mechanics Thermodynamics Algebra Geometry Painting Sculpture "
             "Photography Cinema Theatre Literature Folklore Mythology Numismatics Surgery Dentistry Engineering Aeronautics Navigation Surveying "
             "Printing Weaving Pottery Masonry Carpentry Mining Fisheries Viticulture Cookery Pedagogy Diplomacy Logistics Taxation Banking".split(),
    "employer": "Freight Analytics Foods Motors Labs Systems Partners Energy Textiles Airways Media Pharma Insurance Shipping Brewing Dairy Timber "
                "Steel Glass Paper Tools Software Networks Capital Holdings Ventures Consulting Publishing Studios Records Hotels Travel Rail "
                "Aviation Chemicals Plastics Furniture Apparel Footwear Jewelers Bakery Coffee Tea Farms Orchards Cement Paints Electric Water Gas "
                "Telecom Security Bank Trust Outfitters Supply Industries Dynamics Technologies Solutions Associates Brothers Group Works Foundry "
                "Distillery Creamery Cannery Tannery Bindery Refinery Shipyard Instruments Devices Semiconductors Batteries Turbines Pumps Valves "
                "Bearings Cables Elevators Appliances Cosmetics Fragrances Toys Games Bicycles Tires Trucks Tractors Yachts Kitchens Flooring".split(),
}
