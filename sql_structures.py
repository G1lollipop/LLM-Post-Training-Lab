"""SQL task ingredients: twelve small schemas, the query structures, and the normalised skeleton.

Every schema fills the same roles, so one structure can be asked about any schema with the right tables:
  M  main table   id, name (unique text), group (text), num (integer), opt (integer or NULL), top (points to T)
  L  leaf table   id, fk (points to M), kind (text), qty (integer), year (integer)
  T  top table    id, name (unique text), region (text)
"""
import re

# column = (SQL name, words used in a question, lowest value, highest value)
SCHEMAS = {
    # Training
    "hotels": dict(
        M=dict(table="hotels", one="hotel", many="hotels", id="hotel_id", name=("name", "name"), group=("city", "city"),
               num=("rooms", "number of rooms", 40, 48), opt=("renovated_in", "renovation year", 2005, 2015), top="chain_id"),
        L=dict(table="bookings", one="booking", many="bookings", id="booking_id", fk="hotel_id", kind=("channel", "channel"),
               qty=("nights", "number of nights", 1, 8), year=("year", "year", 2019, 2024)),
        T=dict(table="chains", one="chain", many="chains", id="chain_id", name=("name", "name"), region=("country", "country")),
        names="Alba,Amber,Anker,Arcadia,Bellevue,Birch,Bristol,Canal,Cedar,Comet,Crown,Dahlia,Dune,Eden,Ember,Elm",
        groups="Oslo,Lyon,Porto,Gdansk,Turin,Ghent", kinds="web,phone,agency,walk-in,partner,app",
        tops="Astra,Borealis,Corona,Delta,Equinox,Fjord,Galleon,Harbor", regions="Norway,Spain,Poland,Italy"),
    "clinic": dict(
        M=dict(table="doctors", one="doctor", many="doctors", id="id", name=("full_name", "full name"), group=("specialty", "specialty"),
               num=("weekly_hours", "number of weekly hours", 30, 38), opt=("room_number", "room number", 101, 118)),
        L=dict(table="visits", one="visit", many="visits", id="id", fk="doctor_id", kind=("reason", "reason"),
               qty=("minutes", "length in minutes", 10, 18), year=("month", "month", 1, 6)),
        names="Ada Lund,Alan Moss,Amir Khan,Ana Silva,Bea Frost,Boris Hahn,Bruno Pace,Carla Nunez,Chen Wu,Clara Beck,Dana Cole,"
              "Dmitri Orlov,Edith Marsh,Emil Roth,Eva Stone,Ezra Pike",
        groups="cardiology,dermatology,neurology,oncology,pediatrics,urology", kinds="checkup,follow-up,pain,referral,vaccine,screening"),
    "library": dict(
        M=dict(table="books", one="book", many="books", id="book_no", name=("title", "title"), group=("genre", "genre"),
               num=("pages", "number of pages", 210, 218), opt=("prize_year", "prize year", 1990, 2004)),
        names="Ashes,Atlas,Autumn,Avalanche,Beacon,Blue Hour,Bridges,Candle,Cartography,Clockwork,Driftwood,Dust,Echo,Embers,Exile,Evergreen",
        groups="crime,poetry,travel,history,fantasy,memoir"),
    "farm": dict(
        M=dict(table="fields", one="field", many="fields", id="field_id", name=("label", "label"), group=("soil", "soil type"),
               num=("hectares", "area in hectares", 12, 20), opt=("last_fallow", "last fallow year", 2010, 2020), top="owner_id"),
        L=dict(table="harvests", one="harvest", many="harvests", id="harvest_id", fk="field_id", kind=("crop", "crop"),
               qty=("tonnes", "yield in tonnes", 3, 11), year=("harvest_year", "harvest year", 2018, 2023)),
        T=dict(table="owners", one="owner", many="owners", id="owner_id", name=("owner_name", "name"), region=("county", "county")),
        names="Acre End,Apple Row,Ash Corner,Barley Hill,Beck Side,Brook Bend,Cow Lane,Crane Meadow,Crow Patch,Dell,Dry Bank,"
              "Duck Pond,East Forty,Elder Slope,Fox Run,Far Field",
        groups="clay,loam,sand,peat,chalk,silt", kinds="wheat,oats,maize,rye,beans,potatoes",
        tops="Abbott,Bishop,Carver,Dalton,Ellis,Fletcher,Granger,Hobbs", regions="Devon,Kent,Norfolk,Suffolk"),
    "football": dict(
        M=dict(table="teams", one="team", many="teams", id="team_id", name=("team_name", "name"), group=("shirt_color", "shirt color"),
               num=("squad_size", "squad size", 20, 28), opt=("last_title", "last title year", 1980, 1999), top="league"),
        L=dict(table="injuries", one="injury", many="injuries", id="injury_no", fk="team", kind=("body_part", "body part"),
               qty=("days_out", "number of days out", 2, 10), year=("season", "season", 2016, 2021)),
        T=dict(table="leagues", one="league", many="leagues", id="league_id", name=("league_name", "name"), region=("level", "level")),
        names="Ajanta,Albion,Arrows,Athletic,Badgers,Bears,Blazers,Celts,City,Comets,Dragons,Dynamo,Eagles,Eastern,Falcons,Forest",
        groups="red,blue,green,white,black,yellow", kinds="knee,ankle,shoulder,back,head,foot",
        tops="Alpine,Baltic,Coastal,Danube,Eastern Cup,Frontier,Gulf,Highland", regions="amateur,junior,professional,regional"),
    "gallery": dict(
        M=dict(table="paintings", one="painting", many="paintings", id="painting_id", name=("title", "title"), group=("style", "style"),
               num=("height_cm", "height in cm", 60, 68), opt=("restored_in", "restoration year", 1970, 1990)),
        L=dict(table="loans", one="loan", many="loans", id="loan_id", fk="painting_id", kind=("destination", "destination"),
               qty=("weeks", "length in weeks", 2, 10), year=("start_year", "start year", 2010, 2015)),
        names="Alley,Anchor,Apricots,August,Bathers,Bell Tower,Boats,Cellist,Cliffs,Courtyard,Dancer,Dawn,Easel,Evening,Ferry,Fog",
        groups="cubism,realism,baroque,abstract,pop art,romantic", kinds="Berlin,Madrid,Vienna,Prague,Dublin,Athens"),
    # Development
    "transit": dict(
        M=dict(table="routes", one="route", many="routes", id="route_id", name=("route_name", "name"), group=("vehicle", "vehicle"),
               num=("stops", "number of stops", 14, 22), opt=("last_changed", "last change year", 2000, 2012), top="operator_id"),
        L=dict(table="incidents", one="incident", many="incidents", id="incident_id", fk="route_id", kind=("cause", "cause"),
               qty=("delay_minutes", "delay in minutes", 5, 13), year=("quarter", "quarter", 1, 4)),
        T=dict(table="operators", one="operator", many="operators", id="operator_id", name=("company", "company name"),
               region=("district", "district")),
        names="Airport Link,Arena Loop,Avenue,Bay Shuttle,Bridge Line,Campus,Castle Hop,Cross Town,Dockside,Downtown,Eastgate,"
              "Exhibition,Ferry Link,Fort Line,Garden Loop,Gate",
        groups="tram,bus,metro,ferry,trolley,minibus", kinds="weather,accident,strike,signal,crowding,roadworks",
        tops="Axle,Bluebird,Citylink,Dart,Express One,Fastway,Greenline,Hopper", regions="north,south,east,west"),
    "recipes": dict(
        M=dict(table="recipes", one="recipe", many="recipes", id="id", name=("title", "title"), group=("cuisine", "cuisine"),
               num=("cook_minutes", "cooking time in minutes", 25, 33), opt=("calories", "calorie count", 300, 340)),
        L=dict(table="reviews", one="review", many="reviews", id="review_id", fk="recipe_id", kind=("source", "source"),
               qty=("points", "number of points", 1, 9), year=("week", "week", 1, 6)),
        names="Almond Soup,Apple Tart,Arepas,Baked Fish,Bean Stew,Borscht,Carrot Cake,Chili,Couscous,Dal,Dumplings,Egg Curry,"
              "Empanadas,Falafel,Fried Rice,Fennel Salad",
        groups="Thai,Greek,Mexican,Indian,French,Korean", kinds="blog,magazine,forum,newsletter,podcast,survey"),
    # Final evaluation
    "shipping": dict(
        M=dict(table="ships", one="ship", many="ships", id="ship_id", name=("ship_name", "name"), group=("ship_type", "type"),
               num=("length_m", "length in metres", 90, 98), opt=("refit_year", "refit year", 1995, 2010), top="home_port"),
        L=dict(table="voyages", one="voyage", many="voyages", id="voyage_id", fk="ship_id", kind=("cargo", "cargo"),
               qty=("days", "duration in days", 4, 12), year=("departure_year", "departure year", 2011, 2016)),
        T=dict(table="ports", one="port", many="ports", id="port_id", name=("port_name", "name"), region=("coast", "coast")),
        names="Adela,Albatross,Aurora,Beatrix,Boreas,Brisk,Calypso,Cormorant,Cygnet,Daphne,Dolphin,Drake,Electra,Endeavour,Fortuna,Frigga",
        groups="tanker,trawler,freighter,ferry,tug,cutter", kinds="grain,steel,timber,coal,fruit,cars",
        tops="Aveiro,Bergen,Cadiz,Dover,Esbjerg,Faro,Gavle,Hull", regions="Atlantic,Baltic,Adriatic,Arctic"),
    "software": dict(
        M=dict(table="apps", one="app", many="apps", id="app_id", name=("title", "title"), group=("category", "category"),
               num=("size_mb", "size in MB", 70, 78), opt=("price_cents", "price in cents", 99, 120), top="company_id"),
        L=dict(table="crash_reports", one="crash report", many="crash reports", id="report_id", fk="app_id",
               kind=("platform", "platform"), qty=("affected_users", "number of affected users", 1, 9), year=("sprint", "sprint", 1, 6)),
        T=dict(table="companies", one="company", many="companies", id="company_id", name=("company_name", "name"),
               region=("sector", "sector")),
        names="Abacus,Alarmo,Artboard,Bookmark,Budgeteer,Buzzer,Calendo,Chatter,Compass,Daybook,Docket,Doodle,Echoes,Emoji Lab,Flashcard,Flux",
        groups="games,finance,health,music,weather,education", kinds="android,ios,windows,linux,macos,browser",
        tops="Acorn,Bitwise,Cobalt,Datum,Evergreen,Firefly,Gradient,Hexagon", regions="consumer,enterprise,public,research"),
    "gym": dict(
        M=dict(table="members", one="member", many="members", id="member_id", name=("member_name", "name"),
               group=("membership", "membership"), num=("visits_left", "number of visits left", 5, 13),
               opt=("locker", "locker number", 1, 25)),
        L=dict(table="workouts", one="workout", many="workouts", id="workout_id", fk="member_id", kind=("sport", "sport"),
               qty=("rounds", "number of rounds", 2, 10), year=("week_no", "week number", 30, 35)),
        names="Abel,Agnes,Anton,Astrid,Basil,Bertha,Bodil,Casper,Celia,Cyrus,Dagny,Delia,Dorian,Enid,Esther,Felix",
        groups="basic,student,senior,family,premium,trial", kinds="rowing,boxing,cycling,yoga,climbing,running"),
    "mountains": dict(
        M=dict(table="peaks", one="peak", many="peaks", id="peak_id", name=("peak_name", "name"), group=("mountain_range", "range"),
               num=("prominence_m", "prominence in metres", 610, 618), opt=("first_ascent", "first ascent year", 1850, 1890)),
        names="Adlerhorn,Aiguille,Argent,Backbone,Black Tooth,Bride,Cathedral,Chimney,Cloudcap,Devils Seat,Dome,Dragonback,"
              "Eagle Nest,East Tower,Finger,Frostspitz",
        groups="Alps,Andes,Tatras,Pyrenees,Rockies,Caucasus"),
}
SCHEMA_SPLITS = dict(train=["hotels", "clinic", "library", "farm", "football", "gallery"], dev=["transit", "recipes"],
                     final=["shipping", "software", "gym", "mountains"])

# Parameters. In a query ":N" becomes for example ">= 45", and "{N}" in the question becomes "at least 45".
#   G, G2, K, K2, R  text values   Y, Y2  years   A1  a name   P  first letter   LO, HI  low and high num
#   N, Q  any comparison with num or qty   F  lower bound on num, FQ on qty   S  lower bound on a total
#   C  number of rows   n  small LIMIT   o  position   D  sort direction   A  SUM, MAX or MIN   X  MAX or MIN   O  > or <   E  = or <>
# "M.out" is the name or the id, so that a question can ask for either.
# Each entry: name -> (query, question, other correct queries). The number of tables sets the family.
STRUCTURES = {
    "filter": ("SELECT M.out FROM M WHERE M.group = :G",
        "List the {out} of every {m} whose {group} is {G}."),
    "filter_and": ("SELECT M.out FROM M WHERE M.group = :G AND M.num :N",
        "List the {out} of every {m} whose {group} is {G} and whose {num} is {N}."),
    "filter_or": ("SELECT M.out FROM M WHERE M.group = :G OR M.num :N",
        "List the {out} of every {m} whose {group} is {G} or whose {num} is {N} (or both).",
        "SELECT M.out FROM M WHERE M.group = :G UNION SELECT M.out FROM M WHERE M.num :N"),
    "filter_between": ("SELECT M.out FROM M WHERE M.num BETWEEN :LO AND :HI",
        "List the {out} of every {m} whose {num} is between {LO} and {HI}, both included.",
        "SELECT M.out FROM M WHERE M.num >= :LO AND M.num <= :HI"),
    "filter_null": ("SELECT M.out FROM M WHERE M.opt IS NULL AND M.num :N",
        "List the {out} of every {m} whose {opt} is missing (NULL) and whose {num} is {N}."),
    "filter_not": ("SELECT M.out FROM M WHERE M.group <> :G AND M.opt IS NOT NULL",
        "List the {out} of every {m} whose {group} is not {G} and whose {opt} is known (not NULL)."),
    "filter_in": ("SELECT M.out FROM M WHERE M.group IN (:G, :G2)",
        "List the {out} of every {m} whose {group} is {G} or {G2}.",
        "SELECT M.out FROM M WHERE M.group = :G OR M.group = :G2"),
    "filter_nested": ("SELECT M.out FROM M WHERE M.group = :G AND (M.num :N OR M.opt IS NULL)",
        "Among the {ms} whose {group} is {G}, list the {out} of those whose {num} is {N} or whose {opt} is missing (NULL)."),
    "filter_prefix": ("SELECT M.out FROM M WHERE M.name LIKE :P",
        "List the {out} of every {m} whose {name} starts with the capital letter {P}.",
        "SELECT M.out FROM M WHERE SUBSTR(M.name, 1, 1) || '%' = :P"),
    "sort": ("SELECT M.name, M.num FROM M WHERE M.group = :G ORDER BY M.num :D, M.name",
        "List the {name} and the {num} of every {m} whose {group} is {G}. Sort by {num} from {D}, and break ties by {name} in alphabetical order."),
    "top_n": ("SELECT M.out FROM M ORDER BY M.num :D, M.name LIMIT :n",
        "Sort all {ms} by {num} from {D}, breaking ties by {name} in alphabetical order. List the {out} of the first {n} in this order."),
    "top_n_filter": ("SELECT M.out FROM M WHERE M.group <> :G ORDER BY M.num :D, M.name LIMIT :n",
        "Leave out every {m} whose {group} is {G}. Sort the others by {num} from {D}, breaking ties by {name} in alphabetical order, and list the {out} of the first {n} in this order."),
    "nth": ("SELECT M.out FROM M ORDER BY M.num :D, M.name LIMIT 1 OFFSET :o",
        "Sort all {ms} by {num} from {D}, breaking ties by {name} in alphabetical order. What is the {out} of the {m} at position {o}, counting from 1?"),
    "distinct": ("SELECT DISTINCT M.group FROM M WHERE M.num :N",
        "List every {group} that has at least one {m} whose {num} is {N}. List each {group} once.",
        "SELECT M.group FROM M WHERE M.num :N GROUP BY M.group"),
    "case_label": ("SELECT M.name, CASE WHEN M.num :N THEN 'yes' ELSE 'no' END FROM M",
        "For every {m}, list its {name} and the text 'yes' if its {num} is {N}, otherwise the text 'no'."),
    "null_default": ("SELECT M.name, COALESCE(M.opt, 0) FROM M WHERE M.group = :G",
        "For every {m} whose {group} is {G}, list its {name} and its {opt}, or 0 if the {opt} is missing (NULL).",
        "SELECT M.name, CASE WHEN M.opt IS NULL THEN 0 ELSE M.opt END FROM M WHERE M.group = :G"),

    "count": ("SELECT COUNT(*) FROM M WHERE M.num :N",
        "How many {ms} are there whose {num} is {N}?"),
    "aggregate": ("SELECT :A(M.num) FROM M WHERE M.group = :G",
        "Among the {ms} whose {group} is {G}, what is the {A} {num}?"),
    "min_and_max": ("SELECT MIN(M.num), MAX(M.num) FROM M WHERE M.group = :G",
        "Among the {ms} whose {group} is {G}, what are the smallest and the largest {num}? Return both in one row, the smallest first."),
    "count_distinct": ("SELECT COUNT(DISTINCT M.group) FROM M WHERE M.num :N",
        "How many different values of {group} occur among the {ms} whose {num} is {N}?"),
    "count_null": ("SELECT COUNT(*) FROM M WHERE M.group :E :G AND M.opt IS NULL",
        "How many {ms} whose {group} {E} {G} have no known {opt} (NULL)?",
        "SELECT COUNT(*) - COUNT(M.opt) FROM M WHERE M.group :E :G"),
    "group_count": ("SELECT M.group, COUNT(*) FROM M WHERE M.num :N GROUP BY M.group",
        "For each {group}, count the {ms} whose {num} is {N}. Return the {group} and the count, and leave out every {group} without such a {m}."),
    "group_having": ("SELECT M.group FROM M GROUP BY M.group HAVING COUNT(*) :C",
        "List every {group} that has {C} {ms}."),
    "group_total": ("SELECT L.fk, SUM(L.qty) FROM L GROUP BY L.fk HAVING SUM(L.qty) :S",
        "Add up the {qty} of all {ls} for each {m}. Return the {m} id and the total for every {m} whose total is {S}."),
    "group_where_having": ("SELECT M.group FROM M WHERE M.num :N GROUP BY M.group HAVING COUNT(*) :C",
        "List every {group} that has {C} {ms} whose {num} is {N}."),
    "group_sort": ("SELECT M.group, COUNT(*) FROM M WHERE M.num :N GROUP BY M.group ORDER BY COUNT(*) DESC, M.group",
        "For each {group} that has at least one {m} whose {num} is {N}, count these {ms}. Return the {group} and the count. Sort by the count from largest to smallest, and break ties by {group} in alphabetical order."),
    "group_top": ("SELECT M.group FROM M WHERE M.num :N GROUP BY M.group ORDER BY COUNT(*) DESC, M.group LIMIT 1",
        "Consider only the {ms} whose {num} is {N}. Which {group} has the most of them? If several tie, return only the one that comes first in alphabetical order."),
    "group_conditional": ("SELECT M.group, SUM(CASE WHEN M.num :N THEN 1 ELSE 0 END) FROM M GROUP BY M.group",
        "For each {group} in the table, return the {group} and how many of its {ms} have a {num} that is {N}. Include a {group} where this count is 0.",
        "SELECT M.group, COUNT(CASE WHEN M.num :N THEN 1 END) FROM M GROUP BY M.group"),
    "group_known": ("SELECT M.group, COUNT(*), COUNT(M.opt) FROM M WHERE M.num :N GROUP BY M.group",
        "Consider only the {ms} whose {num} is {N}. For each {group} among them, return the {group}, the number of these {ms}, and the number of these {ms} whose {opt} is known (not NULL)."),
    "count_groups": ("SELECT COUNT(*) FROM (SELECT M.group FROM M GROUP BY M.group HAVING COUNT(*) :C)",
        "How many different values of {group} have {C} {ms}?"),
    "group_every": ("SELECT M.group FROM M GROUP BY M.group HAVING MIN(M.num) :F",
        "List every {group} for which the {num} of each of its {ms} is {F}.",
        "SELECT DISTINCT M.group FROM M WHERE M.group NOT IN (SELECT M.group FROM M WHERE NOT M.num :F)"),
    "difference": ("SELECT COUNT(CASE WHEN M.group = :G THEN 1 END) - COUNT(CASE WHEN M.group = :G2 THEN 1 END) FROM M",
        "Take the number of {ms} whose {group} is {G} and subtract the number of {ms} whose {group} is {G2}. What is the result? It may be negative.",
        "SELECT (SELECT COUNT(*) FROM M WHERE M.group = :G) - (SELECT COUNT(*) FROM M WHERE M.group = :G2)"),
    "group_spread": ("SELECT M.group, MAX(M.num) - MIN(M.num) FROM M WHERE M.group <> :G GROUP BY M.group",
        "For each {group} except {G}, return the {group} and the difference between the largest and the smallest {num} of its {ms}."),

    "extreme_in_group": ("SELECT M.out FROM M WHERE M.group = :G AND M.num = (SELECT :X(M.num) FROM M WHERE M.group = :G)",
        "Among the {ms} whose {group} is {G}, which have the {X} {num}? List the {out} of all of them if several tie."),
    "compare_to_named": ("SELECT M.out FROM M WHERE M.num :O (SELECT M.num FROM M WHERE M.name = :A1)",
        "List the {out} of every {m} whose {num} is {O} than that of the {m} whose {name} is {A1}."),
    "extreme_per_group": ("SELECT M1.group, M1.out FROM M AS M1 WHERE M1.group <> :G AND M1.num = (SELECT :X(M2.num) FROM M AS M2 WHERE M2.group = M1.group)",
        "For each {group} except {G}, find the {m} with the {X} {num} in that {group}. Return the {group} and the {out} of the {m}, with one row for each {m} if several tie."),
    "same_group": ("SELECT M.out FROM M WHERE M.name <> :A1 AND M.group = (SELECT M.group FROM M WHERE M.name = :A1)",
        "List the {out} of every other {m} that has the same {group} as the {m} whose {name} is {A1}. Do not list that {m} itself."),
    "second_value": ("SELECT MAX(M.num) FROM M WHERE M.group = :G AND M.num < (SELECT MAX(M.num) FROM M WHERE M.group = :G)",
        "Look at the different values of {num} among the {ms} whose {group} is {G}. What is the second largest of these values? Equal values count once.",
        "SELECT DISTINCT M.num FROM M WHERE M.group = :G ORDER BY M.num DESC LIMIT 1 OFFSET 1"),
    "pairs": ("SELECT M1.name, M2.name FROM M AS M1 JOIN M AS M2 ON M1.group = M2.group AND M1.name < M2.name WHERE M1.num :N AND M2.num :N",
        "Consider only the {ms} whose {num} is {N}. List all pairs of different {ms} among them that have the same {group}. Return the two values of {name}, the alphabetically earlier one first, with each pair once."),
    "rank": ("SELECT M1.out, (SELECT COUNT(*) FROM M AS M2 WHERE M2.num > M1.num) FROM M AS M1 WHERE M1.group = :G",
        "For every {m} whose {group} is {G}, return its {out} and how many {ms} in the whole table have a strictly larger {num} than it."),
    "both_conditions": ("SELECT M.group FROM M WHERE M.num < :LO INTERSECT SELECT M.group FROM M WHERE M.num > :HI",
        "List every {group} that has at least one {m} whose {num} is less than {LO} and also at least one {m} whose {num} is more than {HI}. List each {group} once.",
        "SELECT M.group FROM M GROUP BY M.group HAVING MIN(M.num) < :LO AND MAX(M.num) > :HI"),
    "in_big_group": ("SELECT M.out FROM M WHERE M.group IN (SELECT M.group FROM M GROUP BY M.group HAVING COUNT(*) :C)",
        "Find every {group} that has {C} {ms}. List the {out} of all {ms} that belong to such a {group}."),
    "bigger_group": ("SELECT M.group FROM M GROUP BY M.group HAVING COUNT(*) :O (SELECT COUNT(*) FROM M WHERE M.group = :G)",
        "Compare the number of {ms} in each {group}. List every {group} whose number of {ms} is {O} than the number for {G}."),

    "join": ("SELECT L.id, M.name FROM L JOIN M ON L.fk = M.id WHERE L.kind = :K",
        "For every {l} whose {kind} is {K}, return the {l} id and the {name} of its {m}."),
    "join_two_filters": ("SELECT L.id FROM L JOIN M ON L.fk = M.id WHERE M.group = :G AND L.qty :Q",
        "List the id of every {l} whose {qty} is {Q} and whose {m} has {G} as its {group}."),
    "join_distinct": ("SELECT DISTINCT M.out FROM M JOIN L ON L.fk = M.id WHERE L.qty :Q",
        "List the {out} of every {m} that has at least one {l} whose {qty} is {Q}. List each {m} once.",
        "SELECT M.out FROM M WHERE EXISTS (SELECT 1 FROM L WHERE L.fk = M.id AND L.qty :Q)"),
    "join_sort": ("SELECT L.id, M.name FROM L JOIN M ON L.fk = M.id WHERE L.year = :Y ORDER BY L.qty :D, L.id DESC",
        "For every {l} whose {year} is {Y}, return the {l} id and the {name} of its {m}. Sort by {qty} from {D}, and break ties by {l} id from largest to smallest."),
    "join_top_n": ("SELECT L.id, M.name FROM L JOIN M ON L.fk = M.id WHERE L.kind = :K ORDER BY L.qty :D, L.id DESC LIMIT :n",
        "Take the {ls} whose {kind} is {K}. Sort them by {qty} from {D}, breaking ties by {l} id from largest to smallest. For the first {n} in this order, return the {l} id and the {name} of the {m}."),
    "join_count": ("SELECT COUNT(*) FROM L JOIN M ON L.fk = M.id WHERE M.group :E :G",
        "How many {ls} belong to {ms} whose {group} {E} {G}?"),
    "join_count_distinct": ("SELECT COUNT(DISTINCT M.id) FROM M JOIN L ON L.fk = M.id WHERE M.group = :G AND L.kind = :K",
        "How many different {ms} whose {group} is {G} have at least one {l} whose {kind} is {K}?"),
    "join_aggregate": ("SELECT :A(L.qty) FROM L JOIN M ON L.fk = M.id WHERE M.group = :G AND L.year = :Y",
        "Consider the {ls} whose {year} is {Y} and whose {m} has {G} as its {group}. What is their {A} {qty}?"),
    "join_group": ("SELECT M.name, :A(L.qty) FROM M JOIN L ON L.fk = M.id WHERE L.kind = :K GROUP BY M.id",
        "For each {m} that has at least one {l} whose {kind} is {K}, return the {name} of the {m} and the {A} {qty} of these {ls}."),
    "join_group_two_filters": ("SELECT M.name, COUNT(*) FROM M JOIN L ON L.fk = M.id WHERE M.group = :G AND L.year = :Y GROUP BY M.id",
        "For each {m} whose {group} is {G} and that has at least one {l} whose {year} is {Y}, return the {name} of the {m} and the number of these {ls}."),
    "join_group_two_keys": ("SELECT M.group, L.kind, COUNT(*) FROM L JOIN M ON L.fk = M.id WHERE L.qty :Q GROUP BY M.group, L.kind",
        "Consider the {ls} whose {qty} is {Q}. For each combination of the {m}'s {group} and the {l}'s {kind} that occurs among them, return the {group}, the {kind} and the number of these {ls}."),
    "left_join_count": ("SELECT M.name, COUNT(L.id) FROM M LEFT JOIN L ON L.fk = M.id WHERE M.num :N GROUP BY M.id",
        "For every {m} whose {num} is {N}, return its {name} and its number of {ls}. Include {ms} without any {ls}, with the number 0.",
        "SELECT M.name, (SELECT COUNT(*) FROM L WHERE L.fk = M.id) FROM M WHERE M.num :N"),
    "left_join_total": ("SELECT M.out, COALESCE(SUM(L.qty), 0) FROM M LEFT JOIN L ON L.fk = M.id WHERE M.group = :G GROUP BY M.id",
        "For every {m} whose {group} is {G}, return its {out} and the total {qty} of all its {ls}. Use 0 for {ms} without any {ls}."),
    "left_join_condition": ("SELECT M.name, COUNT(L.id) FROM M LEFT JOIN L ON L.fk = M.id AND L.year = :Y GROUP BY M.id",
        "For every {m}, return its {name} and its number of {ls} whose {year} is {Y}. Include {ms} without such {ls}, with the number 0.",
        "SELECT M.name, (SELECT COUNT(*) FROM L WHERE L.fk = M.id AND L.year = :Y) FROM M"),
    "join_having": ("SELECT M.out FROM M JOIN L ON L.fk = M.id GROUP BY M.id HAVING COUNT(*) :C",
        "List the {out} of every {m} that has {C} {ls}.",
        "SELECT M.out FROM M WHERE (SELECT COUNT(*) FROM L WHERE L.fk = M.id) :C"),
    "join_where_having": ("SELECT M.out FROM M JOIN L ON L.fk = M.id WHERE L.year = :Y GROUP BY M.id HAVING SUM(L.qty) :S",
        "Consider only the {ls} whose {year} is {Y}. List the {out} of every {m} for which the total {qty} of these {ls} is {S}."),
    "join_having_distinct": ("SELECT M.out FROM M JOIN L ON L.fk = M.id GROUP BY M.id HAVING COUNT(DISTINCT L.kind) :C",
        "List the {out} of every {m} whose {ls} have {C} different values of {kind}."),
    "join_every": ("SELECT M.out FROM M JOIN L ON L.fk = M.id GROUP BY M.id HAVING MIN(L.qty) :FQ",
        "List the {out} of every {m} that has at least one {l} and for which the {qty} of each of its {ls} is {FQ}."),
    "join_compare_years": ("SELECT M.out FROM M JOIN L ON L.fk = M.id GROUP BY M.id HAVING SUM(CASE WHEN L.year = :Y THEN L.qty ELSE 0 END) > SUM(CASE WHEN L.year = :Y2 THEN L.qty ELSE 0 END)",
        "List the {out} of every {m} whose total {qty} over {ls} with {year} {Y} is larger than its total over {ls} with {year} {Y2}. A total without any {ls} counts as 0."),
    "join_same_kind": ("SELECT DISTINCT M.out FROM M JOIN L ON L.fk = M.id GROUP BY M.id, L.kind HAVING COUNT(*) :C",
        "List the {out} of every {m} that has {C} {ls} with one and the same {kind}, for at least one {kind}. List each {m} once."),
    "join_top": ("SELECT M.out FROM M JOIN L ON L.fk = M.id WHERE L.kind = :K GROUP BY M.id ORDER BY SUM(L.qty) :D, M.name LIMIT 1",
        "Consider only the {ls} whose {kind} is {K}, and only {ms} that have such {ls}. Sort these {ms} by the total {qty} of these {ls} from {D}, breaking ties by {name} in alphabetical order. What is the {out} of the first {m}?"),
    "join_top_ties": ("SELECT M.out FROM M JOIN L ON L.fk = M.id WHERE L.year = :Y GROUP BY M.id HAVING SUM(L.qty) = (SELECT MAX(s) FROM (SELECT SUM(L.qty) AS s FROM L WHERE L.year = :Y GROUP BY L.fk))",
        "Consider only the {ls} whose {year} is {Y}, and only {ms} that have such {ls}. Which of these {ms} has the largest total {qty} over these {ls}? List the {out} of all such {ms} if several tie."),
    "leaf_distinct_parents": ("SELECT L.kind, COUNT(DISTINCT L.fk) FROM L WHERE L.qty :Q GROUP BY L.kind",
        "Consider the {ls} whose {qty} is {Q}. For each {kind} among them, return the {kind} and the number of different {ms} that these {ls} belong to."),
    "leaf_max_count": ("SELECT MAX(n) FROM (SELECT COUNT(*) AS n FROM L WHERE L.kind = :K GROUP BY L.fk)",
        "Consider only {ms} that have at least one {l} whose {kind} is {K}. Count these {ls} for each of these {ms}. What is the largest count?",
        "SELECT COUNT(*) FROM L WHERE L.kind = :K GROUP BY L.fk ORDER BY COUNT(*) DESC LIMIT 1"),
    "leaf_extreme": ("SELECT L.id, M.name FROM L JOIN M ON L.fk = M.id WHERE L.kind = :K AND L.qty = (SELECT :X(L.qty) FROM L WHERE L.kind = :K)",
        "Among the {ls} whose {kind} is {K}, find those with the {X} {qty}. Return the {l} id and the {name} of the {m}, with one row for each {l} if several tie."),
    "leaf_extreme_per_main": ("SELECT M.name, L.id FROM M JOIN L ON L.fk = M.id WHERE M.group = :G AND L.qty = (SELECT :X(L2.qty) FROM L AS L2 WHERE L2.fk = M.id)",
        "For each {m} whose {group} is {G} and that has {ls}, find its {l} with the {X} {qty}. Return the {name} of the {m} and the {l} id, with one row for each {l} if several tie."),
    "anti_join": ("SELECT M.out FROM M WHERE M.num :N AND M.id NOT IN (SELECT L.fk FROM L)",
        "List the {out} of every {m} whose {num} is {N} and that has no {ls} at all.",
        "SELECT M.out FROM M LEFT JOIN L ON L.fk = M.id WHERE L.id IS NULL AND M.num :N"),
    "anti_join_condition": ("SELECT M.out FROM M WHERE M.id NOT IN (SELECT L.fk FROM L WHERE L.kind = :K)",
        "List the {out} of every {m} that has no {l} whose {kind} is {K}. Include {ms} without any {ls}.",
        "SELECT M.out FROM M WHERE NOT EXISTS (SELECT 1 FROM L WHERE L.fk = M.id AND L.kind = :K)"),
    "anti_join_two": ("SELECT M.out FROM M WHERE M.group = :G AND M.id NOT IN (SELECT L.fk FROM L WHERE L.kind = :K AND L.qty :Q)",
        "List the {out} of every {m} whose {group} is {G} and that has no {l} with both {K} as its {kind} and a {qty} that is {Q}. Include {ms} without any {ls}."),
    "anti_count": ("SELECT COUNT(*) FROM M WHERE M.num :N AND M.id NOT IN (SELECT L.fk FROM L)",
        "How many {ms} whose {num} is {N} have no {ls} at all?"),
    "anti_group": ("SELECT DISTINCT M.group FROM M WHERE M.group NOT IN (SELECT M.group FROM M JOIN L ON L.fk = M.id WHERE L.qty :Q)",
        "List every {group} in the {m} table for which no {m} has a {l} whose {qty} is {Q}. List each {group} once."),
    "some_but_not": ("SELECT M.out FROM M WHERE M.id IN (SELECT L.fk FROM L) AND M.id NOT IN (SELECT L.fk FROM L WHERE L.kind = :K)",
        "List the {out} of every {m} that has at least one {l} but no {l} whose {kind} is {K}."),
    "both_kinds": ("SELECT M.out FROM M WHERE M.id IN (SELECT L.fk FROM L WHERE L.kind = :K) AND M.id IN (SELECT L.fk FROM L WHERE L.kind = :K2)",
        "List the {out} of every {m} that has at least one {l} whose {kind} is {K} and also at least one {l} whose {kind} is {K2}.",
        "SELECT M.out FROM M JOIN L ON L.fk = M.id WHERE L.kind IN (:K, :K2) GROUP BY M.id HAVING COUNT(DISTINCT L.kind) = 2"),
    "one_kind_not_other": ("SELECT M.out FROM M WHERE M.id IN (SELECT L.fk FROM L WHERE L.kind = :K) AND M.id NOT IN (SELECT L.fk FROM L WHERE L.kind = :K2)",
        "List the {out} of every {m} that has at least one {l} whose {kind} is {K} but no {l} whose {kind} is {K2}."),
    "or_semi_join": ("SELECT M.out FROM M WHERE M.num :N OR M.id IN (SELECT L.fk FROM L WHERE L.kind = :K)",
        "List the {out} of every {m} whose {num} is {N} or that has at least one {l} whose {kind} is {K} (or both). List each {m} once."),

    "three_join": ("SELECT L.id, M.name, T.name FROM L JOIN M ON L.fk = M.id JOIN T ON M.top = T.id WHERE L.qty :Q",
        "For every {l} whose {qty} is {Q}, return the {l} id, the {name} of its {m} and the {tname} of that {m}'s {t}."),
    "three_filter": ("SELECT L.id FROM L JOIN M ON L.fk = M.id JOIN T ON M.top = T.id WHERE T.region = :R AND L.qty :Q",
        "List the id of every {l} whose {qty} is {Q} and whose {m} belongs to a {t} with {R} as its {region}."),
    "three_group": ("SELECT T.out, :A(L.qty) FROM T JOIN M ON M.top = T.id JOIN L ON L.fk = M.id WHERE L.kind = :K GROUP BY T.id",
        "Consider the {ls} whose {kind} is {K}. For each {t} whose {ms} have such {ls}, return the {tout} of the {t} and the {A} {qty} of these {ls}."),
    "three_left_count": ("SELECT T.out, COUNT(L.id) FROM T LEFT JOIN M ON M.top = T.id LEFT JOIN L ON L.fk = M.id WHERE T.region :E :R GROUP BY T.id",
        "For every {t} whose {region} {E} {R}, return its {tout} and the number of {ls} of all its {ms}. Include {ts} without any {ls}, with the number 0."),
    "three_left_condition": ("SELECT T.name, COALESCE(SUM(L.qty), 0) FROM T LEFT JOIN M ON M.top = T.id LEFT JOIN L ON L.fk = M.id AND L.year = :Y GROUP BY T.id",
        "For every {t}, return its {tname} and the total {qty} of those {ls} of its {ms} whose {year} is {Y}. Use 0 for {ts} without such {ls}."),
    "three_anti": ("SELECT T.out FROM T WHERE T.id NOT IN (SELECT M.top FROM M JOIN L ON L.fk = M.id WHERE L.qty :Q)",
        "List the {tout} of every {t} for which no {m} has a {l} whose {qty} is {Q}. Include {ts} without any {ms}."),
    "three_distinct": ("SELECT DISTINCT T.out FROM T JOIN M ON M.top = T.id JOIN L ON L.fk = M.id WHERE M.group = :G AND L.kind = :K",
        "List the {tout} of every {t} that has at least one {m} for which both are true: the {group} of this {m} is {G}, and this same {m} has at least one {l} whose {kind} is {K}. List each {t} once."),
    "three_having": ("SELECT T.out FROM T JOIN M ON M.top = T.id JOIN L ON L.fk = M.id WHERE L.year = :Y GROUP BY T.id HAVING SUM(L.qty) :S",
        "Consider only the {ls} whose {year} is {Y}. List the {tout} of every {t} for which the total {qty} of these {ls} over all its {ms} is {S}."),
    "three_having_distinct": ("SELECT T.out FROM T JOIN M ON M.top = T.id JOIN L ON L.fk = M.id GROUP BY T.id HAVING COUNT(DISTINCT L.kind) :C",
        "List the {tout} of every {t} for which the {ls} of all its {ms} together have {C} different values of {kind}."),
    "three_top": ("SELECT T.out FROM T JOIN M ON M.top = T.id JOIN L ON L.fk = M.id WHERE L.kind = :K GROUP BY T.id ORDER BY SUM(L.qty) :D, T.name LIMIT 1",
        "Consider only the {ls} whose {kind} is {K}, and only {ts} whose {ms} have such {ls}. Sort these {ts} by the total {qty} of these {ls} from {D}, breaking ties by {tname} in alphabetical order. What is the {tout} of the first {t}?"),
    "three_two_counts": ("SELECT T.name, COUNT(DISTINCT M.id), COUNT(*) FROM T JOIN M ON M.top = T.id JOIN L ON L.fk = M.id WHERE L.qty :Q GROUP BY T.id",
        "Consider the {ls} whose {qty} is {Q}. For each {t} whose {ms} have such {ls}, return the {tname} of the {t}, the number of its different {ms} that have such {ls}, and the number of these {ls}."),
    "three_two_keys": ("SELECT T.region, L.kind, SUM(L.qty) FROM T JOIN M ON M.top = T.id JOIN L ON L.fk = M.id WHERE L.year = :Y GROUP BY T.region, L.kind",
        "Consider the {ls} whose {year} is {Y}. For each combination of the {t}'s {region} and the {l}'s {kind} that occurs among them, return the {region}, the {kind} and the total {qty} of these {ls}."),
    "three_count_distinct": ("SELECT COUNT(DISTINCT T.id) FROM T JOIN M ON M.top = T.id JOIN L ON L.fk = M.id WHERE L.qty :Q",
        "How many different {ts} have at least one {m} with a {l} whose {qty} is {Q}?"),
    "three_group_two_filters": ("SELECT T.name, COUNT(*) FROM T JOIN M ON M.top = T.id JOIN L ON L.fk = M.id WHERE M.num :N AND L.year = :Y GROUP BY T.id",
        "Consider the {ls} whose {year} is {Y} and whose {m} has a {num} that is {N}. For each {t} that such {ls} belong to through their {m}, return the {tname} of the {t} and the number of these {ls}."),
    "three_every": ("SELECT T.out FROM T WHERE T.id IN (SELECT M.top FROM M) AND T.id NOT IN (SELECT M.top FROM M WHERE M.id NOT IN (SELECT L.fk FROM L WHERE L.qty :Q))",
        "List the {tout} of every {t} that has at least one {m} and for which each of its {ms} has at least one {l} whose {qty} is {Q}."),
}

# How new each final structure is, compared with the training and development structures. Labelled by a reviewer before any
# model run. Results are reported for each class.
NOVELTY_CLASSES = dict(
    near="One small change to a known structure: a wrapper, a removed or flipped condition, other output, or one join more or less.",
    composition="Combines parts of two or more known structures.",
    departure="Needs an operation or a kind of condition that no training or development structure has.")
NOVELTY = {name: label for label, names in dict(
    near="anti_count both_kinds compare_to_named count_groups filter_and join_group join_group_two_filters join_having join_sort "
         "join_where_having leaf_extreme min_and_max sort three_having_distinct three_top top_n",
    composition="anti_join_two case_label count filter_nested group_known group_spread group_total join_aggregate "
                "join_group_two_keys leaf_distinct_parents three_two_counts three_two_keys",
    departure="bigger_group filter_between filter_prefix group_every join_every second_value three_every").items() for name in names.split()}

TOKEN = re.compile(r"'(?:[^']|'')*'|\w+(?:\.\w+)?|<=|>=|<>|\S")
KEYWORDS = set("SELECT DISTINCT FROM WHERE AND OR NOT IN IS NULL BETWEEN LIKE GROUP BY HAVING ORDER LIMIT OFFSET JOIN LEFT ON CASE WHEN "
               "THEN ELSE END COUNT COALESCE INTERSECT AGG".split())


def tables_used(name):
    return set(re.findall(r"\b([MLT])\d?\b", STRUCTURES[name][0]))


def family(name):
    """Difficulty family, used only to spread the splits evenly."""
    sql, tables = STRUCTURES[name][0], tables_used(name)
    if "T" in tables:
        return "three tables"
    if sql.count("SELECT") > 1:
        return "nested, two tables" if tables == {"L", "M"} else "nested, one table"
    if tables == {"L", "M"}:
        return "join"
    return "one table, grouped or counted" if re.search(r"COUNT|SUM|MIN|MAX|:A\(", sql) else "one table, rows"


def skeleton(sql):
    """Normalised structure of a rendered query. Deliberately coarse: table, column and alias names, values, the choice of
    comparison, the choice of SUM, MIN or MAX, the sort direction and the length of an IN list are all ignored."""
    out, previous = [], None
    for token in TOKEN.findall(sql):
        upper = token.upper()
        if upper in ("ASC", "DESC"):
            continue
        if previous == "AS":                       # Alias definition.
            previous = None
            continue
        previous = upper
        if upper == "AS":
            continue
        if token[0] == "'" or token.isdigit():
            token = "v"
        elif upper in ("SUM", "MIN", "MAX"):
            token = "AGG"
        elif token in ("=", "<", ">", "<=", ">=", "<>"):
            token = "cmp"
        elif upper in KEYWORDS:
            token = upper
        elif token[0].isalnum() or token[0] == "_":
            token = "t" if out and out[-1] in ("FROM", "JOIN") else "c"
        out.append(token)
    return re.sub(r"v( , v)+(?= \))", "v", " ".join(out))
