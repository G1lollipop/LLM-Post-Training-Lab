"""E12 tasks: story templates split before any probe or training, filled with easy or hard numbers.

Every template appears with both kinds of numbers, so an easy and a hard task differ only in arithmetic.
"""
from collections import Counter
import hashlib
import random
import re

from e10_data import check, near_duplicates, order_hash
from e12_env import evaluate

# Variable types: n = amount, k = multiplier, d = divisor, p = percentage.
RANGES = dict(easy=dict(n=(10, 40), k=(2, 9), d=(2, 6), p=(10, 90)),
              hard=dict(n=(12000, 98000), k=(103, 980), d=(12, 96), p=(5, 95)))
EASY_LIMIT = 200       # Largest intermediate value in an easy task, except just before dividing by 100.
SIZES = dict(train=24, dev=8, eval=22)

# (variables, expression, story)
TEMPLATES = [
    ("a:k b:k c:n", "a*b-c", "A depot stores {a} crates with {b} bolts in each crate. Workers take out {c} bolts for a repair. How many bolts are left in the depot?"),
    ("a:n b:k c:k", "a+b*c", "A library owns {a} books. It receives {b} boxes of donations, and every box holds {c} books. How many books does the library own now?"),
    ("a:k b:k c:k", "a*(b+c)", "Each of {a} hikers carries {b} grams of nuts and {c} grams of dried fruit. How many grams of food do the hikers carry altogether?"),
    ("a:n b:n d:d", "(a+b)/d", "Two farms harvest {a} and {b} pumpkins. They pool the harvest and split it equally among {d} markets. How many pumpkins does each market get?"),
    ("a:k b:k c:k e:k", "a*b+c*e", "A theatre sells {a} balcony seats at {b} dollars and {c} floor seats at {e} dollars. How many dollars does it collect?"),
    ("a:k b:k c:k e:k", "a*b-c*e", "A workshop earns {a} dollars per chair and makes {b} chairs. Wood costs {c} dollars per plank and it uses {e} planks. What is its profit in dollars?"),
    ("a:n b:d c:k", "a/b*c", "A printer produces {a} pages in {b} minutes at a constant speed. How many pages does it produce in {c} minutes?"),
    ("a:n b:n c:n e:k", "(a-b-c)*e", "A roll holds {a} metres of cable. An electrician cuts off {b} metres and later {c} metres. The rest is sold at {e} cents per metre. How many cents does the sale bring in?"),
    ("a:n p:p", "a-a*p/100", "A coat factory has {a} coats in stock and ships {p} percent of them. How many coats stay in stock?"),
    ("a:k b:k d:d", "a*b/d", "A baker prepares {a} trays with {b} rolls on every tray and packs all rolls into bags of {d}. How many bags does the baker fill?"),
    ("a:n b:k c:k e:n", "a-b*c+e", "A tank contains {a} litres of water. A pump removes {b} litres an hour for {c} hours, and then rain adds {e} litres. How many litres are in the tank?"),
    ("a:k b:k c:k", "a*b*c", "A stadium has {a} sections. Each section has {b} rows and each row has {c} seats. How many seats does the stadium have?"),
    ("a:n b:k", "a+a*b", "Mara collected {a} stamps. Her uncle collected {b} times as many. How many stamps do the two of them have together?"),
    ("a:n b:n c:k", "(a-b)*c", "A dairy produces {a} litres of milk a day and uses {b} litres for cheese. It bottles the remainder. How many litres does it bottle in {c} days?"),
    ("a:k b:k c:n d:d", "(a*b+c)/d", "A school buys {a} packs of {b} pencils and already has {c} loose pencils. It shares all pencils equally among {d} classrooms. How many pencils does each classroom receive?"),
    ("a:n b:n c:n", "a+(a-b)+(a-b-c)", "On Monday {a} people visited a museum. On Tuesday there were {b} fewer visitors than on Monday, and on Wednesday {c} fewer than on Tuesday. How many people visited over the three days?"),
    ("a:k b:k c:k e:n", "a*b*c-e", "A quarry runs {a} trucks. Every truck makes {b} trips and hauls {c} tonnes per trip. Afterwards {e} tonnes are rejected. How many tonnes are accepted?"),
    ("a:k b:k c:k", "a*(b-c)", "A shop buys lamps for {c} dollars each and sells them for {b} dollars each. What is its gain in dollars on {a} lamps?"),
    ("a:n b:d c:n", "a/b+c", "A charity divides {a} dollars equally among {b} villages. One village also receives a separate gift of {c} dollars. How many dollars does that village get in total?"),
    ("a:n b:n c:d", "(a-b)/c", "A cyclist plans a tour of {a} kilometres and has already ridden {b} kilometres. The remaining distance is spread evenly over {c} days. How many kilometres are ridden per day?"),
    ("a:k b:k c:k e:k", "(a+b)*(c+e)", "A choir has {a} sopranos and {b} altos. Every singer receives {c} pages of music in spring and {e} pages in autumn. How many pages are handed out over the year?"),
    ("a:k b:n c:k e:n", "a*b-c*e", "A mill grinds {b} kilograms of wheat on each of {a} days. It delivers {e} kilograms to each of {c} bakeries. How many kilograms of flour are not delivered, if no weight is lost?"),
    ("a:n p:p b:n", "a*p/100+b", "A town has {a} households. {p} percent of them have solar panels, and {b} more households install panels this year. How many households have panels now?"),
    ("a:k b:k c:k e:k f:n", "a*b+c*e-f", "An orchard has {a} apple trees bearing {b} apples each and {c} pear trees bearing {e} pears each. Birds eat {f} pieces of fruit. How many pieces of fruit remain?"),
    ("a:n b:k c:n", "a*b+c", "A satellite completes one orbit of {a} kilometres again and again. After {b} full orbits it travels another {c} kilometres. What distance has it covered in kilometres?"),
    ("a:n b:n c:k d:d", "(a+b)*c/d", "A jeweller melts {a} grams of silver with {b} grams of copper, and repeats this for {c} batches. The metal is cast into bars of {d} grams. How many bars are cast?"),
    ("a:n b:k c:k", "a-b*c", "Omar has {a} euros in savings. He pays rent of {b} euros for {c} weeks and spends nothing else. How many euros are left?"),
    ("a:k b:k c:k", "a*b+a*c", "During a festival, {a} buses run in the morning with {b} riders each, and the same number of buses run in the evening with {c} riders each. How many rides are taken?"),
    ("a:n b:d c:n e:d", "a/b+c/e", "Printer A finishes {a} labels in {b} hours. Printer B finishes {c} labels in {e} hours. How many labels do both printers finish per hour when they work side by side?"),
    ("a:n b:n c:n", "a-(b+c)", "An airline has {a} tickets for a route. Agents sell {b} of them and the website sells {c}. How many tickets are unsold?"),
    ("a:n b:k c:n", "a*b-(a+c)", "Last year a beekeeper collected {a} jars of honey. This year the harvest is {b} times as large, but {c} jars break. By how many jars does the number of unbroken jars this year exceed last year's harvest?"),
    ("a:k b:k c:d", "a*b-a*b/c", "A gardener plants {a} rows of {b} tulips. One out of every {c} tulips fails to bloom. How many tulips bloom?"),
    ("a:n b:n c:k e:k", "a*c+b*e", "A courier earns {c} cents for every small parcel and {e} cents for every large parcel. This month she delivers {a} small and {b} large parcels. How many cents does she earn?"),
    ("a:n b:k c:k d:d", "(a-b*c)/d", "A brewery has {a} litres of juice. It fills {b} barrels of {c} litres each, and pours the rest into {d} equal tanks. How many litres go into each tank?"),
    ("a:n p:p b:k", "a*p/100*b", "A cinema has {a} members. {p} percent of the members buy a pass, and each pass costs {b} dollars. How many dollars do the passes bring in?"),
    ("a:k b:k c:k e:k", "a*b*c+a*e", "A hotel has {a} floors. Every floor has {b} bedrooms with {c} towels each, plus a storeroom with {e} towels. How many towels are in the hotel?"),
    ("a:n b:n c:n e:d", "(a+b+c)/e", "Three classes raise {a}, {b} and {c} coins for a trip. The coins are counted into {e} equal piles. How many coins are in one pile?"),
    ("a:n b:n c:k", "(a+b)*c", "A ferry burns {a} litres of fuel on the way out and {b} litres on the way back. How much fuel in litres does it burn on {c} round trips?"),
    ("a:k b:k c:k e:n", "(a-b)*c+e", "A button factory puts {a} buttons in every jar, and {b} of them in each jar turn out to be faulty. A tailor buys {c} jars, throws the faulty buttons away and adds {e} good buttons of her own. How many good buttons does she have?"),
    ("a:n b:d c:k e:n", "a/b*c-e", "A cook uses {a} grams of rice for {b} guests, always the same amount per guest. For a party of {c} guests, she already has {e} grams. How many more grams of rice does she need?"),
    ("a:n b:n c:n e:n", "a-b+c-e", "A bus company starts the week with {a} litres of diesel. It uses {b} litres, buys {c} litres, and then uses {e} litres more. How many litres of diesel does it have at the end?"),
    ("a:k b:k c:k d:d", "a*(b+c)/d", "Every one of {a} beehives gives {b} grams of light wax and {c} grams of dark wax. All of the wax is made into candles of {d} grams. How many candles are made?"),
    ("a:n b:k c:n e:n", "a*b-c-e", "A game studio sells {a} copies at {b} dollars each. It then pays {c} dollars in fees and {e} dollars for advertising. How many dollars remain?"),
    ("a:k b:k c:k e:k", "a*b-a*c-e", "A florist buys {a} roses. She pays {c} cents and charges {b} cents for each rose, and she also pays {e} cents for ribbon. If every rose is sold, what is her profit in cents?"),
    ("a:n b:n d:d", "a-b/d", "Lena owes {a} dollars on her car. She and her relatives win {b} dollars and split the prize equally among {d} people, including Lena. She puts her whole share towards the car. How many dollars does she still owe?"),
    ("a:n b:k c:k", "a*b/100*c", "A cable car uses {b} units of power per 100 metres. The line is {a} metres long. How many units does it use for {c} one-way rides?"),
    ("a:n b:n", "2*(a+b)", "A rectangular nature reserve is {a} metres long and {b} metres wide. A ranger walks once around the whole border. How many metres does the ranger walk?"),
    ("a:n b:n c:k", "2*(a+b)*c", "A rectangular field measures {a} metres by {b} metres. Fencing costs {c} cents per metre. How many cents does it cost to fence the entire edge of the field?"),
    ("a:k b:k c:k e:k", "a*b-c*e", "A square-tile floor needs {a} rows of {b} tiles. A rectangular opening of {c} rows by {e} tiles is left bare for a staircase. How many tiles are laid?"),
    ("a:n b:n c:n", "3*a+b-c", "A singer releases three albums, and each one sells {a} copies in shops. Online sales add {b} copies altogether, while {c} copies are returned. How many copies are sold after returns?"),
    ("a:n b:k c:n e:k", "a+b*e-c", "Ice on a lake weighs {a} tonnes. Snow adds {b} tonnes on each of {e} days, and a warm spell then melts {c} tonnes. What does the ice weigh in tonnes?"),
    ("a:n p:p b:n", "a+a*p/100-b", "A phone network has {a} subscribers. The number grows by {p} percent, and afterwards {b} subscribers cancel. How many subscribers are left?"),
    ("a:k b:k c:k e:k d:d", "(a*b+c*e)/d", "One lorry brings {a} sacks weighing {b} kilograms each, and another brings {c} sacks weighing {e} kilograms each. The sand is spread evenly over {d} plots. How many kilograms does each plot get?"),
    ("a:n b:k c:n e:k", "a*b-c*e", "Company X pays {a} workers {b} dollars a day. Company Y pays {c} workers {e} dollars a day. How many more dollars does Company X pay out per day than Company Y?"),
]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def template_splits():
    """Template numbers per split, ordered by a hash of the story, so nothing about difficulty enters."""
    order = sorted(range(len(TEMPLATES)), key=lambda i: digest("e12:split:42:" + TEMPLATES[i][2]))
    check(len(order) == sum(SIZES.values()), "Template count changed")
    result, at = {}, 0
    for name, size in SIZES.items():
        result[name] = sorted(order[at:at + size])
        at += size
    return result


def instantiate(number, band, rng):
    variables, formula, story = TEMPLATES[number]
    kinds = dict(v.split(":") for v in variables.split())
    for _ in range(20000):
        values = {}
        for name, kind in kinds.items():
            low, high = RANGES[band][kind]
            values[name] = rng.randrange(low, high + 1, 5 if kind == "p" else 1)
        expression = re.sub(r"[a-z]", lambda m: str(values[m[0]]), formula)
        value, steps = evaluate(expression)
        whole = [s[3] for s in steps]
        # "40 * 25 / 100" is easy although 1000 is large, so a product about to be divided by 100 is not limited.
        limited = [s[3] for s, after in zip(steps, steps[1:] + [None]) if not (after and after[1:3] == ("/", 100))]
        if (value > 0 and all(v > 0 and v.denominator == 1 for v in whole)
                and (band == "hard" or max(limited) <= EASY_LIMIT)):
            question = story.format(**values)
            return dict(id=digest(question), template=number, band=band, question=question,
                        expression=re.sub(r"([-+*/])", r" \1 ", expression), answer=int(value))
    raise RuntimeError(f"No {band} numbers for template {number}")


def generate(split, per_template, *, seed, stream):
    """Distinct tasks: per_template maps a band to a count for each template of the split. Shuffled."""
    tasks, seen = [], set()
    for number in template_splits()[split]:
        for band, count in per_template.items():
            rng = random.Random(f"e12:{stream}:{seed}:{number}:{band}")
            for _ in range(200 * count):
                if not count:
                    break
                task = instantiate(number, band, rng)
                if task["id"] not in seen:
                    seen.add(task["id"])
                    tasks.append(task)
                    count -= 1
            check(not count, f"Too few distinct {band} tasks for template {number}")
    random.Random(f"e12:{stream}:{seed}:order").shuffle(tasks)
    return tasks


def shape(number):
    """Expression structure with interchangeable variable names, for example v*v-v."""
    return re.sub(r"[a-z]", "v", TEMPLATES[number][1])


def overlap():
    """Checks between splits. Raises on a shared or closely reworded story."""
    splits = template_splits()
    stories = {k: [TEMPLATES[i][2] for i in v] for k, v in splits.items()}
    used = stories["train"] + stories["dev"]
    close = near_duplicates(stories["eval"], used) | near_duplicates(stories["dev"], stories["train"])
    check(not close, f"Closely worded templates across splits: {close}")
    shapes = {k: Counter(map(shape, v)) for k, v in splits.items()}
    novel = [i for i in splits["eval"] if shape(i) not in shapes["train"]]
    return dict(templates=splits, eval_templates_with_new_structure=novel)


def set_hash(tasks):
    return order_hash([t["id"] for t in tasks])


if __name__ == "__main__":
    import json
    print(json.dumps(overlap()))
    for split in SIZES:
        for t in generate(split, dict(easy=1, hard=1), seed=0, stream="example")[:4] if split != "eval" else []:
            print(split, t["band"], t["question"], t["expression"], "=", t["answer"])
