"""A wide source of "other text" for busy pages (exp153 part E). asm.FILL has only 15 sentences, and the "after
prose" tests used the same 15, so robustness to text had only been measured against text seen in tuning.

Kinds are split into SEEN (may be used in tuning pages) and HELD (test only). Hand-written lines, templates filled
with random names and numbers, and text sampled from the frozen model itself (made once on the server by exp153's
`mktext` command and cached in results/exp153/model_text.json; set A is seen, set B held out).
The held-out kinds include the likely confusers of a fetch: numbers-heavy text and lines that LOOK like the
assembly (other verbs, other names).

    lines = fill(r, tok, 400, SEEN)          # about 400 tokens, in runs of 2-8 lines of one kind
"""
import json
import os

from . import asm

NARR = """The ferry left the harbour before anyone was awake.
He counted the steps down to the cellar and lost count twice.
A dog barked somewhere behind the mill.
The letter had been lying under the mat for a week.
Snow covered the tracks by morning.
Her brother never came back from the market that day.
They built the hut out of driftwood and old sails.
The lamp flickered and went out.
Nobody in the village remembered the well being dry.
She folded the map and put it in her boot.
The train stopped between two stations and stayed there.
An old man sold chestnuts at the corner of the square.
The key did not fit any door in the house.
By noon the fog had lifted from the valley.
The children hid the boat under the willow.
He wrote his name in the dust on the piano.
The bridge swayed when the cart rolled over it.
A crow sat on the scarecrow all afternoon.
The baker's oven had been cold since Tuesday.
She waited by the gate until the lights came on.
The horse refused to cross the stream.
Smoke rose straight up from the chimney.
They found the cave by following the goats.
The clock in the hall struck thirteen.
Rain drummed on the tin roof all night.
He kept the coin in his left shoe for luck.
The captain looked at the sky and said nothing.
Wind turned the pages of the open book.
The path ended at a wall of brambles.
Her shadow reached the far side of the yard.
The fisherman mended his nets in silence.
Two candles burned in the empty chapel.
The orchard smelled of rotten apples.
A stranger asked for water and walked on.
The mirror in the attic was covered with a sheet.
They buried the box under the third oak.
The river froze from the banks inward.
Somebody had left the stable door open.
The tailor measured him twice and sighed.
At dusk the bats came out of the tower.""".split("\n")

DIALOG = """"Where did you put the ladder?" asked Tom.
"I never said that," she replied.
"Wait here," the guard told them, "and keep quiet."
"Is it far to the coast?" "Two days, maybe three."
"You can't be serious," said Marta.
"Pass me the salt, will you?"
"Who told you about the tunnel?" he whispered.
"It was like that when I found it," the boy insisted.
"Close the window, it's freezing in here."
"I'll think about it," she said, and did not.
"Have you fed the hens yet?" "Not yet."
"Mind the step," said the landlord.
"That's not my coat," said Peter. "Mine is grey."
"How much for the lot?" "More than you have."
"Tell her I called," he said, and hung up.
"We should have turned left at the church."
"Don't touch that," said the nurse sharply.
"Are you coming or not?" shouted Lena from the stairs.
"He owes me a favour," said the miller.
"I can't hear you over the engine!"
"Sit down, both of you," said the judge.
"What is that smell?" "Burnt toast, I think."
"You first," said Karl. "No, you."
"It's only a scratch," she lied.
"Who is in charge here?" asked the inspector.
"Leave the door open when you go."
"I told you it would rain," said Grandma.
"Could you repeat the question?"
"Nobody move," said the conductor calmly.
"Is this seat taken?" "It is now."
"We'll need a bigger pot," said the cook.
"Why is the cat on the roof again?"
"Give it back," said Nora, holding out her hand.
"Good morning," said the parrot.
"Three more miles," the driver promised.""".split("\n")

INSTR = """Rinse the rice until the water runs clear.
Tighten the bolts in a cross pattern.
Do not open the cover while the light is red.
Fold the paper in half, then in half again.
Press and hold the button until you hear a click.
Let the dough rest in a warm place.
Check the oil level before every long trip.
Cut along the dotted line.
Store in a cool, dry place away from sunlight.
Shake well before use.
Remove the old filter and wipe the housing clean.
Stir gently so the sauce does not split.
Plug the cable into the port marked with a star.
Sand the surface lightly between coats.
Keep your back straight and bend your knees.
Water the seedlings every other day.
Turn the dial clockwise to increase the pressure.
Wait until the glue is fully dry.
Replace the batteries with the same type only.
Peel the potatoes and cut them into cubes.
Hold the rail when using the stairs.
Unscrew the cap and pour slowly.
Save your work before closing the program.
Line the tin with baking paper.
Loosen the strings before changing them.
Switch off the mains before touching any wire.
Label each jar with the date.
Whisk the eggs with a pinch of salt.
Never leave the stove unattended.
Mark the centre of the board with a pencil.
Soak the beans overnight.
Wear gloves when handling the cleaner.
Thread the needle and knot the end.
Push the lever down until it locks.
Allow the engine to cool first.""".split("\n")

LISTS = """- bread, butter, two lemons
- call the plumber
- return library books
* blue thread, large needle
* pay the electricity bill
- tent, pegs, mallet, torch
1) wash the car
2) mend the fence
3) write to aunt Vera
- eggs (a dozen), flour, yeast
* passport, tickets, charger
- oil the hinges
a. open the valve
b. read the gauge
c. close the valve
- candles and matches
* sweep the porch
- onions, garlic, a jar of honey
- book the dentist
* spare key for the neighbour
- rope, tape, scissors
- feed the fish
* stamps and envelopes
- return the drill to Paul
- soap, sponge, bucket
* cancel the newspaper
- tea, sugar, milk
- fix the bicycle lamp
* seeds: beans, peas, carrots
- clean the gutters""".split("\n")

NEWS = """The council approved the new bus route on Monday evening.
Researchers say the glacier has retreated faster than expected.
The museum will stay closed while the roof is repaired.
Local farmers reported a poor harvest after the dry summer.
A spokesperson declined to comment on the merger.
The bridge was reopened to traffic after a safety inspection.
Officials confirmed that the water is safe to drink.
The festival attracted visitors from all over the region.
Unemployment fell slightly in the last quarter.
The team advanced to the final after a late goal.
Scientists have described a new species of beetle.
The library extended its opening hours for the exams.
Heavy rain caused delays on the northern line.
The mayor promised more street lighting by spring.
A rare manuscript was found in a private collection.
The factory will be converted into apartments.
Fishing quotas remain unchanged for the coming season.
The airline cancelled several flights because of the strike.
Volunteers planted trees along the river bank.
The court postponed the hearing until next month.
Experts warn that the old dam needs urgent repairs.
The school choir won first prize at the competition.
Prices for fresh vegetables rose again this week.
The harbour authority ordered a new pilot boat.
A power cut left the eastern district dark for an hour.
The orchestra opens its season with a new conductor.
Customs officers seized a shipment of unlabelled goods.
The observatory recorded an unusually bright meteor.
Residents complained about noise from the building site.
The national park introduced a limit on daily visitors.
Engineers tested the tunnel's ventilation system overnight.
The report recommends smaller classes in primary schools.
A retired teacher donated her house to the town.
The ferry company announced a winter timetable.
Archaeologists uncovered the foundations of a Roman bath.
The clinic now offers appointments on Saturdays.
Beekeepers noted an early start to the season.
The committee rejected the plan for a second car park.
Storm damage closed the coastal path in three places.
The bakery on Mill Street celebrates its centenary.""".split("\n")

CODE = """for item in basket: total += item.price
if not ready: return None
def area(w, h): return w * h
print("done", count)
while queue: node = queue.pop()
x = max(x, limit)
names.sort(key=len)
result = [n * 2 for n in values]
import os, sys
try: handle.close()
except IOError: pass
i += 1
return left + right
class Point: pass
assert len(rows) > 0
flag = not flag
buffer.append(line.strip())
if depth > 3: break
total = sum(weights) / len(weights)
with open(path) as f: text = f.read()
else: retries -= 1
lambda v: v % 2 == 0
width, height = size
del cache[key]
raise ValueError("empty")
yield from walk(child)
index = text.find(":")
elif mode == "fast": step = 4
done = all(t.ok for t in tasks)
return sorted(set(words))""".split("\n")

LETTER = """Thank you for the parcel, it arrived on Friday.
I hope this finds you well after the long winter.
We have moved the meeting to the first week of May.
Please give my regards to your mother.
The cherries were ripe early this year.
I am sorry I could not come to the wedding.
Write soon and tell me about the new house.
The children send their love.
Your book is still on my shelf, I have not forgotten it.
We had no news from the coast until yesterday.
I enclose the photographs from the picnic.
The roof held through the storm, thank goodness.
Do let me know when your train gets in.
Old Mr Brandt asked after you again.
It has been raining here since Sunday.
I found your gloves behind the sofa.
The garden is full of weeds without you.
We are all a little tired but in good spirits.
Could you send me the recipe for the plum cake?
I will pay you back at the end of the month.
The neighbours have a new puppy that howls at night.
Forgive my handwriting, the pen is nearly dry.
We think of you often.
The harvest supper will be on the last Saturday.
With warm wishes from all of us.""".split("\n")

SCIENCE = """Water expands when it freezes.
Light from the sun takes about eight minutes to reach the earth.
Bats find their way in the dark by listening to echoes.
Salt lowers the freezing point of water.
The heart of a shrew beats many hundreds of times a minute.
Granite forms when molten rock cools slowly underground.
A spider's silk is stronger than steel of the same thickness.
Sound travels faster in water than in air.
Most of an iceberg lies below the surface.
Plants take in carbon dioxide and give off oxygen.
The moon always shows the same face to the earth.
Copper is a good conductor of heat and electricity.
Bees tell each other where flowers are by dancing.
Rust is iron combined with oxygen.
The tallest trees draw water up more than a hundred metres.
Lightning heats the air around it and causes thunder.
An octopus has three hearts.
Sand dunes move slowly in the direction of the wind.
A magnet has a north pole and a south pole.
Yeast turns sugar into alcohol and gas.
Whales are mammals and must surface to breathe.
Clouds form when moist air rises and cools.
Diamonds and pencil lead are both made of carbon.
Tides are caused mainly by the pull of the moon.
The skin is the largest organ of the human body.""".split("\n")

FIRST = "Anna Boris Clara Dmitri Elsa Farid Greta Hugo Ines Jonas Karin Luca Mona Nils Olga Pavel Rosa Sven Tara Ulf".split()
THING = "crates barrels tickets letters bricks sheep lamps chairs coins bottles sacks planks nails ropes books".split()
PLACE = "Lund Brno Graz Porto Turku Ghent Split Varna Cork Narvik Bergamo Tartu".split()
UNIT = "kg m km litres hours euros degrees volts tons miles".split()
REG = "abcdefghijklmnopqrstuvwxyz"


def _n(r, lo=0, hi=99):
    return r.randint(lo, hi)


# sentences with numbers and names (SEEN)
NUMSENT = [lambda r: f"{r.choice(FIRST)} bought {_n(r, 2, 40)} {r.choice(THING)} in {r.choice(PLACE)}.",
           lambda r: f"The bus to {r.choice(PLACE)} leaves at {_n(r, 5, 23)}:{_n(r, 10, 59)}.",
           lambda r: f"{r.choice(FIRST)} is {_n(r, 4, 90)} years old and {r.choice(FIRST)} is {_n(r, 4, 90)}.",
           lambda r: f"Room {_n(r, 1, 400)} is on floor {_n(r, 1, 9)}.",
           lambda r: f"It is {_n(r, 3, 900)} {r.choice(UNIT)} from {r.choice(PLACE)} to {r.choice(PLACE)}.",
           lambda r: f"{r.choice(FIRST)} scored {_n(r)} points and {r.choice(FIRST)} scored {_n(r)}.",
           lambda r: f"They ordered {_n(r, 2, 60)} {r.choice(THING)} and returned {_n(r, 1, 9)}.",
           lambda r: f"Page {_n(r, 1, 300)}, line {_n(r, 1, 40)}: see the note by {r.choice(FIRST)}.",
           lambda r: f"The shop in {r.choice(PLACE)} opens at {_n(r, 6, 11)} and closes at {_n(r, 15, 22)}.",
           lambda r: f"In {_n(r, 1700, 2020)} {r.choice(FIRST)} moved to {r.choice(PLACE)}."]
# assembly look-alikes, set A (SEEN): other verbs, other punctuation
ASMA = [lambda r: f"PUT {r.choice('qwzk')}{_n(r, 1, 90)} : {_n(r, 0, 9)}",
        lambda r: f"note {r.choice('kmt')} = {_n(r, 0, 9)}",
        lambda r: f"LET {r.choice(REG)}{r.choice(REG)} BE {_n(r, 0, 9)}",
        lambda r: f"READ {r.choice('uvw')}{_n(r, 1, 90)} -> {_n(r, 0, 9)}",
        lambda r: f"{_n(r, 0, 9)} - {_n(r, 0, 9)} : {_n(r, 0, 9)}",
        lambda r: f"jump {r.choice(['north', 'home', 'top', 'loop'])}",
        lambda r: f"KEEP f{_n(r, 1, 90)} : {r.choice(FIRST)}",
        lambda r: f"! halt {r.choice('qwzk')}"]
# numbers-heavy text (HELD)
NUMHEAVY = [lambda r: f"Lot {_n(r, 100, 999)}: {_n(r, 2, 80)} {r.choice(THING)} at {_n(r, 1, 50)}.{_n(r, 10, 99)} each, total {_n(r, 100, 4000)}.",
            lambda r: " ".join(str(_n(r, 0, 9)) for _ in range(r.randint(6, 14))),
            lambda r: f"{_n(r, 1, 28)}.{_n(r, 1, 12)}.{_n(r, 1950, 2024)}  {_n(r, 0, 23)}:{_n(r, 10, 59)}  {_n(r, -20, 35)} {r.choice(UNIT)}",
            lambda r: f"Call {_n(r, 100, 999)} {_n(r, 1000, 9999)} or {_n(r, 100, 999)} {_n(r, 1000, 9999)} after {_n(r, 1, 12)} pm.",
            lambda r: f"{_n(r, 2, 9)} x {_n(r, 2, 9)} is {_n(r, 4, 81)}, and {_n(r, 10, 99)} minus {_n(r, 1, 9)} is {_n(r, 1, 98)}.",
            lambda r: f"Scores: {', '.join(str(_n(r)) for _ in range(r.randint(4, 9)))}.",
            lambda r: f"Invoice {_n(r, 1000, 9999)}, item {_n(r, 1, 30)}, quantity {_n(r, 1, 9)}, code {_n(r, 0, 9)}{_n(r, 0, 9)}{_n(r, 0, 9)}.",
            lambda r: f"Track {_n(r, 1, 9)} = {_n(r, 1, 9)} min {_n(r, 10, 59)} s; track {_n(r, 1, 9)} = {_n(r, 1, 9)} min {_n(r, 10, 59)} s.",
            lambda r: f"{r.choice(PLACE)} {_n(r, 0, 9)} - {_n(r, 0, 9)} {r.choice(PLACE)}, attendance {_n(r, 300, 9000)}.",
            lambda r: f"Take {_n(r, 1, 9)} + {_n(r, 1, 9)} = {_n(r, 2, 18)} drops every {_n(r, 2, 8)} hours."]
# assembly look-alikes, set B (HELD): closer to the real thing (an = sign, letter + number names, digits as values)
ASMB = [lambda r: f"MOV {r.choice('ghk')}{_n(r, 1, 90)} = {_n(r, 0, 9)}",
        lambda r: f"load {r.choice('mnx')}{_n(r, 1, 90)} = {_n(r, 0, 9)}",
        lambda r: f"STORE {r.choice('tuy')}{_n(r, 1, 90)} = {_n(r, 0, 9)}",
        lambda r: f"SEE {r.choice('ef')}{_n(r, 1, 90)} = {_n(r, 0, 9)}",
        lambda r: f"{_n(r, 0, 9)} * {_n(r, 0, 9)} = {_n(r, 0, 81)}",
        lambda r: f"{_n(r, 1, 90)} - 1 = {_n(r, 0, 89)}",
        lambda r: f"skip {r.choice(['back', 'next', 'out'])}",
        lambda r: f"? scan {r.choice('ghk')}",
        lambda r: f"HOLD {r.choice('ghk')} = {_n(r, 0, 9)}",
        lambda r: "stop"]
# table-like lines (HELD)
TABLE = [lambda r: f"| {r.choice(FIRST)} | {_n(r)} | {r.choice(PLACE)} | {_n(r, 1, 12)} |",
         lambda r: f"{r.choice(THING)}\t{_n(r, 1, 500)}\t{_n(r, 1, 50)}.{_n(r, 10, 99)}",
         lambda r: f"{r.choice(PLACE)}, {_n(r, 1000, 99999)}, {r.choice(UNIT)}, {r.choice(['yes', 'no'])}",
         lambda r: f"{_n(r, 1, 31):02d} | {r.choice(FIRST):8s} | {r.choice(['in', 'out'])} | {_n(r, 6, 20)}:{_n(r, 10, 59)}",
         lambda r: f"name: {r.choice(FIRST)}; city: {r.choice(PLACE)}; id: {_n(r, 100, 999)}",
         lambda r: "| --- | --- | --- | --- |",
         lambda r: f"row {_n(r, 1, 60)}; col {r.choice('ABCDEFGH')}; value {_n(r, 0, 9)}"]

SEEN = ["old", "narr", "dialog", "instr", "lists", "letter", "numsent", "code", "asmA", "modelA"]
HELD = ["news", "science", "table", "numheavy", "asmB", "modelB"]
_FIXED = {"narr": NARR, "dialog": DIALOG, "instr": INSTR, "lists": LISTS, "news": NEWS, "code": CODE, "old": asm.FILL, "letter": LETTER, "science": SCIENCE}
_TEMPL = {"numsent": NUMSENT, "asmA": ASMA, "numheavy": NUMHEAVY, "asmB": ASMB, "table": TABLE}
MODEL_TEXT = "results/exp153/model_text.json"
_cache = {}


def model_lines(which):
    if "m" not in _cache:
        if not os.path.exists(MODEL_TEXT):
            raise RuntimeError(f"{MODEL_TEXT} is missing: run exp153's mktext command first")
        with open(MODEL_TEXT) as f:
            _cache["m"] = json.load(f)
    return _cache["m"][which]


def one_line(r, kind):
    if kind in _FIXED:
        return r.choice(_FIXED[kind])
    if kind in _TEMPL:
        return r.choice(_TEMPL[kind])(r)
    return r.choice(model_lines(kind[-1]))


def fill(r, tok, dist, kinds):
    """Lines of about `dist` tokens: runs of 2-8 lines, each run of one kind drawn from `kinds`."""
    out, n = [], 0
    while n < dist:
        k = r.choice(kinds)
        for _ in range(r.randint(2, 8)):
            if n >= dist:
                break
            s = one_line(r, k)
            out.append(s)
            n += len(tok(s + "\n")["input_ids"])
    return out
