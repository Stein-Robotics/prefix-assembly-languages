"""Ordinary text for "does this change hurt anything else" checks.

  GENERAL   30 plain sentences on mixed subjects (the first 10 are exp003's TEXT).
  NUMERIC   15 sentences that contain numbers but ask for no sum: the text most likely to
            be hurt by a change to the arithmetic parts.
  prefix_queries(tok, lines)  every prefix of every line as a next-token query, so the
            last-token tools (score_last, knockout, ...) can be used on plain text.

Written by hand, so the model cannot have seen these exact lines. First used in exp009.
"""

GENERAL = """The harbour was quiet in the early morning, and the fishing boats rocked gently against the pier while gulls circled overhead looking for scraps.
To make the sauce, melt the butter in a small pan, stir in the flour, and slowly add the milk until the mixture is smooth and thick.
In Greek mythology, Zeus ruled the gods from Mount Olympus, while his brother Poseidon was the god of the sea and Hades ruled the underworld.
The function takes a list of numbers as input and returns a new list containing only the values that are greater than zero.
After the war ended, the government spent many years rebuilding the roads, bridges and railways that had been destroyed in the fighting.
She opened the letter slowly, read the first line twice, and then sat down at the kitchen table without saying a word to anyone.
Water boils at a lower temperature on a high mountain because the pressure of the air is lower than it is at sea level.
The team scored twice in the second half, but it was not enough to win the match, and the fans went home disappointed.
A triangle has three sides and three angles, and the angles of any triangle always add up to one hundred and eighty degrees.
The company announced that it would open a new factory next year, creating several hundred jobs for people in the region.
The doctor told him to rest for a week, drink plenty of water, and come back if the fever had not gone down by Friday.
Bees collect nectar from flowers and carry it back to the hive, where it is turned into honey and stored for the winter.
The capital of France is Paris, which lies on the river Seine and is known for its museums, cafes and wide avenues.
If you press the red button, the machine will stop at once, and you will have to wait a few minutes before starting it again.
My grandmother kept chickens behind the house, and every morning before school I went out to look for eggs in the straw.
The moon moves around the Earth roughly once a month, and its pull on the oceans is the main cause of the tides.
He had always wanted to learn the piano, but it was not until he retired that he finally found the time to take lessons.
To install the program, download the file, open a terminal, and type the command shown at the top of the page.
The judge listened to both sides, asked a few short questions, and said that she would give her decision the following week.
Bread rises because yeast feeds on the sugar in the dough and gives off a gas that is trapped in small bubbles.
The children built a castle out of sand, but the tide came in during the afternoon and washed it all away.
Most birds fly south in the autumn to find food, and return in the spring when the weather becomes warm again.
The bridge was closed for repairs, so we had to drive the long way around the lake to reach the village.
An atom is made of a small, heavy centre called the nucleus, with much lighter electrons moving around it.
She speaks three languages at home, and she is learning a fourth so that she can talk to her husband's family.
The shop on the corner sells newspapers, milk and bread, and stays open late for people coming home from work.
When the bell rang, the students picked up their bags and walked quickly out of the classroom into the corridor.
The old map showed a path through the forest that led to a small stone house beside a waterfall.
Rain is expected in the north this evening, while the south will stay dry with a light wind from the west.
The author wrote her first novel while working as a nurse, and it was published when she was nearly fifty."""

NUMERIC = """The train leaves platform 4 at 9:15 and arrives in the city at about 10:40, stopping at 6 stations on the way.
The house was built in 1924 and sold in 1987 to a family who lived there for more than 30 years.
Take 2 tablets every 8 hours with food, and do not take more than 6 tablets in one day.
The recipe needs 250 grams of flour, 3 eggs, 100 grams of sugar and about 40 minutes in the oven.
There were 52 people on the bus, and 17 of them got off at the first stop near the market.
The mountain is 4,807 metres high, and the first people reached the top of it in 1786.
Chapter 12 begins on page 148 and covers the events of the years between 1848 and 1871.
The room is 5 metres long and 4 metres wide, with 2 windows and a door at each end.
Her phone number ends in 4472, and the office is on floor 3 of building 21.
The shirt costs 35 dollars, the shoes cost 80 dollars, and the sale ends on the 15th of March.
A week has 7 days, a day has 24 hours, and an hour has 60 minutes.
The school has 28 teachers and about 640 pupils between the ages of 11 and 18.
He ran the 10 kilometre race in 47 minutes and finished in 63rd place out of 900 runners.
The temperature fell from 18 degrees at noon to 5 degrees by midnight.
Flight 482 to Madrid is boarding at gate 27, and passengers in rows 10 to 25 should go first."""


def prefix_queries(tok, lines, start=4):
    """(queries, targets): each query is a list of token ids (a prefix of a line), the
    target is the token that comes next."""
    if isinstance(lines, str):
        lines = lines.split("\n")
    qs, ts = [], []
    for line in lines:
        ids = tok(line)["input_ids"]
        for k in range(start, len(ids)):
            qs.append(ids[:k])
            ts.append(ids[k])
    return qs, ts
