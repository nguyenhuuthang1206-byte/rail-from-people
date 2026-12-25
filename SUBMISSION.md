Practice score: 101.1 (Madrid, Vienna and Warsaw pass; Berlin and Seoul miss). I gave up practice points on purpose: on 19 other cities built with city.py this version averages 96.9, against 121.1 for my earlier entry that scored 62.1 on practice.

How it works: simulated annealing edits the whole network at once, minimising track plus the price of losing a test. The real railway's figures are treated as spreads, and the share of people it serves is estimated from how dense and how central the population is.

The change that saved the most track: aiming for a coverage estimated per city instead of 74.5% everywhere.

Where it will probably fail: a city whose railway serves far more people than its density suggests, as in Seoul or Nagoya. It wastes track where the railway serves few people, as in Rio de Janeiro.
