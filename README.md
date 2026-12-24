# Rail from people

`entry.py` designs a railway from a population grid and up to 50 population peaks. It is an entry for the [beat the slime mould](https://github.com/LordSecretive/beat-the-slime-mould) challenge, where the score is the track used as a share of the real railway (lower is better).

Practice score: **62.1**, with all three tests passed in all five cities.

| City | Score | Track, km | Real railway, km |
|---|---|---|---|
| Seoul | 49.1 | 540 | 1101 |
| Berlin | 38.7 | 357 | 922 |
| Madrid | 56.4 | 401 | 710 |
| Vienna | 64.6 | 393 | 609 |
| Warsaw | 101.8 | 428 | 421 |

## Run

```
pip install -r requirements.txt
python entry.py city.json network.json
```

A city takes one to two minutes on one core. There is no randomness, so the same city always gives the same network.

## How it works

1. Start from a dense web of links between the peaks and remove links while the average detour and the share of track exposed to a single break stay under fixed limits. What remains is a core made mostly of loops.
2. Grow short branches from the core. Each step takes the branch that brings the most new people within 1 km per km of track, until 74.5% of people are covered.
3. Move junctions, merge links that leave a node side by side, and drop branch ends that do not pay for their length. Then grow again.

## Known weakness

The recipe cannot see how many people the real railway reaches, so it aims for the same coverage everywhere. Where the real network covers few people, as in Warsaw, that wastes track. A city whose railway covers more than about 75% of people would fail the coverage test.

## Data

`preview.png` and `score.json` come from the challenge kit. People: WorldPop 2020 (CC BY 4.0). Railways: © OpenStreetMap contributors (ODbL).

Code: MIT.
