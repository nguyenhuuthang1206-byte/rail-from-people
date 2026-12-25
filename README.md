# Rail from people

`entry.py` designs a railway from a population grid and up to 50 population peaks. It is an entry for the [beat the slime mould](https://github.com/LordSecretive/beat-the-slime-mould) challenge, where the score is the track used as a share of the real railway (lower is better) and a city that misses one of three tests scores 150.

## Results

This version is tuned for cities it has not seen, not for the five practice cities. Its practice score is **101.1**: Madrid 52.5, Vienna 61.5 and Warsaw 91.5 pass, Berlin and Seoul miss a test. The first version ([eb0d9af](https://github.com/nguyenhuuthang1206-byte/rail-from-people/tree/eb0d9af6a5bee4557e70dc2b1e7ad2f852f81255)) scored 62.1 on practice and passed all five.

The reason for the change is what happens elsewhere. I built 19 more cities with the kit's `city.py` (without its fixed map date, so the railways are as mapped on 24 and 25 December 2026):

| City | First version | This version |
|---|---|---|
| Bangkok | 195.6 | 132.7 |
| Boston | 97.9 | 74.3 |
| Buenos Aires | 99.6 | 75.6 |
| Cape Town | 124.1 | 112.5 |
| Chicago | 65.2 | 47.3 |
| Fukuoka | 88.0 | 81.6 |
| Hong Kong | 150.0 | 55.4 |
| Lisbon | 127.2 | 123.5 |
| Los Angeles | 154.0 | 98.7 |
| Melbourne | 100.6 | 70.7 |
| Montreal | 104.1 | 84.5 |
| Nagoya | 78.6 | 150.0 |
| Philadelphia | 126.7 | 80.5 |
| Rio de Janeiro | 193.6 | 170.8 |
| San Francisco | 127.1 | 113.1 |
| Sydney | 94.7 | 74.7 |
| Taipei | 112.5 | 117.4 |
| Toronto | 106.7 | 80.7 |
| Washington | 155.6 | 96.6 |
| **Mean** | **121.1** | **96.9** |

These 19 cities, together with the five practice cities, were also used to set the constants, so the second column is a little optimistic. Two cities were built afterwards and played no part in that: Durban went from 167.0 to 138.1 and Chennai from 133.7 to 127.3.

## Run

```
pip install -r requirements.txt
python entry.py city.json network.json
```

A city takes about two minutes on two cores. The random seeds are fixed, so the same city gives the same network.

## How it works

1. A dense web of links between the peaks is thinned to a core that stays direct.
2. Simulated annealing edits the whole network: junctions move, links bend, merge, appear and vanish, and branches grow towards people who are not served yet.
3. It minimises track plus the price of losing a test. The real railway is unknown, so each of its three figures is treated as a spread. Serving more people is worth track only while it still lowers the chance of losing.
4. The share of people a real railway serves is estimated from two things in the population grid: how dense the places people live in are, and how many people live within 10 km of the centre.
5. Two searches run side by side and the cheaper network wins.

No place is stored or recognised. The constants at the top of `entry.py` are the averages and the regression described above.

## Known weakness

The estimate in step 4 is rough, with a typical error of 11 points. A city whose railway serves far more people than its population suggests, such as Seoul or Nagoya, fails. One whose railway serves few, such as Rio de Janeiro, gets more track than it needs.

## Data

`preview.png` and `score.json` come from the challenge kit. People: WorldPop 2020 (CC BY 4.0). Railways: © OpenStreetMap contributors (ODbL).

Code: MIT.
