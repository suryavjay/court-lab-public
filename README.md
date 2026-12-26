# Court Lab

[Live NBA forecasts](https://court-lab-nu.vercel.app/) · [Model results](https://court-lab-nu.vercel.app/#model) · [Paper trading](https://court-lab-nu.vercel.app/#paper)

When a team loses its leading scorer an hour before tipoff, who takes those shots? I built Court Lab to see how much a change in the rotation should move a pregame forecast.

The [live site](https://court-lab-nu.vercel.app/) follows NBA games. This repo includes the modeling code and a small league I made up so you can run the examples without API keys. All eight teams, scores and market prices in the demo are fictional.

![Court Lab sample slate with four fictional games and pregame win probabilities](preview.png)

## Try a matchup

From the repository root, run this with Python 3. The sample data is already included.

```sh
python3 -m http.server 4173 --bind 127.0.0.1 --directory web
```

Open [localhost:4173](http://127.0.0.1:4173/). Expand Birch Crossing at Arbor Reach and select **Explore in Matchup Lab**. Give one team five days of rest, then move the slider to a back-to-back. The browser recalculates both teams’ chances as you move it.

The demo shows a fixed moment in a fictional season. The score and clock stay still. The [live slate](https://court-lab-nu.vercel.app/#today) updates during games.

## What happens when a starter sits?

The [rotation example](examples/rotation.py) fits a minutes model on invented box scores. It runs the same matchup twice, changing just the lead guard’s availability. In the first run the guard finishes about 24 of every 100 possessions. When he sits, the scoring wing picks up about six of them. The rest go to other teammates.

To run it, use Python 3.11 from the repository root in a second terminal.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.rotation --out 1
```

Try `--out 3` to sit the center instead. Both rotations have 240 minutes and 100 possessions to distribute.

## How I check the forecasts

- **Team strength.** [Team ratings](model/team_strength.py) account for the opponents each team faced. Games on the same day use the same starting ratings, so an early result can't slip into another game's forecast.
- **Player workload.** [Minutes and usage](model/possession_roles.py) determine who is likely to finish possessions. The [possession model](model/possession.py) estimates how scoring efficiency changes with workload and the opposing defense.
- **Calibration.** Picking the right winner only tells part of the story. If I give a team a 60% chance, I want teams in that group to win about six games out of ten. The [calibration study](model/possession_calibration.py) checks how a small adjustment affects close games.
- **Prices.** I keep market prices out of the forecast. The [paper trading simulator](model/paper_trading.py) compares the saved forecast with a market midpoint at gaps of 5, 10 and 15 percentage points. It buys at the asking price, accounts for fees and tracks the three strategies separately. It never places an order.

## Rebuild the sample and run the tests

[demo.py](demo.py) generates 56 games, a four-game slate and simulated market quotes. It uses the team model with hand-picked example coefficients. The player example above fits its own model. Neither example needs a production dataset or trained weights.

With the virtual environment active and Node.js 22 installed, run the following from the repository root.

```sh
python demo.py
python -m unittest discover -s tests
node --test tests/test_*.cjs
```

The tests check that the generated files match the sample, that a forecast only uses information available before the game, and that the browser reproduces the Python predictions.
