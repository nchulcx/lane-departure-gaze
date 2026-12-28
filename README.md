# Minimizing Requests for Driver Gaze Data While Preserving Lane Departure Warnings

A vehicle model can issue a warning from vehicle motion alone. If it stays silent, the algorithm searches the combined model for a feasible gaze sequence that could change the decision. It requests an observed gaze summary only when the search cannot rule out a warning.

## Replay two decisions

Open [the interactive 3D replay](docs/index.html) in a browser after downloading the repository, or play [the recorded version](docs/replay.mp4). On GitHub, the HTML file opens in the source viewer. To serve the interactive version online, configure GitHub Pages to publish the `docs` folder. Choose A (150 s) or B (189 s) to examine the two decisions in drive 7 for simulator participant T039. The first sample outside the lane defines the crossing time. The animation interpolates the motion between samples.

With Node.js 22, run this command at the repository root to compute both warning decisions from the fitted models.

```sh
node examples/replay.cjs
```

| Decision time | Vehicle score | Gaze request | Observed fusion score | Action |
|---|---:|---|---:|---|
| 150 s | 0.268 | Yes | 0.383 | Warn |
| 189 s | 0.452 | No | — | Warn |

The replay uses the full-precision thresholds stored with the models. For these cases the vehicle threshold rounds to 0.320 and the fusion threshold to 0.191. The [decision function](experiment/decision.cjs) passes the vehicle history to the [sequence-constrained search](experiment/nested.cjs) before it calls the function that provides the observed summary.

## Rebuild the primary comparisons

Use Python 3.13.3 and Node.js 22.15.0. The simulator stage fetches the R-Friendly files in the pinned manifest, checks their hashes, constructs the approach and return windows, fits the driver-disjoint folds and evaluates the request rules. Run from a writable directory with internet access for the first download.

```sh
python -m pip install -r requirements.txt
python reproduce.py simulator
python reproduce.py road
```

The simulator stage writes the models and replay outputs to `experiment/data/`. At the 99.9th calibration percentile, 111,075 decisions yield 2,291 requests under joint search, 2,238 under the range rule and 2,231 under constrained search. The full-access comparison yields zero decision differences. The road stage uses the simulator training windows for the frozen vehicle model and fits a separate following-distance model on road data. Its request comparison is recorded in `experiment/road/queries.csv`. At the same percentile the road model makes 292 requests over 4,431 decisions.

[Tables IV–IX](results/) contain the aggregate results reported in the manuscript. The two rebuild commands cover the primary simulator and road experiments. Some table entries, including bootstrap intervals and sensitivity runs, come from additional analyses and are provided as archived results.

## Data sources

- Simulator records and data description. [R-Friendly archive](https://doi.org/10.17605/OSF.IO/C42CN) · [Dataset article](https://doi.org/10.1038/sdata.2017.110)
- Road records and data description. [UAH-DriveSet article](https://doi.org/10.1109/ITSC.2016.7795584) · [Pinned detector files](https://github.com/navidakbari/ENEL645_Project/tree/bf85928181e3c062d4b4b8c1e5becb6f8319bcaf/UAH-DRIVESET-v1)

The repository distributes the illustrated cases and aggregate tables. Full study records come from the linked archives.
