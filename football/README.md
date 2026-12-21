# Predicting football results

[Interactive error breakdown](https://malazmii.github.io/football/) · [Summary and confusion matrices](metrics.json)

Of 1,786 matches in the 2020 season, a model using the training frequencies picked the right winner or draw in 717, logistic regression in 871, and a random forest in 877. None of the three chose a draw as the most likely result. This retrospective comparison uses earlier results as they become available before each kickoff. The 2020 season had been seen in prior exploration.

The code reconstructs ten prior fixtures for each team from games.csv, cross-checks dates and scores against processed_cleandata.csv, and builds 25 form and rest features. Selection minimises mean log loss on forward splits for 2017, 2018 and 2019. Final training covers 9,917 earlier matches. The test interval ran from 21 August 2020 to 23 May 2021.

## Reproduction

Use a Python 3.11 environment. Synthetic tests need no match files.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_evaluate
```

A full rerun requires the original two CSVs. They are excluded pending confirmation of redistribution rights. File hashes, versions, model settings, validation scores and aggregate outcomes are in metrics.json. The required fields are defined in evaluate.py. Use a separate output file.

```sh
python evaluate.py /path/to/local/data --out rerun.json
```
