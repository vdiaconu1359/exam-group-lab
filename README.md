# Exam Lab

[Live demo](https://exam-group-lab.vercel.app) · [GitHub Actions runs](https://github.com/vdiaconu1359/exam-group-lab/actions/workflows/pipeline.yml) · [Kaggle dataset](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)

This midterm demonstrates how to train a classifier, test the web app, and release a verified Git commit to Vercel. Enter three fictional scores from 0 to 100. For example, math **95**, reading **70** and writing **78** give Group E the highest probability at **41.6%**. The other four groups together have more probability than the top group.

## What the model learned

The target is the dataset's `race/ethnicity` column, which uses anonymous labels A through E. The model uses only `math score`, `reading score` and `writing score`, in that order. The labels have no mapping to named populations here. Exam scores cannot reliably identify a person's race or ethnicity. Use fictional inputs for the exercise and never use these results for decisions about students. The Flask app does not save submissions.

[train.py](train.py) uses a stratified 80/20 split with seed 42. It fits a StandardScaler and multinomial logistic regression on 800 training rows. The 200 remaining rows are held out for evaluation. The most common training label is Group C.

| Test measure | Result |
| --- | ---: |
| Model accuracy | 74/200 (37%) |
| Always predict Group C | 64/200 (32%) |
| Macro F1 | 0.2407 |

The improvement is ten correct predictions on this split. The classifier missed every true A and B case. It predicted C for 136 of 200 examples. The table shows why accuracy alone gives an incomplete picture.

| Actual group | Predicted A | B | C | D | E |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 0 | 11 | 6 | 1 |
| B | 0 | 0 | 33 | 4 | 1 |
| C | 0 | 2 | 47 | 14 | 1 |
| D | 0 | 0 | 28 | 20 | 4 |
| E | 0 | 0 | 17 | 4 | 7 |

## How releases work

1. Push changes to `develop`. [GitHub Actions](.github/workflows/pipeline.yml) also runs validation on pull requests and pushes to `main`.
2. The test job downloads the CSV from Kaggle, verifies its SHA-256 checksum, and retrains. It checks that the JSON inference code reproduces scikit-learn probabilities for every test row, compares the fresh fit with the committed model, and runs six application tests.
3. After a passing `develop` run, a separate job uses the repository's built-in GitHub token to fast-forward `main` to the tested commit. Pull requests cannot run this job. The push triggers the Vercel Git integration. Keep direct pushes to `main` off the release path because they bypass this gate.
4. The job polls [the health endpoint](https://exam-group-lab.vercel.app/health) until it reports the exact Git SHA, then submits the example scores to the live form and checks the result. A failed smoke test marks the run failed and requires investigation. It does not roll back automatically.

To reproduce the hosting setup, import the GitHub repository into Vercel as a Flask project with production branch `main`. Set the GitHub Actions repository variable `PRODUCTION_URL` to the production origin, without a trailing slash. Use the `develop` branch for changes. Vercel's Git integration handles deployment without a personal Vercel token in Actions.

## Run locally

Use Python 3.13 from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python app.py
```

Open [localhost on port 5000](http://127.0.0.1:5000). [templates/index.html](templates/index.html) submits the scores by POST. [app.py](app.py) validates them and calls [predictor.py](predictor.py). The JSON file contains scaling parameters, class labels, coefficients, intercepts and evaluation metrics, so the server needs neither training libraries nor the CSV.

## Reproduce training

```sh
python -m pip install -r requirements-train.txt
python train.py --check
```

Run `python train.py` to regenerate [model.json](model.json) after an intentional model change. Review the metrics, update affected examples and tests, and commit the new artifact with the training code.

Data source — [Students Performance in Exams by spscientist](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams), version 1. Kaggle lists the license as unknown, so the CSV is excluded from Git. If the public download is unavailable, extract the original `StudentsPerformance.csv` into `data/` without editing it and retry.
