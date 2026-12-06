# Scientific conflict identification with prompting

Runs three prompting strategies (zero-shot, structured comparison, and few-shot)
on three pairs of scientific papers and compares the model predictions with
human-written gold labels.

## Setup

Install the dependencies:

```bash
pip install -r requirements.txt
```

Set your Gemini API key before running the script:

```cmd
set GEMINI_API_KEY=your_key
```

On macOS/Linux:

```bash
export GEMINI_API_KEY=your_key
```

## Data

- `data/gold/pairN.json`: human-written gold labels. These are used for comparison
  and are not included in the model prompts.
- `data/texts/pairN_a.txt` and `pairN_b.txt`: paper titles and abstracts. The
  same abstract text is supplied to each prompting strategy; full paper texts
  are not supplied to the model.

## Run

```bash
python run_experiments.py
```

The script writes predictions and raw model outputs to
`outputs/pairN_<strategy>.json` and creates `results.csv`.

The default model is `gemini-3.8-flash`; temperature is 0. See the script's
command-line options for model/provider settings.

## Evaluation

`results.csv` contains the gold conflict type, predicted conflict type, and
whether the conflict type matches. The manual claim assessment and explanation
scores are filled using the human evaluation reported in the assignment report.
