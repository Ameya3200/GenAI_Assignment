"""Run several prompting strategies on each paper pair and save JSON outputs.

Usage (Windows cmd):
    set GEMINI_API_KEY=your_key
    python run_experiments.py                      # Gemini, all pairs, all strategies
    python run_experiments.py --model gemini-3.8-flash
    python run_experiments.py --strategies zero_shot structured
Anthropic instead:
    set ANTHROPIC_API_KEY=your_key
    python run_experiments.py --provider anthropic --model claude-sonnet-5-5
Gold labels are only read for the results table, never put in the prompt.
"""
import argparse, csv, json, re, time
from pathlib import Path

ROOT = Path(__file__).parent
TYPES = ["contradictory_results", "methodological_disagreement", "replication_failure",
         "scope_mismatch", "effect_size_disagreement", "outdated_information"]
TYPE_LIST = ", ".join(TYPES)

PAPERS = """[PAPER A]
Title: {title_a}
{text_a}

[PAPER B]
Title: {title_b}
{text_b}
"""

JSON_SPEC = f"""Return only valid JSON with these keys:
- "conflicting_claim": the main claim on which the papers disagree
- "conflict_type": exactly one of: {TYPE_LIST}
- "explanation": two to four sentences explaining the disagreement"""

ZERO_SHOT = ("You are helping to analyze scientific literature. Below are texts from two papers "
             "that address the same research question.\n\n" + PAPERS +
             "\nIdentify the main claim on which these papers disagree.\n" + JSON_SPEC)

STRUCTURED = ("You are helping to analyze scientific literature. Below are texts from two papers.\n\n"
              + PAPERS + """
Work through these steps internally, then output only the final JSON.
1. State the research question each paper addresses.
2. For each paper, note the data, models, metric, and conditions behind its key result.
3. Check whether the papers test the same method under the same conditions.
   If not, list which conditions differ.
4. Decide whether the results directly oppose each other, or whether the apparent
   conflict comes from differences in setup, scope, or definitions.
5. Choose the single best-fitting category.

""" + JSON_SPEC + "\nIn the explanation, name the specific results or conditions that differ.")

# Worked example uses a pair that is NOT one of the three test pairs (no leakage).
EXAMPLE = """Here is a worked example on an unrelated topic.

[PAPER A]
Title: Ego depletion: Is the active self a limited resource?
An early experiment reports that people who first exerted self-control (resisting tempting
food) later gave up sooner on an unsolvable puzzle than people who had not, suggesting
self-control draws on a limited resource.

[PAPER B]
Title: A multilab preregistered replication of the ego-depletion effect
Twenty-three labs ran a standardized version of a depletion paradigm with a large combined
sample and found an overall effect close to zero (d = 0.04).

Output:
{"conflicting_claim": "Prior exertion of self-control reduces performance on later self-control tasks (ego depletion).",
 "conflict_type": "replication_failure",
 "explanation": "Paper A reports a depletion effect in a single experiment. Paper B repeats a standardized paradigm across many labs with a large sample and finds an effect near zero. Because Paper B tests the same effect directly and cannot reproduce it, this is a replication failure rather than a scope difference."}

Now do the same for the real task below.

"""
FEW_SHOT = ("You are helping to analyze scientific literature.\n\n" + EXAMPLE + PAPERS + "\n" + JSON_SPEC)

STRATEGIES = {"zero_shot": ZERO_SHOT, "structured": STRUCTURED, "few_shot": FEW_SHOT}


def call_model(provider, model, prompt, retries=4):
    """Send one prompt (temperature 0) and return the text of the reply."""
    for attempt in range(retries):
        try:
            if provider == "gemini":
                from google import genai
                from google.genai import types
                client = genai.Client()  # reads GEMINI_API_KEY
                resp = client.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0, max_output_tokens=4000,
                        response_mime_type="application/json"))
                return resp.text or ""
            import anthropic
            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
            resp = client.messages.create(model=model, max_tokens=1000, temperature=0,
                                          messages=[{"role": "user", "content": prompt}])
            return resp.content[0].text
        except Exception as e:  # rate limit etc.
            wait = 20 * (attempt + 1)
            print(f"  error: {e}\n  retrying in {wait}s ...")
            time.sleep(wait)
    raise RuntimeError("Model call failed after retries")


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    return json.loads(m.group(0) if m else text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["gemini", "anthropic"], default="gemini")
    ap.add_argument("--model", default=None,
                    help="default: gemini-3.8-flash (gemini) or claude-sonnet-5-5 (anthropic)")
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    ap.add_argument("--pairs", nargs="+", default=["pair1", "pair2", "pair3"])
    args = ap.parse_args()

    if args.model is None:
        args.model = "gemini-3.8-flash" if args.provider == "gemini" else "claude-sonnet-5-5"
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    rows = []

    for pair in args.pairs:
        gold = json.loads((ROOT / "data/gold" / f"{pair}.json").read_text(encoding="utf-8"))
        fields = dict(
            title_a=gold["paper_a"]["title"], title_b=gold["paper_b"]["title"],
            text_a=(ROOT / "data/texts" / f"{pair}_a.txt").read_text(encoding="utf-8").strip(),
            text_b=(ROOT / "data/texts" / f"{pair}_b.txt").read_text(encoding="utf-8").strip())
        for name in args.strategies:
            prompt = STRATEGIES[name].replace("{title_a}", fields["title_a"]) \
                .replace("{title_b}", fields["title_b"]) \
                .replace("{text_a}", fields["text_a"]).replace("{text_b}", fields["text_b"])
            raw = call_model(args.provider, args.model, prompt)
            try:
                pred = parse_json(raw)
            except json.JSONDecodeError:
                pred = {"conflicting_claim": "", "conflict_type": "PARSE_ERROR", "explanation": raw}
            (out_dir / f"{pair}_{name}.json").write_text(encoding="utf-8", data=json.dumps(
                {"pair_id": gold["pair_id"], "strategy": name, "provider": args.provider, "model": args.model,
                 "prediction": pred, "raw_output": raw}, indent=2, ensure_ascii=False))
            rows.append({
                "pair": pair, "strategy": name,
                "gold_type": gold["conflict_type"], "pred_type": pred.get("conflict_type"),
                "type_correct": pred.get("conflict_type") == gold["conflict_type"],
                "claim_matches_gold (manual y/n)": "", "explanation_score_1to5 (manual)": "",
                "notes": ""})
            print(pair, name, pred.get("conflict_type"))
            time.sleep(5)  # stay under free-tier rate limits

    with open(ROOT / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
