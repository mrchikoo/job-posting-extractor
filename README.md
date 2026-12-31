# jobex – structured fields from German/English job postings

`jobex` turns a raw job posting into typed fields: **role type** (Werkstudent, Praktikum, Vollzeit, Ausbildung, …),
**hours/week**, **language requirements (with CEFR level)**, **salary**, **application deadline**, **location**
and **remote policy**. Every field comes back as `value + confidence + source (rule | ner | llm) + evidence span`
(character offsets into your input), so a downstream user can always see *why* a value was extracted.

It is a cleaned-up version of the extraction step I use for my own job search in Germany, where the interesting problems are
very German: `20 Std./Woche`, `12,50 €/Std.`, `bis zum 31.01.`, `Deutsch C1`, `Homeoffice nicht möglich`.

```console
$ jobex extract examples/werkstudent_de.txt --today 2026-11-15
field           value                  conf  source  evidence
role_type       werkstudent            0.95  rule    'Werkstudent'
hours_per_week  20 h/week              0.93  rule    '20 Std./Woche'
languages       German C1, English B2  0.90  rule    'Deutsch (C1'; 'Englisch (B2'
salary          15.5 EUR/hour          0.85  rule    '15,50 € pro Stunde'
deadline        2027-01-15             0.93  rule    '15.01.2027'
location        München                0.90  rule    'München'
remote_policy   hybrid                 0.75  rule    'Homeoffice'
```

## Architecture

```mermaid
flowchart LR
    T[raw posting text] --> R[1 Rules layer<br/>regex + context heuristics<br/>role, hours, salary, deadline,<br/>languages, remote, cue-based location]
    R --> N[2 NER layer<br/>spaCy de_core_news_sm<br/>free-text location: 'in Hamburg']
    N --> D{field null or<br/>confidence < 0.6?}
    D -- no --> O[ExtractionResult<br/>value + confidence + source + evidence]
    D -- yes --> L[3 LLM fallback<br/>LLMProvider interface]
    L -- ANTHROPIC_API_KEY set --> A[AnthropicProvider<br/>JSON out, verbatim evidence quote required]
    L -- no key --> Z[NullProvider<br/>field stays null, confidence 0.0]
    A --> V[validate type/enum + locate quote in text<br/>unverifiable quote ⇒ confidence halved]
    V --> O
    Z --> O
```

* **Rules first** (`src/jobex/rules.py`): high precision on things that have a regular surface form. Context matters more than the
  pattern: a date after `befristet bis zum` is a contract end, not a deadline; `€25M Series B` is not a salary; `German Aerospace Analytics`
  is not a language requirement; `Deutschkenntnisse sind nicht erforderlich` is a *negative* one; `abgeschlossene Ausbildung` in the
  requirements does not make the job an *Ausbildung*.
* **NER second** (`ner.py`): the stock spaCy German model (`de_core_news_sm`) only knows PER/LOC/ORG/MISC, so in this project it
  contributes **location** for mentions that no cue-based rule covers (`… Agentur in Hannover …`). NER candidates are accepted only
  with an `in/bei/Standort…` context cue (precision guard). I did *not* fine-tune a model; see Limitations.
* **LLM last** (`llm.py`, `pipeline.py`): only fields that are still null or below `llm_threshold` (default 0.6) are sent, through a
  provider-agnostic `LLMProvider` protocol. `AnthropicProvider` (model via `JOBEX_LLM_MODEL`, default `claude-haiku-5-5`) is used when
  `ANTHROPIC_API_KEY` is set. The model must return a verbatim evidence quote; the pipeline locates it in the text, validates the value
  (enums, ranges, ISO dates) and discounts answers whose quote cannot be found. Without a key, nothing breaks: the field is `null`,
  `confidence: 0.0`, `source: null`, and `meta.warnings` says why.
* Confidence values are **hand-set heuristics, not calibrated probabilities.**

Privacy: when an LLM provider is active, posting text for ambiguous fields is sent to that provider. `--no-llm` / `use_llm:false` disables it.

## Install and use

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,llm]"
python -m spacy download de_core_news_sm        # optional: without it NER is skipped (warning in meta)

jobex extract examples/werkstudent_de.txt          # table;  add --json for JSON, --no-ner, --no-llm, --today YYYY-MM-DD
jobex serve --port 8000                            # API + demo page at http://127.0.0.1:8000/
pytest                                             # 100 tests
jobex eval --out results                           # reproduce the numbers below
```

API (`jobex serve`, or `docker build -t jobex . && docker run -p 7860:7860 jobex`):

```bash
curl -s localhost:8000/health
curl -s localhost:8000/extract -H 'content-type: application/json' \
  -d '{"text": "Praktikum Marketing (m/w/d) in Hamburg ... Bewerbung bis 15.12.2026", "today": "2026-11-15", "use_llm": false}'
```

`today` is the reference date for deadlines without a year (`bis 15.01.` resolves to the next 15 January).
Deadlines are never guessed beyond that: no year *and* no cue ⇒ null.

**Demo page** (`demo/index.html`, no build step, no external requests): paste a posting, see the evidence highlighted per field.
Hosting options: Hugging Face Space (Docker SDK; the `Dockerfile` already listens on 7860) or Render (honours `$PORT`) serve API + page
together; or host `demo/index.html` on GitHub Pages and put the API's URL into the page's "API base URL" box (CORS is open by default,
restrict with `JOBEX_CORS`). *Nothing has been deployed.*

## Evaluation

**Data.** 90 postings (48 German, 42 English) in `data/`, **all synthetic**: I wrote them (with an AI assistant) to look like real ads and
labelled them myself, including deliberately tricky cases (contract end vs. deadline, funding amounts, negated language requirements,
company names that look like languages, multi-year apprenticeship pay, "Vollzeit/Teilzeit", …). No real ads, no real companies.
Because author and labeller are the same, labelling bias is not measured.

* `dev` (66 postings): written **before** the rules and used to develop them. Treat these numbers as training-set numbers.
* `heldout` (24 postings, messier style): written after I froze the rules in git commit `592f91f`. I ran it once and kept the output
  (`results/heldout_frozen_rules_592f91f/`). It exposed several generic bugs (currency/number tokenisation, negation scope, deadline cue wording, NER span trimming), which I then fixed (and `jobex` is evaluated again below), so
  **the post-fix heldout numbers are no longer clean held-out numbers**; the "frozen" column is the honest estimate.

**Metrics.** Strict per-field scoring: a prediction is a TP only if it equals the gold value (hours: min and max; salary: min, max and
period; location: city, `München`=`Munich`); a wrong value counts as both FP and FN; predicting something where gold is null is an FP.
Languages are scored per (language, CEFR) item, and separately by language name only. All numbers below are exactly what `jobex eval`
prints (precision / recall / F1).

Held-out split, **frozen rules** (n=24; support = number of gold values):

| Field | support | rules only | hybrid (rules + NER) |
|---|---|---|---|
| role_type | 20 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| hours_per_week | 14 | 1.00 / 0.93 / 0.96 | 1.00 / 0.93 / 0.96 |
| salary | 22 | 0.91 / 0.91 / 0.91 | 0.91 / 0.91 / 0.91 |
| deadline | 11 | 1.00 / 0.73 / 0.84 | 1.00 / 0.73 / 0.84 |
| location | 22 | 1.00 / 0.36 / 0.53 | 0.93 / 0.59 / 0.72 |
| remote_policy | 9 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| languages (name) | 32 | 1.00 / 0.97 / 0.98 | 1.00 / 0.97 / 0.98 |
| languages (name + CEFR) | 32 | 1.00 / 0.97 / 0.98 | 1.00 / 0.97 / 0.98 |
| **micro-avg** | 130 | 0.98 / 0.84 / 0.90 | 0.97 / 0.88 / 0.92 |

Same held-out split after fixing the bugs it exposed (no longer clean) and the dev split (rules were developed on it):

| Field | heldout, rules | heldout, hybrid | dev, rules | dev, hybrid |
|---|---|---|---|---|
| role_type | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| hours_per_week | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| salary | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| deadline | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| location | 1.00 / 0.36 / 0.53 | 1.00 / 0.64 / 0.78 | 1.00 / 0.64 / 0.78 | 1.00 / 0.79 / 0.88 |
| remote_policy | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| languages (name+CEFR) | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| **micro-avg** | 1.00 / 0.89 / 0.94 | 1.00 / 0.94 / 0.97 | 1.00 / 0.94 / 0.97 | 1.00 / 0.97 / 0.98 |

How to read this honestly:

* The 100% rows on `dev` mostly show that I can write regexes for postings I wrote myself. The frozen held-out column
  (n=24, a handful of gold values per field, so ±0.1 is noise) is the number to quote: roughly **0.9 micro-F1 for rules, 0.92 for
  rules+NER**, with deadline phrasing and salary range merging as the main misses.
* **NER's contribution is location and only location**: +0.19 F1 on the frozen held-out split (0.53 → 0.72), +0.10 on dev. Every other
  field is identical between the two configurations, by construction.
* **Location is the weak field**: a bare city (`Hamburg. Full-time …`, `Bauplan Süd GmbH · München`) has no cue for rules and no
  preposition for the NER guard. Recall is 0.64 on the post-fix held-out split even with NER.
* **The LLM layer is not evaluated.** There was no `ANTHROPIC_API_KEY` in the environment where this was built, so `hybrid+LLM` was not
  run (`jobex eval --with-llm` runs it when a key is present and otherwise prints "NOT RUN"). It is covered by unit tests against a fake
  client (call only for missing/low-confidence fields, evidence verification, garbage rejection, graceful failure), **not** against the
  live API. I make no claim about how much it would improve location recall.

## Hosting (Docker / Hugging Face Space)

```bash
docker build -t jobex . && docker run --rm -p 7860:7860 jobex     # demo at http://localhost:7860
```

Built and run locally; `/health`, `/extract`, the demo page and the limits below were checked against the container.

**Public-demo safety.** The only thing that costs money is the optional LLM fallback, so it is gated:

| Guard | Default | Env var |
|---|---|---|
| LLM exists only if a key is set **server-side** | no key = LLM off | `ANTHROPIC_API_KEY` |
| LLM kill switch | on | `JOBEX_LLM=off` |
| LLM requests per IP per hour | 10 | `JOBEX_LLM_PER_IP_HOUR` |
| LLM requests per day, all users | 100 | `JOBEX_LLM_DAILY_CAP` |
| `POST` rate limit per IP per minute | 30 (then HTTP 429) | `JOBEX_RATE_PER_MIN` |
| Posting length | 20,000 chars (HTTP 413) | `JOBEX_MAX_CHARS` |
| Request body | 4 x max chars + 2 KB (HTTP 413) | derived |

When an LLM cap is hit the request still succeeds (rules + NER) with a note in `meta.warnings`. Limits are in-memory and
per process, so they reset on restart and are not shared across replicas. The Docker image sets `JOBEX_TRUST_PROXY=1`
(uses the last `X-Forwarded-For` entry, as set by the platform proxy); leave it unset when not behind a proxy.

**Deploy to a Hugging Face Space** (creates a private Space by default; prompts before doing anything):

```bash
scripts/deploy_hf_space.sh <hf-user>/<space-name> [--public]
```

The Space front-matter lives in `deploy/hf_space_frontmatter.yml` and is prepended to the README at deploy time.
The script does not upload any API key; add `ANTHROPIC_API_KEY` yourself under Space Settings, or leave it unset.

## Limitations

* Synthetic, self-labelled, small eval set (see above); no inter-annotator agreement; real-world postings are messier (HTML, tables,
  sentences split across lines, multiple jobs per page).
* Each field has one value. Postings with several locations or several role types get the first match; "Vollzeit oder Teilzeit" resolves to
  `vollzeit` with confidence 0.6. Salary for part-time vs. full-time, term-time vs. semester-break hours: first/most plausible wins.
* The title is assumed to be the first non-empty line. Postings that start with a company blurb weaken role-type detection (body fallback, lower confidence).
* Salary period is guessed from magnitude when missing (flagged `period_inferred`, confidence ≤ 0.66); only EUR is recognised; `ab 15 €` becomes 15–15.
* Language requirements are mapped to a closed list of 12 languages; descriptive levels (`fließend`) are kept as `level_text`, never converted to CEFR.
* Remote policy needs explicit wording; "Remote möglich" gets low confidence, "Homeoffice" alone is read as `hybrid`.
* The stock German NER model is used as is (small model, weaker on English text). A fine-tuned German BERT/NER on labelled postings is the obvious next step but needs real labelled data, which I did not want to fabricate.
* Offsets are code-point offsets of the input after a length-preserving whitespace normalisation (`\xa0` → space); the demo handles this for emoji.
* The Dockerfile was built and run locally (health, extract, demo, rate/size limits checked) but the image has not been deployed anywhere. The LLM fallback has never been run against the live Anthropic API.

## Layout

```
src/jobex/   schema.py (pydantic) · rules.py · ner.py · llm.py · pipeline.py · api.py · cli.py · evaluation.py
data/        postings_de.txt, postings_en.txt (dev), postings_heldout.txt – synthetic, gold on line 2 of each entry
demo/        index.html – static demo page      tests/   100 pytest tests      results/  eval output (md + json)
```

Dev note: `pytest>=9` crashes on CPython 3.10.0 (`NodeId._str_cache`); `pyproject.toml` pins `pytest<9`.
