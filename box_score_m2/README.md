---
title: Box Score
emoji: 📋
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
short_description: Meeting transcript to a checked recap (class demo)
---

# Box Score (Milestone II)

Box Score turns a meeting transcript into a checked recap: action items, decisions, and open questions, each tied to the transcript line it came from.

- **Extractor agent** (Milestone I): a LangGraph tool loop on Gemini. Tools: `get_transcript_overview`, `read_transcript`, `search_transcript`, `record_items`, `remove_item`, `finish`. It stops when it calls `finish()` or when the max-iteration guard trips (10 steps).
- **Critic agent** (new): a separate Gemini call with its own prompt. It sees only the cited lines plus 3 lines on each side, marks every item supported / weak / unsupported, and can fix the item's type. Unsupported items are dropped from the recap.
- **Human gate**: the only action, `send_recap_email`, is a stub (nothing is sent). It runs only after a person clicks Approve on a panel that shows the exact arguments.

## Files

| File | What it is |
|---|---|
| `app.py` | Gradio web app (public link) |
| `boxscore.py` | Extractor + Critic pipeline, caps, recap and email draft |
| `gemini_chat.py` | Gemini REST client (keeps Gemini 3 thought signatures, caps output tokens) |
| `eval/run_eval.py` | Evaluation harness: runs every case k times, reports pass@1 and pass^k |
| `eval/cases.json` | 12 test cases with known-good answers and grading checks |
| `eval/transcripts/` | Transcripts used by the cases (2 real AMI meetings from QMSum, 10 written for the tests) |
| `transcripts/` | Samples offered in the app |
| `GOVERNANCE.md` | Data, human gate, what a stranger can and cannot do, accountable person |

## Run it

```
python3 -m pip install -r requirements.txt
export GOOGLE_API_KEY="your-key"
export GEMINI_MODEL=gemini-3.5-flash      # optional; this is the default

python3 app.py                            # local only
SHARE=1 python3 app.py                    # public https://xxxx.gradio.live link
python3 eval/run_eval.py                  # eval: 12 cases x 3 runs
python3 eval/run_eval.py --offline        # checks the harness itself, no API key needed
```

On a Hugging Face Space, add `GOOGLE_API_KEY` under Settings → Variables and secrets. The key is only read from the environment and never shown in the app.

## Limits (public link)

Transcript: 800 lines / 60,000 characters. Extractor: 10 steps, 6 tool calls per step, 40 items. Output: 8,192 tokens per model call (4,096 for the Critic). Runs: 5 per visit, 60 per day for the whole app (`MAX_RUNS_PER_SESSION`, `MAX_RUNS_PER_DAY`).

Accountable person: Namdi Nantambu.
