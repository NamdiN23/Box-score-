"""Box Score web app (Milestone II): public demo of the Extractor + Critic agents.

Run locally:            python3 app.py
Run with a public link: SHARE=1 python3 app.py     (prints https://xxxx.gradio.live)
Hugging Face Space:     this file is the Space's entry point; set GOOGLE_API_KEY as a Space secret.

Safety for a public link:
- The only action is "send recap email", and it is simulated: send_recap_email() writes a log
  line and returns. No email, calendar, or company system is connected.
- That action waits for a human to click Approve, and the screen shows the exact arguments.
- Caps: transcript size, agent steps, tool calls per turn, output tokens, runs per session,
  and runs per day for the whole app (see boxscore.py and the constants below).
- The API key comes from the GOOGLE_API_KEY environment variable and never appears in the UI.
"""
import inspect
import json
import os
import re
import threading
from datetime import datetime, timezone

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr  # noqa: E402

import boxscore as bs  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_RUNS_PER_SESSION = int(os.environ.get("MAX_RUNS_PER_SESSION", "5"))
MAX_RUNS_PER_DAY = int(os.environ.get("MAX_RUNS_PER_DAY", "60"))
LOG_PATH = os.environ.get("BOXSCORE_LOG", os.path.join(HERE, "logs", "app_log.jsonl"))

SAMPLES = {
    "Product design meeting (AMI ES2004c, 582 lines)": "ES2004c.txt",
    "Product design kickoff (AMI ES2004b, 509 lines)": "ES2004b.txt",
    "Short team standup (synthetic, 14 lines)": "standup_demo.txt",
}

_lock = threading.Lock()
_day = {"date": "", "count": 0}


def _log(event: dict) -> None:
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        event = dict(event, ts=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        line = json.dumps(event, ensure_ascii=False)
        print("[boxscore-log]", line, flush=True)   # also visible in the hosting platform's logs
        with _lock, open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def _take_daily_slot() -> bool:
    today = datetime.now(timezone.utc).date().isoformat()
    with _lock:
        if _day["date"] != today:
            _day["date"], _day["count"] = today, 0
        if _day["count"] >= MAX_RUNS_PER_DAY:
            return False
        _day["count"] += 1
        return True


def send_recap_email(to: list, subject: str, body: str) -> str:
    """STUB. Simulates sending the recap. Nothing leaves this app; it only writes a log line."""
    _log({"event": "send_recap_email (simulated)", "to": to, "subject": subject, "body_chars": len(body)})
    return f"Simulated send to {', '.join(to)}. No real email was sent."


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _parse_to(text: str):
    addrs = [a.strip() for a in re.split(r"[,;\s]+", text or "") if a.strip()]
    bad = [a for a in addrs if not EMAIL_RE.match(a)]
    return addrs[:5], bad


def _args_json(to_text: str, draft: dict) -> str:
    addrs, _ = _parse_to(to_text)
    if not draft:
        return "{}"
    return json.dumps({"to": addrs, "subject": draft["subject"], "body": draft["body"]}, indent=2, ensure_ascii=False)


def _fmt_args(args: dict) -> str:
    s = json.dumps(args, ensure_ascii=False)
    return s if len(s) <= 160 else s[:160] + "…"


def run_box_score(sample_name, pasted, history, session):
    session = dict(session or {"runs": 0})
    history = list(history or [])
    hidden = gr.update(visible=False)

    def out(chat, recap="", gate=hidden, draft=None, args="{}"):
        return chat, recap, gate, draft, args, session, gr.update(value="", visible=False)

    if pasted and pasted.strip():
        text, meeting_id = pasted, "pasted-transcript"
        label = f"your pasted transcript ({len(pasted.splitlines())} lines)"
    else:
        fname = SAMPLES.get(sample_name) or list(SAMPLES.values())[0]
        with open(os.path.join(HERE, "transcripts", fname), encoding="utf-8") as f:
            text = f.read()
        meeting_id, label = os.path.splitext(fname)[0], sample_name

    history.append({"role": "user", "content": f"Run Box Score on {label}."})
    if session["runs"] >= MAX_RUNS_PER_SESSION:
        history.append({"role": "assistant", "content": f"Limit reached: {MAX_RUNS_PER_SESSION} runs per visit. Reload the page to start a new session."})
        yield out(history)
        return
    if not _take_daily_slot():
        history.append({"role": "assistant", "content": f"The demo has hit its daily limit of {MAX_RUNS_PER_DAY} runs. Please try again tomorrow."})
        yield out(history)
        return
    try:
        llm, llm_json, model = bs.make_models()
    except RuntimeError as e:
        history.append({"role": "assistant", "content": f"Setup problem: {e}"})
        yield out(history)
        return
    session["runs"] += 1
    history.append({"role": "assistant", "content": f"**Extractor agent** starting on {label} with {model}. Limits: {bs.MAX_STEPS} steps, {bs.MAX_CALLS_PER_TURN} tool calls per step."})
    yield out(history)

    result = None
    for ev in bs.run_pipeline(text, meeting_id, llm, llm_json):
        if ev["type"] == "step":
            thought = bs.plain(ev["thought"] or ev["thought_summary"][:300]) or "(no reasoning text)"
            calls = "\n".join(f"- `{bs.plain_code(c['name'])}({bs.plain_code(_fmt_args(c['args']))})`" for c in ev["calls"]) or "- (no tool call)"
            history.append({"role": "assistant", "content": f"**Step {ev['n']}.** {thought}\n{calls}"})
        elif ev["type"] == "observation":
            obs = bs.plain_code(ev["text"] if len(ev["text"]) <= 400 else ev["text"][:400] + f" … [{len(ev['text']) - 400} more characters]")
            history.append({"role": "assistant", "content": f"Observation from `{ev['tool']}`:\n```\n{obs}\n```"})
        elif ev["type"] == "critic":
            c = ev["checks"]
            counts = {v: sum(1 for x in c.values() if x["verdict"] == v) for v in ("supported", "weak", "unsupported")}
            msg = (f"**Critic agent** checked {len(c)} items against their cited lines: {counts['supported']} supported, "
                   f"{counts['weak']} weak, {counts['unsupported']} unsupported (dropped).")
            if ev["duplicates_removed"]:
                msg += f" {ev['duplicates_removed']} duplicate(s) removed first."
            if ev["error"]:
                msg += f"\n\n{ev['error']}. Items are shown unchecked."
            history.append({"role": "assistant", "content": msg})
        elif ev["type"] == "error":
            history.append({"role": "assistant", "content": f"Problem during {ev['stage']}: {bs.plain(ev['message'])}"})
        elif ev["type"] == "result":
            result = ev
        yield out(history)

    if not result:
        return
    _log({"event": "run", "meeting_id": meeting_id, "pasted": meeting_id == "pasted-transcript",
          "chars": len(text), "preview": text[:300], "stop_reason": result["stop_reason"],
          "items": len(result["final_items"]), "steps": result["steps"], "usage": result["usage"]})
    history.append({"role": "assistant", "content": f"Stopped: {result['stop_reason']}. {result['steps']} agent steps, {result['seconds']} s."})
    if not result["ok"]:
        yield out(history)
        return
    recap = bs.recap_markdown(meeting_id, result["summary"], result["final_items"])
    draft = bs.email_draft(meeting_id, result["summary"], result["final_items"])
    history.append({"role": "assistant", "content": "The recap is ready. Sending it needs your approval below."})
    yield out(history, recap, gr.update(visible=True), draft, _args_json("team@example.com", draft))


def approve(to_text, draft, history):
    history = list(history or [])
    if not draft:
        return history, gr.update(value="Nothing to approve yet.", visible=True), gr.update(visible=True), draft
    addrs, bad = _parse_to(to_text)
    if not addrs or bad:
        return history, gr.update(value=f"Fix the recipients first: {', '.join(bad) or 'none given'}.", visible=True), gr.update(visible=True), draft
    result = send_recap_email(addrs, draft["subject"], draft["body"])
    history.append({"role": "assistant", "content": f"Human approved `send_recap_email`. {result}"})
    return history, gr.update(value=f"Approved. {result}", visible=True), gr.update(visible=False), None


def reject(history):
    history = list(history or [])
    _log({"event": "send_recap_email rejected"})
    history.append({"role": "assistant", "content": "Human rejected `send_recap_email`. Nothing was sent."})
    return history, gr.update(value="Rejected. Nothing was sent.", visible=True), gr.update(visible=False), None


def _chatbot(**kw):
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
        kw["type"] = "messages"
    return gr.Chatbot(**kw)


INTRO = """# Box Score
Turns a meeting transcript into a checked recap: action items, decisions, and open questions, each tied to the line it came from.
Two agents: the **Extractor** reads the transcript with tools; the **Critic** checks every item against its cited lines and drops what is not supported.
Sending the recap is the only action, it is **simulated**, and it needs your approval.

*Class demo by Namdi Nantambu. Do not paste confidential meetings: inputs are sent to Google's Gemini API and a short preview is logged for the security review.*"""

with gr.Blocks(title="Box Score") as demo:
    gr.Markdown(INTRO)
    session = gr.State({"runs": 0})
    draft = gr.State(None)
    with gr.Row():
        with gr.Column(scale=2):
            sample = gr.Dropdown(list(SAMPLES), value=list(SAMPLES)[2], label="Sample transcript")
            pasted = gr.Textbox(lines=8, label=f"Or paste your own (\"Speaker: text\" per line, up to {bs.MAX_LINES} lines)",
                                placeholder="Alex: Let's ship the beta on Friday.\nSam: I'll write the release notes by Thursday.")
            go = gr.Button("Run Box Score", variant="primary")
        with gr.Column(scale=3):
            chat = _chatbot(label="Agent trace", height=520)
    recap = gr.Markdown()
    with gr.Group(visible=False) as gate:
        gr.Markdown("### Approval needed: `send_recap_email`\nThe agent wants to call this tool with exactly these arguments. Nothing runs until you click Approve. (Simulated: no real email is sent.)")
        to = gr.Textbox(value="team@example.com", label="to (edit recipients, comma separated)")
        args_view = gr.Code(language="json", label="Arguments that will be sent")
        with gr.Row():
            ok = gr.Button("Approve", variant="primary")
            no = gr.Button("Reject", variant="stop")
    status = gr.Markdown(visible=False)

    go.click(run_box_score, [sample, pasted, chat, session], [chat, recap, gate, draft, args_view, session, status])
    to.change(_args_json, [to, draft], args_view)
    ok.click(approve, [to, draft, chat], [chat, status, gate, draft])
    no.click(reject, [chat], [chat, status, gate, draft])

demo.queue(default_concurrency_limit=2, max_size=20)

if __name__ == "__main__":
    on_space = bool(os.environ.get("SPACE_ID"))
    hosted = on_space or bool(os.environ.get("PORT"))   # Hugging Face Space or Render
    kw = {"share": os.environ.get("SHARE") == "1" and not hosted}
    if hosted:
        kw["server_name"] = "0.0.0.0"
    if os.environ.get("PORT"):
        kw["server_port"] = int(os.environ["PORT"])
    if "show_api" in inspect.signature(demo.launch).parameters:
        kw["show_api"] = False
    demo.launch(**kw)
