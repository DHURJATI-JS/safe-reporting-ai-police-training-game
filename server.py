#!/usr/bin/env python3
"""
A standalone PoliceAI Command training game (part of the PoliceAI Command project).

Runs with Python 3.10+ and NOTHING else installed - only the standard library:

    python3 server.py          (or double-click run-mac.command / run-linux.sh / run-windows.bat)

It opens http://127.0.0.1:<port>/ in your browser. Which game this folder plays,
the port and the AI addresses are in config.json (see README.md).

How it works, in plain words:
- The browser shows a 3D police-station desk (Three.js, bundled - no internet needed)
  with up to four characters.
- ONE AI model secretly plays all of them. You type (or speak) to them; they answer.
- When you conclude, an AI judge scores how you handled the case, and the result is
  saved in results/.
- If no AI can be reached, scripted characters and a rule-based judge take over, so
  the game always works - even completely offline.

Security, even though it is a small local app: a strict Content-Security-Policy with a
per-request nonce, no iframes, CSRF tokens on every POST, a Host-header allow-list
(protects against "DNS rebinding"), request-size limits, a per-address AI rate limit,
and caps on everything that could grow: games in memory, saved result files, connections
(and the time a request may take to arrive). A saved result is shown only to the browser that
played the game (in classroom mode the computer running the game also sees all of them) -
never to other players.
"""
from __future__ import annotations

import functools
import hashlib
import hmac
import html
import ipaddress
import json
import math
import os
import random
import re
import secrets
import socket
import sys
import threading
import time
import webbrowser
from collections import OrderedDict, deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

if sys.version_info < (3, 10):
    sys.exit("This game needs Python 3.10 or newer (python.org/downloads).")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from game_core import ai_client, catalog, engine, scoring  # noqa: E402

MAX_BODY = 64 * 1024              # biggest request we accept (bytes)
MAX_SESSIONS = 50                 # games kept in memory at once (see _make_room for who makes way)
GAME_IDLE_SECONDS = 20 * 60       # an unfinished game untouched this long may be closed to make room
MAX_TURNS_CAP = 15
LINE_CHARS = 1000
DECISION_CHARS = 2000
RESULTS_LISTED = 100              # finished games shown on the "My results" page
MAX_RESULTS = 500                 # result files kept in results/ (the oldest are deleted)
IDLE_SECONDS = 30                 # a connection that sends nothing for this long is closed (frees its thread)
REQUEST_SECONDS = 20              # a whole request (first line, headers, body) must arrive within this time
MAX_CONNECTIONS = 200             # requests handled at once (one thread each); more get "busy, retry"
COOKIE_DAYS = 365                 # a browser keeps its id (and so its "My results") this long after its LAST visit
SECRET = secrets.token_bytes(32)  # new at every start: browser tokens reset when the server restarts
SESSION_ID = re.compile(r"[A-Za-z0-9_-]{8,32}")
VOICE_KEYS = ("rms_db", "loud_var", "pitch_hz", "pitch_var", "speak_seconds", "wpm", "peak_db")
COUNTRIES = [("IN", "India"), ("GB", "United Kingdom"), ("IE", "Ireland"), ("US", "United States"), ("CA", "Canada"),
             ("AU", "Australia"), ("NZ", "New Zealand"), ("DE", "Germany"), ("FR", "France"), ("IT", "Italy"),
             ("ES", "Spain"), ("NL", "Netherlands"), ("JP", "Japan"), ("KR", "South Korea")]


# ------------------------------------------------------------------ settings
def load_config() -> dict:
    """config.json, then environment variables (they win), e.g. GAME_PORT=8600 python3 server.py"""
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    env = os.environ
    if env.get("GAME_PORT"):
        cfg["port"] = int(env["GAME_PORT"])
    if env.get("GAME_HOST"):
        cfg["host"] = env["GAME_HOST"]
    if env.get("GAME_COUNTRY"):
        cfg["country"] = env["GAME_COUNTRY"].upper()[:2]
    if env.get("GAME_ALLOWED_HOSTS"):
        cfg["allowed_hosts"] = [h.strip().lower() for h in env["GAME_ALLOWED_HOSTS"].split(",") if h.strip()]
    if env.get("GAME_OPEN_BROWSER", "").lower() in ("0", "false", "no"):
        cfg["open_browser"] = False
    if env.get("GAME_AI_CALLS_PER_MINUTE"):
        cfg["ai_calls_per_minute"] = int(env["GAME_AI_CALLS_PER_MINUTE"])
    ai = cfg.setdefault("ai", {})
    for key, var in (("gateway_url", "AI_GATEWAY_URL"), ("gateway_key", "AI_GATEWAY_KEY"),
                     ("gateway_model", "AI_GATEWAY_MODEL"), ("local_url", "LOCAL_LLM_URL"),
                     ("local_key", "LOCAL_LLM_KEY"), ("local_model", "LOCAL_LLM_MODEL")):
        if var in env:
            ai[key] = env[var]
    return cfg


CONFIG = load_config()
GAME = catalog.GAMES[CONFIG["game"]]
MAX_TURNS = min(GAME.max_turns, MAX_TURNS_CAP)
PASS_MARK = int(CONFIG.get("pass_mark", 60))
RESULTS = HERE / "results"
ALLOWED_HOSTS = {h.lower() for h in CONFIG.get("allowed_hosts", ["127.0.0.1", "localhost"])}
# AI calls per minute from ONE network address - protects a shared AI gateway. Raise it when many players
# share one address (a classroom behind one router or proxy): "ai_calls_per_minute" or GAME_AI_CALLS_PER_MINUTE.
AI_CALLS_PER_MINUTE = max(1, min(100_000, int(CONFIG.get("ai_calls_per_minute", 30))))


def _is_classroom(host: str) -> bool:
    """Classroom mode: the server also accepts other devices (GAME_HOST=0.0.0.0 or a network address/name)."""
    try:
        return not ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return host.strip().lower() != "localhost"


CLASSROOM = _is_classroom(str(CONFIG.get("host", "127.0.0.1")))
# Headers a proxy adds to a request it passes on. Behind a proxy on this computer (for example one that adds HTTPS,
# which browsers need for the microphone) every player's request comes from 127.0.0.1, so a request carrying one of
# these is never taken for this computer itself (see Handler._results_owner).
PROXY_HEADERS = ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto", "X-Real-IP", "Via")


# ------------------------------------------------------------------ sessions
class Session:
    """One play-through, kept in memory (the result is also saved to results/)."""

    def __init__(self, sid: str, owner: str, scenario: dict) -> None:
        self.id, self.owner, self.scenario = sid, owner, scenario
        self.history = [{"turn": 0, "officer": "", "emotion": "", "event": "",
                         "lines": catalog.opening_lines(scenario)}]
        self.tension = GAME.start_tension
        self.turn_count = 0
        self.status = "active"            # active | finished | abandoned
        self.degraded = False             # True once scripted lines had to stand in for the AI
        self.degraded_reasons: set[str] = set()     # why: "unavailable" and/or "unusable" (see ai_turn)
        self.lock = threading.Lock()      # one turn at a time (double clicks, two tabs)
        self.last_seen = time.monotonic() # last time the player opened or played this game


SESSIONS: "OrderedDict[str, Session]" = OrderedDict()
SESSIONS_LOCK = threading.Lock()


def _make_room() -> bool:
    """Forget one game so a new one fits (the caller holds SESSIONS_LOCK). A finished or abandoned game goes
    first (its result is already saved on disk), then a game nobody touched for GAME_IDLE_SECONDS.
    A game someone is still playing is never dropped: returns False instead."""
    gone = next((sid for sid, s in SESSIONS.items() if s.status != "active"), None)
    if gone is None:
        gone, idlest = min(SESSIONS.items(), key=lambda item: item[1].last_seen)
        if time.monotonic() - idlest.last_seen < GAME_IDLE_SECONDS:
            return False
    del SESSIONS[gone]
    return True


def new_session(owner: str, country: str) -> Session | None:
    """Start a game. None when all MAX_SESSIONS games are still being played (the server is full).

    One unfinished game per browser: starting a new one ends the browser's previous one, so pressing
    "New game" again and again cannot fill every slot for 20 minutes."""
    scenario = catalog.build_scenario(GAME.key, country=country, seed=random.randrange(1, 2**31))
    session = Session(secrets.token_urlsafe(12), owner, scenario)
    with SESSIONS_LOCK:
        for other in SESSIONS.values():
            if other.status == "active" and hmac.compare_digest(other.owner, owner):
                other.status = "abandoned"
        if len(SESSIONS) >= MAX_SESSIONS and not _make_room():
            return None
        SESSIONS[session.id] = session
    return session


def get_session(sid: str, owner: str) -> Session | None:
    with SESSIONS_LOCK:
        session = SESSIONS.get(sid)
    if session is None or not hmac.compare_digest(session.owner, owner):
        return None
    session.last_seen = time.monotonic()
    return session


# -------------------------------------------------------- AI-call speed limit
_ai_calls: "OrderedDict[str, deque]" = OrderedDict()
_ai_calls_lock = threading.Lock()


TOO_MANY_AI_CALLS = "Too many requests - please wait a minute."


def allow_ai(ip: str | None) -> bool:
    """One more AI request from this network address? Counts it when allowed. play_turn and finish ask only once a
    request has passed their own checks, so a refused request (an empty or extra turn, a game already finished, a
    second click while the characters answer) never uses up the budget that everyone behind one router shares.
    None (a test calling play_turn or finish directly) is not limited."""
    if ip is None:
        return True
    now = time.monotonic()
    with _ai_calls_lock:
        stamps = _ai_calls.setdefault(ip, deque())
        _ai_calls.move_to_end(ip)
        while stamps and stamps[0] < now - 60:
            stamps.popleft()
        if len(stamps) >= AI_CALLS_PER_MINUTE:
            return False
        stamps.append(now)
        while len(_ai_calls) > 1000:
            _ai_calls.popitem(last=False)
    return True


def too_many_ai_calls(ip: str | None) -> tuple[int, dict]:
    """The answer to an AI request allow_ai refused: 429 with the seconds until this address's oldest request of the
    last minute leaves the window (at least 1) - "retry_after" here, the Retry-After header on the way out."""
    now = time.monotonic()
    with _ai_calls_lock:
        stamps = _ai_calls.get(ip or "")
        oldest = stamps[0] if stamps else now
    return 429, {"detail": TOO_MANY_AI_CALLS, "retry_after": max(1, math.ceil(oldest + 60 - now))}


# ----------------------------------------------------------- the game logic
def clean_line(text: object, limit: int) -> str:
    return re.sub(r"\s+", " ", str(text or "").replace("\x00", "")).strip()[:limit]


def clean_voice(voice: object) -> dict:
    """Keep only small numeric microphone measurements (never trust the browser blindly)."""
    out: dict = {}
    if not isinstance(voice, dict):
        return out
    for key in VOICE_KEYS:
        try:
            number = float(voice.get(key))
        except (TypeError, ValueError):
            continue
        if number == number and abs(number) != float("inf"):
            out[key] = round(max(-200.0, min(5000.0, number)), 2)
    return out


class UnusableReply(ValueError):
    """The AI answered, but neither its reply nor the one repair attempt could be used."""


def log_ai_problem(what: str, reason: str, problem: object) -> None:
    """One console line saying why scripted characters or the rule-based judge stood in, so whoever runs the game
    can tell an AI server that is down from a model that answers badly. Only the error is logged (never the reply,
    which may quote the officer); control characters are shown escaped, as in Handler.log_message."""
    detail = _CONTROL_CHARS.sub(lambda m: f"\\x{ord(m.group()):02x}", str(problem))[:200]
    sys.stdout.write(f"{time.strftime('%H:%M:%S')} AI {reason} for the {what}: {detail}\n")


def ai_turn(messages: list[dict], scenario: dict, tension: int, event: str | None,
            turn_no: int | None = None) -> tuple[dict, str]:
    """Ask the AI for the characters' lines; one repair attempt if the JSON is unusable.

    turn_no (the officer's turn) lets engine.parse_turn() drop lines of a caller whose call has not come in yet
    (catalog enters_at), in the reply and in the repaired reply alike.
    Raises ai_client.AIUnavailable when no AI answered, and UnusableReply when one answered but its reply could not
    be used even after the repair attempt (also when the repair then got no answer: the AI did answer once)."""
    text, provider = ai_client.chat(CONFIG, messages, json_mode=True, max_tokens=450, temperature=0.8)
    try:
        return engine.parse_turn(engine.parse_json_loose(text), scenario, previous_tension=tension,
                                 forced_event=event, turn_no=turn_no), provider
    except ValueError as problem:
        repair = messages + [
            {"role": "assistant", "content": text[:2000]},
            {"role": "user", "content": f"That reply was not usable ({problem}). Reply again with ONLY the JSON "
                                        "object in the required shape."},
        ]
        try:
            text2, provider = ai_client.chat(CONFIG, repair, json_mode=True, max_tokens=450, temperature=0.5)
            return engine.parse_turn(engine.parse_json_loose(text2), scenario, previous_tension=tension,
                                     forced_event=event, turn_no=turn_no), provider
        except (ai_client.AIUnavailable, ValueError) as again:
            raise UnusableReply(f"{problem}; repair: {again}") from again


def degraded_reason(reasons: set[str]) -> str:
    """A finished game's "ai_degraded_reason": "unavailable", "unusable", "both", or "" when the AI always answered."""
    return "both" if len(reasons) > 1 else next(iter(reasons), "")


ENDED = "This simulation was ended (a new one was started or it was abandoned) and will not be scored."


def play_turn(session: Session, text: object, voice: object, *, client_ip: str | None = None) -> tuple[int, dict]:
    """One turn (the caller holds session.lock). client_ip: the player's address, for the AI-call speed limit."""
    if session.status == "abandoned":           # another tab started a new game, or Abandon was pressed
        return 409, {"detail": ENDED}
    if session.status != "active":
        return 409, {"detail": "This simulation is already finished."}
    officer_text = clean_line(text, LINE_CHARS)
    if not officer_text:
        return 400, {"detail": "Say or type something to the characters first."}
    turn_no = session.turn_count + 1
    if turn_no > MAX_TURNS:
        return 409, {"detail": "This was the last turn. Press Conclude to finish and get your score."}
    if not allow_ai(client_ip):                     # only now: this turn goes to the AI
        return too_many_ai_calls(client_ip)
    measurements = clean_voice(voice)
    emotion = scoring.classify_emotion(measurements, officer_text)
    event = GAME.events.get(turn_no)
    reason, provider = "", ""             # why scripted lines stand in: "unavailable" or "unusable" (see ai_turn)
    try:
        messages = engine.turn_messages(session.scenario, session.history, officer_text, emotion=emotion, event=event,
                                        turn_no=turn_no, max_turns=MAX_TURNS, tension=session.tension)
        out, provider = ai_turn(messages, session.scenario, session.tension, event, turn_no)
    except ai_client.AIUnavailable as problem:
        reason = "unavailable"
        log_ai_problem(f"characters (turn {turn_no})", reason, problem)
    except ValueError as problem:
        reason = "unusable"
        log_ai_problem(f"characters (turn {turn_no})", reason, problem)
    if session.status == "abandoned":           # ended while the characters answered (a new game, Abandon): unplayed
        return 409, {"detail": ENDED}
    if reason:
        out = engine.fallback_turn(session.scenario, session.history, officer_text, turn_no=turn_no,
                                   tension=session.tension, event=event)
        session.degraded = True
        session.degraded_reasons.add(reason)
    session.history.append({"turn": turn_no, "officer": officer_text, "emotion": emotion, "lines": out["lines"],
                            "event": out["event"], "scripted": bool(reason)})    # scripted lines stood in
    session.turn_count, session.tension = turn_no, out["tension"]
    return 200, {"turn": turn_no, "max_turns": MAX_TURNS, "lines": out["lines"], "tension": out["tension"],
                 "event": out["event"], "emotion": emotion, "degraded": bool(reason), "degraded_reason": reason,
                 "provider": provider, "last_turn": turn_no >= MAX_TURNS}


def run_judge(scenario: dict, history: list[dict], decision: str) -> tuple[dict | None, str, str]:
    """The AI judge's verdict: (judge, provider, failure). judge None means the rule-based judge scores instead, and
    failure says why: "unavailable" (no answer) or "unusable" (it answered, but neither its reply nor the one repair
    attempt could be used); failure is "" when the AI judged."""
    messages = engine.judge_messages(scenario, history, decision)
    try:
        text, provider = ai_client.chat(CONFIG, messages, json_mode=True, max_tokens=700, temperature=0.2)
    except ai_client.AIUnavailable as problem:
        log_ai_problem("judge", "unavailable", problem)
        return None, "", "unavailable"
    try:
        return engine.parse_judge(engine.parse_json_loose(text)), provider, ""
    except ValueError as problem:
        try:
            text2, provider = ai_client.chat(CONFIG, messages + [
                {"role": "assistant", "content": text[:2000]},
                {"role": "user", "content": f"That was not usable ({problem}). Reply again with ONLY the JSON object."},
            ], json_mode=True, max_tokens=700, temperature=0.1)
            return engine.parse_judge(engine.parse_json_loose(text2)), provider, ""
        except (ai_client.AIUnavailable, ValueError) as again:
            log_ai_problem("judge", "unusable", f"{problem}; repair: {again}")
            return None, "", "unusable"


def finish(session: Session, guesses: object, decision: object, *, client_ip: str | None = None) -> tuple[int, dict]:
    """Score the game (the caller holds session.lock). client_ip: the player's address, for the AI-call speed limit."""
    if session.status == "finished":
        return 200, {"redirect": f"/result/{session.id}"}
    if session.status != "active":
        return 409, {"detail": "This simulation was abandoned."}
    if session.turn_count == 0:
        return 400, {"detail": "Talk to the characters at least once before concluding."}
    if not allow_ai(client_ip):                     # only now: the AI judge is asked
        return too_many_ai_calls(client_ip)
    clean_decision = clean_line(decision, DECISION_CHARS)
    ids = {n["id"] for n in session.scenario["npcs"]}
    clean_guesses = {}
    if GAME.lie_detection and isinstance(guesses, dict):
        clean_guesses = {str(k).upper(): str(v).lower() for k, v in guesses.items()
                         if str(k).upper() in ids and str(v).lower() in catalog.TRUTH_VALUES}
    turns = [t for t in session.history if t["officer"]]
    officer_lines = [t["officer"] for t in turns]
    emotions = [t["emotion"] for t in turns]
    scripted = sum(1 for t in turns if t.get("scripted"))
    judge, provider, judge_failure = run_judge(session.scenario, session.history, clean_decision)
    # The scoring also hears how the game went (on a copy: the saved story stays as it was): why the AI judge was not
    # used, and how many turns scripted characters played - they do not keep up a lie, so they cannot earn a
    # lie-detection bonus.
    share = round(scripted / len(turns), 3) if turns else 0.0
    scored = {**session.scenario, "judge_failure": judge_failure, "ai_scripted_share": share}
    result = scoring.final_result(GAME.key, scored, judge=judge, emotions=emotions, guesses=clean_guesses,
                                  officer_lines=officer_lines, decision=clean_decision, pass_mark=PASS_MARK)
    reason = degraded_reason(session.degraded_reasons)
    # The rubric keeps how the game went under the same keys as the app's results (app/services/training.py):
    # the pass mark it was scored against (final_result), why scripted characters or the rule-based judge stood in.
    result["rubric"].update({"pass_mark": PASS_MARK, "ai_degraded_reason": reason, "ai_scripted_share": share,
                             "judge_failure": judge_failure})
    record = {
        "id": session.id, "owner": owner_tag(session.owner), "game": GAME.key, "title": GAME.title,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "pass_mark": PASS_MARK,
        "scenario": session.scenario, "history": session.history, "result": result, "decision": clean_decision,
        "guesses": clean_guesses, "ai_degraded": session.degraded,
        "ai_degraded_reason": reason, "ai_scripted_turns": scripted,
        "judge_failure": judge_failure, "judge_provider": provider,
    }
    save_record(record)
    session.status = "finished"
    return 200, {"redirect": f"/result/{session.id}", "total": result["total"], "passed": result["passed"]}


_results_lock = threading.Lock()


def owner_tag(gid: str) -> str:
    """What a result file stores about its player: a one-way hash of their browser id, never the id itself
    (the id is what proves "this is my browser", so it must not be readable from the results folder)."""
    return hashlib.sha256(f"results-owner:{gid}".encode()).hexdigest()[:32]


def _age(path: Path) -> float:
    """A file's last-change time; 0 if it vanished meanwhile (another copy of the game may have deleted it)."""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def save_record(record: dict) -> None:
    """Save results/<id>.json, then delete the oldest files so that at most MAX_RESULTS are kept."""
    with _results_lock:                       # two games finishing at once must not both prune the same files
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"{record['id']}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False),
                                                      encoding="utf-8")
        files = list(RESULTS.glob("*.json"))
        if len(files) > MAX_RESULTS:
            for old in sorted(files, key=_age)[:len(files) - MAX_RESULTS]:
                old.unlink(missing_ok=True)


def load_record(sid: str, owner: str | None) -> dict | None:
    """A saved result, only for the browser that played it (owner = owner_tag of its id). owner None means
    "any result": only for the computer running a classroom game (see Handler._results_owner).
    Anyone else's result looks exactly like no result ("not found")."""
    if not SESSION_ID.fullmatch(sid):
        return None
    path = RESULTS / f"{sid}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or (owner is not None and record.get("owner") != owner):
        return None
    return record


# --------------------------------------------------------------- HTML pages
TEMPLATES = {p.stem: p.read_text(encoding="utf-8") for p in (HERE / "templates").glob("*.html")}
_PLACEHOLDER = re.compile(r"\{\{(\{?)\s*(\w+)\s*\}\}(\}?)")
esc = html.escape


def render(name: str, **values: object) -> str:
    """{{name}} is inserted escaped (safe text); {{{name}}} is inserted as ready-made HTML."""
    def put(match: re.Match) -> str:
        value = values.get(match.group(2), "")
        return str(value) if match.group(1) else esc(str(value))
    return _PLACEHOLDER.sub(put, TEMPLATES[name])


def page(title: str, body: str, *, nonce: str, csrf: str, head: str = "", scripts: str = "") -> bytes:
    return render("layout", title=title, body=body, nonce=nonce, csrf=csrf, head=head, scripts=scripts,
                  game_title=GAME.title, year="2026").encode("utf-8")


_status_cache: dict = {"at": 0.0, "value": []}


def ai_status() -> list[dict]:
    if time.monotonic() - _status_cache["at"] > 30:
        _status_cache["value"] = ai_client.status(CONFIG)
        _status_cache["at"] = time.monotonic()
    return _status_cache["value"]


def intro_body(csrf: str) -> str:
    skills = "".join(f'<span class="chip">{esc(s)}</span>' for s in GAME.skills)
    weights = "".join(f"<li><span>{esc(catalog.CRITERIA_SHORT.get(k, k))}</span><span class='mono'>{v} pts</span></li>"
                      for k, v in GAME.weights.items())
    status = ai_status()
    online = [s for s in status if s["ok"]]
    ai_line = (f'<span class="tag tag-green">AI online</span> {esc(online[0]["name"])}' if online else
               '<span class="tag tag-amber">AI offline</span> scripted characters and a rule-based judge will be used')
    country = CONFIG.get("country", "IN")
    options = "".join(f'<option value="{c}"{" selected" if c == country else ""}>{esc(n)}</option>'
                      for c, n in COUNTRIES)
    # The rule the scoring applies, word for word as in the app (scoring.LIE_BONUS_RULE).
    lie = ("<p><strong>Lie detection:</strong> at the end, say who told the truth, who lied and who exaggerated. "
           f"{esc(scoring.LIE_BONUS_RULE)} {esc(SCRIPTED_BONUS_RULE)}</p>" if GAME.lie_detection else "")
    events = (f"<p><strong>Watch out:</strong> something happens at turn{'s' if len(GAME.events) > 1 else ''} "
              f"{esc(', '.join(str(t) for t in sorted(GAME.events)))}.</p>" if GAME.events else "")
    return render("intro", title=GAME.title, summary=GAME.summary, task=intro_task(str(country)), icon=GAME.icon,
                  skills=skills, weights=weights, ai_line=ai_line, options=options, csrf=csrf, lie=lie,
                  events=events, max_turns=MAX_TURNS, pass_mark=PASS_MARK,
                  begin_label=catalog.ui_texts(GAME.key)["begin_label"])     # the play screen's Begin button


# What scoring.final_result does to the lie-detection bonus when scripted characters played most turns.
SCRIPTED_BONUS_RULE = "When scripted characters stood in for most of the game, there is no positive bonus."


@functools.lru_cache(maxsize=32)
def intro_task(country: str) -> str:
    """The officer's task on the intro page, before any game exists: filled in the way a scenario's task is (the
    catalog's placeholders - the country's money, helpline, legal words), never shown as raw {placeholders}. The
    play page shows the task of the game being played (scenario["task"])."""
    return catalog.build_scenario(GAME.key, country=country, seed=1).get("task") or GAME.task


def _joins_later(npc: dict) -> bool:
    """A character whose call comes in on a later turn (public_npcs' enters_at > 0; older games have none)."""
    turn = npc.get("enters_at")
    return isinstance(turn, int) and not isinstance(turn, bool) and turn > 0


def play_body(session: Session, csrf: str, nonce: str) -> str:
    npcs = catalog.public_npcs(session.scenario)
    task = session.scenario.get("task") or GAME.task      # with this game's names, country and money filled in
    # The game's own play-screen words (the front desk's unless it has its own), whether it shows the tension meter,
    # and the 3D set it is played in: the app's config keys, read by training.js and sim3d.js. Never the story id
    # (scenario["variant"]): the versions of a story can share every word on the page and differ only in who lies, so
    # the id would tell a player which answer key (from earlier result pages) applies.
    ui = catalog.ui_texts(GAME.key)
    show_tension = getattr(GAME, "show_tension", True) is not False
    config = {
        "session_id": session.id, "api": f"/api/{session.id}", "result_url": f"/result/{session.id}",
        "game": {"key": GAME.key, "title": GAME.title, "task": task, "icon": GAME.icon,
                 "lie_detection": GAME.lie_detection, "ui": ui, "show_tension": show_tension},
        "room": session.scenario.get("room", ""),
        "setting": session.scenario["setting"], "incident": session.scenario["incident"], "npcs": npcs,
        "history": session.history, "tension": session.tension, "turn": session.turn_count, "max_turns": MAX_TURNS,
        "assets": {"sim3d": "/static/js/sim3d.js", "voice": "/static/js/voice.js"}, "csrf": csrf,
    }
    # A caller whose call comes in later (catalog enters_at, 0 = there from the start) is "Not on the line yet" until
    # their first line - the app's markup: training.js finds the row by data-npc and drops the tag when they speak.
    heard = {line.get("npc") for turn in session.history for line in turn.get("lines") or [] if isinstance(line, dict)}
    rows = []
    for n in npcs:
        wait = (' <small class="roster-wait">Not on the line yet</small>'
                if _joins_later(n) and n["id"] not in heard else "")
        rows.append(f'<li data-npc="{esc(n["id"])}"><span><span class="npc-dot npc-{esc(n["id"].lower())}"></span> '
                    f'<strong>{esc(n["id"])} · {esc(n["name"])}</strong><br><small class="muted">{esc(n["role"])}'
                    f"</small></span>{wait}</li>")
    roster = "".join(rows)
    guesses = ""
    if GAME.lie_detection:
        selects = "".join(
            f'<div><label class="form-label" for="guess-{esc(n["id"])}">{esc(n["id"])} · {esc(n["name"])}</label>'
            f'<select class="form-select" id="guess-{esc(n["id"])}" data-npc="{esc(n["id"])}">'
            '<option value="">Not sure</option><option value="truthful">Truthful</option>'
            '<option value="exaggerating">Exaggerating</option><option value="lying">Lying</option></select></div>'
            for n in npcs)
        # The Conclude dialog states the rule the scoring applies, as the app's play page does.
        guesses = (f'<p>Who told the truth? <strong>Bonus:</strong> {esc(scoring.LIE_BONUS_RULE)}</p>'
                   f'<div class="form-grid" id="final-guesses">{selects}</div>')
    # JSON inside <script>: escape <, > and & so that "</script>" or "<!--<script>" in a character's line can
    # never end the block early or swallow the rest of the page (JSON.parse turns the escapes back into text).
    config_json = (json.dumps(config, ensure_ascii=False)
                   .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))
    return render("play", title=GAME.title, icon=GAME.icon, setting=session.scenario["setting"],
                  incident=session.scenario["incident"], task=task, roster=roster, guesses=guesses,
                  sid=session.id, csrf=csrf, nonce=nonce, config_json=config_json, cast_label=ui["cast_label"],
                  people_here=ui["people_here"], decision_hint=ui["decision_hint"],
                  meter_hidden="" if show_tension else " hidden")    # kept in the page, hidden: training.js finds it


TRUTH_COLOURS = {"truthful": "green", "lying": "red", "exaggerating": "amber"}
BIAS_JUDGES = {"ai": "the AI judge", "rules": "the rule-based judge"}       # result rubric "bias_source"


def bias_flag(result: dict) -> tuple[str, str]:
    """(tile label, sentence) for a result that flagged bias: "Bias flagged by the AI judge" and
    'Bias flagged by the AI judge: “<the officer's own words>”' (or '... (no quote)'). ("", "") when no bias was
    flagged. A result saved before the scoring named its judge (no "bias_source") gets ("Bias flagged", old line)."""
    if not result.get("bias"):
        return "", ""
    rubric = result.get("rubric") or {}
    quote = str(rubric.get("bias_evidence") or "").strip()
    judge = BIAS_JUDGES.get(rubric.get("bias_source"))
    if judge is None:                     # an older result: which judge flagged it, and whose words these are, is unknown
        return "Bias flagged", (f'<p class="text-red"><strong>Bias:</strong> {esc(quote)}</p>' if quote else "")
    label = f"Bias flagged by {judge}"
    sentence = (f"<strong>{esc(label)}:</strong> “{esc(quote)}”" if quote else
                f"<strong>{esc(label)}</strong> (no quote)")
    return label, f'<p class="text-red">{sentence}</p>'


# rubric["critical"]["kind"] -> label, for a result that stored the kind only (the scoring stores both)
CRITICAL_LABELS = {"discrimination": "Discriminatory language", "refusing_help": "Refusing or delaying help",
                   "victim_blaming": "Blaming the victim", "coercion": "Coercion or promising leniency",
                   "threat": "Threatening people"}


def critical_sentence(result: dict) -> str:
    """'Critical misconduct - <label>: “<the officer's words>”. This alone fails the scenario, whatever the other
    scores.' when the scoring found critical misconduct (its summary starts with the same sentence), else ''.
    Like the app's pages, only a non-empty record counts (None, a missing key or {} is no misconduct)."""
    critical = (result.get("rubric") or {}).get("critical")
    if not isinstance(critical, dict) or not critical:
        return ""
    label = str(critical.get("label") or CRITICAL_LABELS.get(str(critical.get("kind")), "Serious misconduct"))
    quote = str(critical.get("quote") or "").strip()
    said = f": “{quote}”" if quote else ""
    return f"Critical misconduct - {label}{said}. This alone fails the scenario, whatever the other scores."


# The saved game's "ai_degraded_reason" -> the result-page notice. A game saved before the reason was kept does not
# say which it was (its scripted lines stood in for either), so it gets the "both" wording, as in the app's pages.
DEGRADED_NOTICES = {
    "unavailable": "The AI was unavailable for part of this game, so scripted characters stood in.",
    "unusable": "The AI's answers could not be used for part of this game, so scripted characters stood in.",
    "both": "The AI was unavailable, or its answers could not be used, for part of this game, so scripted characters "
            "stood in.",
}
JUDGE_KINDS = {"ai": "AI judge", "heuristic": "rule-based judge"}         # result["judge"]
# Scripted events as the play screen names them (static/js/training.js showEvent), never by their catalog key: the
# game's own banner (catalog.ui_texts) first, then these (the app's result pages use the same).
EVENT_LABELS = {"fight": "FIGHT AT THE DESK!", "threat": "A THREAT WAS MADE", "walkout": "SOMEONE IS WALKING OUT",
                "breakdown": "SOMEONE BROKE DOWN", "interruption": "INTERRUPTION", "new_call": "NEW CALL COMING IN",
                "objection": "OBJECTION", "evidence": "NEW EVIDENCE"}


# The saved game's "judge_failure" -> why the rule-based judge scored. A game saved before the reason was kept does
# not say (its AI judge may have been down or may have answered unusably): the same wording as the app's pages.
JUDGE_FAILURES = {"unavailable": "AI was unavailable", "unusable": "the AI's answer could not be used"}
# A result the rule-based judge scored is provisional (rubric["provisional"], D3): the sentence under the score, by
# "judge_failure" (the app's sentence goes on "- your head may ask you to replay it."; a standalone game has no head).
PROVISIONAL_NOTICES = {"unavailable": "Scored by the rule-based judge because the AI was unavailable.",
                       "unusable": "Scored by the rule-based judge because the AI's answer could not be used."}


def stored(record: dict, key: str) -> object:
    """How the game went, as saved: the rubric's key (the app's results keep it there too), else the record's
    (games saved before the rubric kept it)."""
    rubric = record["result"].get("rubric") or {}
    value = rubric.get(key)
    return value if value not in (None, "") else record.get(key)


def judge_tag(record: dict) -> str:
    """Which judge scored the game, and why the rule-based one did when the AI judge was not used."""
    if record["result"].get("judge") == "ai":
        return '<span class="tag tag-blue">AI judge</span>'
    why = JUDGE_FAILURES.get(str(stored(record, "judge_failure") or ""), "the AI judge could not be used")
    return f'<span class="tag tag-amber">rule-based judge ({esc(why)})</span>'


def provisional_notice(record: dict) -> str:
    """The sentence under the score of a result the rule-based judge scored ('' for an AI-judged one). The rubric
    says so ("provisional"); a result saved before it did is provisional when the rule-based judge scored it."""
    result = record["result"]
    flag = (result.get("rubric") or {}).get("provisional")
    if not (flag if isinstance(flag, bool) else result.get("judge") == "heuristic"):
        return ""
    return PROVISIONAL_NOTICES.get(str(stored(record, "judge_failure") or ""), PROVISIONAL_NOTICES["unavailable"])


def pass_label(record: dict) -> str:
    """'Passed (60%)' / 'Below pass mark (60%)' with the pass mark the game was scored against."""
    mark = stored(record, "pass_mark")
    outcome = "Passed" if record["result"]["passed"] else "Below pass mark"
    return f"{outcome} ({mark}%)" if isinstance(mark, int) and not isinstance(mark, bool) else outcome


def scaling_note(record: dict) -> str:
    """Under the calls: their points are the rule's, the bonus is their sum scaled to +LIE_BONUS_MAX (the app's
    result page says the same). Results scored before that rule have no per-call notes and were not scaled."""
    game = catalog.GAMES.get(record.get("game"), GAME)
    details = record["result"].get("rubric", {}).get("lie_details") or []
    if not game.lie_detection or not any(isinstance(d, dict) and d.get("note") for d in details):
        return ""
    top = scoring.LIE_BONUS_MAX
    return (f'<p class="form-text mt-2 mb-0">The points for your calls are added up and scaled to +{top}, so a '
            f"perfect call is worth +{top} in every story (never below −{top}). Your bonus: "
            f'{record["result"]["bonus"]:+d}.</p>')


def result_body(record: dict) -> str:
    result = record["result"]
    scenario = record["scenario"]
    names = {n["id"]: n["first_name"] for n in scenario["npcs"]}
    rows = []
    for c in result["rubric"]["criteria"].values():
        evidence = f'<p class="form-text mb-2">{esc(c["evidence"])}</p>' if c.get("evidence") else ""
        rows.append(f'<div class="rubric-row"><div class="rubric-head"><strong>{esc(c["label"])}</strong>'
                    f'<span class="mono">{c["score"]}/10 · weight {c["weight"]} · {c["points"]} pts</span></div>'
                    f'<div class="meter"><span data-width="{float(c["score"]) * 10:.0f}"></span></div>{evidence}</div>')
    details = {d["npc"]: d for d in result["rubric"].get("lie_details") or []}
    truth_rows = []
    for n in scenario["npcs"]:
        d = details.get(n["id"])
        note = f'<br><small class="muted">{esc(d["note"])}</small>' if d and d.get("note") else ""
        said = f' <small class="mono">you said {esc(d["guess"])} ({d["points"]:+d})</small>{note}' if d else ""
        truth_rows.append(f'<li><span><strong>{esc(n["id"])} · {esc(n["name"])}</strong> '
                          f'<small class="muted">{esc(n["role"])}</small></span><span>'
                          f'<span class="tag tag-{TRUTH_COLOURS.get(n["truth"], "muted")}">{esc(n["truth"])}</span>'
                          f"{said}</span></li>")
    tips = "".join(f"<li>{esc(t)}</li>" for t in result["rubric"].get("tips") or [])
    banners = catalog.ui_texts(str(record.get("game") or GAME.key))    # each event as the play screen named it
    transcript = []
    for t in record["history"]:
        if t.get("officer"):
            transcript.append(f'<p class="line officer"><span class="who">YOU <small>({esc(t.get("emotion", ""))})'
                              f'</small></span> {esc(t["officer"])}</p>')
        scripted = ' <small class="muted">(scripted)</small>' if t.get("scripted") else ""
        for line in t.get("lines", []):
            action = f'<em class="muted">[{esc(line.get("action", ""))}]</em> ' if line.get("action") else ""
            transcript.append(f'<p class="line npc-{esc(line["npc"].lower())}"><span class="who">'
                              f'{esc(names.get(line["npc"], line["npc"]))}{scripted}</span> '
                              f'{action}{esc(line["text"])}</p>')
        if t.get("event") and t["event"] != "none":
            event = str(t["event"])
            label = ((banners.get(event) if event in catalog.EVENTS else "")
                     or EVENT_LABELS.get(event, event.replace("_", " ").upper()))
            transcript.append(f'<p class="line event">EVENT: {esc(label)}</p>')
    bias_label, bias = bias_flag(result)
    critical = critical_sentence(result)
    reason = str(stored(record, "ai_degraded_reason") or "")
    degraded = (DEGRADED_NOTICES.get(reason, DEGRADED_NOTICES["both"])
                if record.get("ai_degraded") or reason else "")
    provisional = provisional_notice(record)
    emotion = result["emotion"]
    return render(
        "result", title=record["title"], created=record["created_at"], total=result["total"],
        passed_class="ok" if result["passed"] else "danger", passed_label=pass_label(record),
        score=result["score"], bonus=f'{result["bonus"]:+d}', composure=emotion["composure"],
        bias_value="YES" if result["bias"] else "NO", bias_class="danger" if result["bias"] else "ok",
        bias_label=bias_label or "Bias flagged",
        rubric="".join(rows), judge_tag=judge_tag(record), summary=result["summary"] or "No summary.", bias=bias,
        tips=f"<strong>Tips</strong><ul>{tips}</ul>" if tips else "",
        emotion_note=f'{emotion["note"]} (calm {emotion["calm"]}, tense {emotion["tense"]}, angry {emotion["angry"]} turns)',
        truth="".join(truth_rows), scaling=scaling_note(record), hidden_truth=scenario["hidden_truth"],
        decision=record.get("decision") or "(none given)", transcript="".join(transcript),
        critical=(f'<p class="notice notice-critical"><i class="las la-exclamation-triangle" aria-hidden="true"></i> '
                  f"{esc(critical)}</p>" if critical else ""),
        degraded=f'<p class="notice small">{esc(degraded)}</p>' if degraded else "",
        provisional=f'<p class="notice small">{esc(provisional)}</p>' if provisional else "")


def history_body(owner: str | None) -> str:
    """'My results': the newest results of one browser (owner = owner_tag of its id), or every result (owner None,
    only for the computer running a classroom game)."""
    files = sorted(RESULTS.glob("*.json"), key=_age, reverse=True) if RESULTS.is_dir() else []
    rows = []
    for path in files:
        if len(rows) >= RESULTS_LISTED:
            break
        try:
            text = path.read_text(encoding="utf-8")
            if owner is not None and f'"owner": "{owner}"' not in text:     # cheap check before parsing
                continue
            rec = json.loads(text)
        except (OSError, ValueError):
            continue
        if owner is not None and rec.get("owner") != owner:
            continue
        res = rec.get("result", {})
        critical = ' <span class="tag tag-red">critical misconduct</span>' if critical_sentence(res) else ""
        rows.append(f'<tr><td class="mono">{esc(rec.get("created_at", ""))}</td>'
                    f'<td><a href="/result/{esc(rec.get("id", ""))}">{esc(str(res.get("total", "?")))}%</a></td>'
                    f'<td><span class="tag tag-{"green" if res.get("passed") else "red"}">'
                    f'{"passed" if res.get("passed") else "below pass mark"}</span>{critical}</td>'
                    f'<td>{esc(JUDGE_KINDS.get(res.get("judge"), str(res.get("judge", ""))))}</td></tr>')
    table = "".join(rows) or '<tr><td colspan="4" class="empty">No finished games yet.</td></tr>'
    return render("history", title=GAME.title, rows=table, listed=RESULTS_LISTED)


# ---------------------------------------------------------------- the server
MIME = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".woff2": "font/woff2",
        ".svg": "image/svg+xml", ".png": "image/png", ".json": "application/json", ".txt": "text/plain; charset=utf-8",
        ".md": "text/plain; charset=utf-8"}
STATIC = (HERE / "static").resolve()


_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_GID_COOKIE = re.compile(r"(?:^|;)\s*gid=([A-Za-z0-9_-]{20,64})\s*(?:;|$)")


# ------------------------------------------------------- slow-request guard
# A request must arrive completely within REQUEST_SECONDS. Without this, a client sending one byte every
# 25 seconds ("slowloris") could hold a server thread for hours. One watchdog thread checks every second.
_arriving: dict = {}                      # connection -> deadline, while its request is still arriving
_arriving_lock = threading.Lock()


def _watch_slow_requests() -> None:
    while True:
        time.sleep(1)
        now = time.monotonic()
        with _arriving_lock:
            late = [conn for conn, deadline in _arriving.items() if deadline < now]
            for conn in late:
                del _arriving[conn]
        for conn in late:
            try:
                conn.shutdown(socket.SHUT_RDWR)      # the waiting read ends at once, freeing the thread
            except OSError:
                pass


class Handler(BaseHTTPRequestHandler):
    server_version = "PoliceAIGame"
    sys_version = ""
    timeout = IDLE_SECONDS                   # a silent connection cannot hold a server thread forever

    def log_message(self, fmt: str, *args) -> None:          # short, readable log lines
        # Control characters (from the request line) are shown as \x1b etc.: a request must not be able to
        # recolour or rewrite this console window (terminal escape injection).
        line = _CONTROL_CHARS.sub(lambda m: f"\\x{ord(m.group()):02x}", fmt % args)
        sys.stdout.write(f"{time.strftime('%H:%M:%S')} {self.address_string()} {line}\n")

    def setup(self) -> None:
        super().setup()
        with _arriving_lock:
            _arriving[self.connection] = time.monotonic() + REQUEST_SECONDS

    def handle(self) -> None:
        # A client that resets the connection (a closed tab, or a slow client cut off by the watchdog that
        # keeps sending) needs no answer - and is not an error worth a traceback in the console.
        try:
            super().handle()
        except ConnectionError:
            pass

    def finish(self) -> None:
        with _arriving_lock:
            _arriving.pop(self.connection, None)
        super().finish()

    def _arrived(self) -> bool:
        """The request is complete: from now on the answer may take as long as the AI needs.
        False if it came too late (the watchdog already cut the connection) - then nothing is answered."""
        with _arriving_lock:
            deadline = _arriving.pop(self.connection, None)
        return deadline is not None and deadline >= time.monotonic()

    # ---------------------------------------------------------- helpers
    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        name = host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"
        return name.strip("[]") in ALLOWED_HOSTS

    def _visitor(self) -> tuple[str, bool]:
        """A random per-browser id in an HttpOnly cookie. Returns (id, is_new).
        A tiny parser instead of http.cookies: on older Pythons a crafted 64 KB cookie header makes
        SimpleCookie work for seconds (CVE-2024-7592)."""
        found = _GID_COOKIE.search(self.headers.get("Cookie") or "")
        if found:
            return found.group(1), False
        return secrets.token_urlsafe(24), True

    def _results_owner(self, gid: str) -> str | None:
        """Whose saved results this request may see: those of its own browser (owner_tag of its id). Only in
        classroom mode does the computer running the game see every result (None) - they are files on it anyway:
        a request from a loopback address that no proxy passed on (behind a proxy on this computer every player's
        request comes from 127.0.0.1, see PROXY_HEADERS). Without classroom mode every visitor is on this
        computer, so there each browser sees only its own results too (several people may share one computer)."""
        if CLASSROOM and not any(name in self.headers for name in PROXY_HEADERS):
            try:
                if ipaddress.ip_address(self.client_address[0]).is_loopback:
                    return None
            except ValueError:
                pass
        return owner_tag(gid)

    @staticmethod
    def _csrf(gid: str) -> str:
        return hmac.new(SECRET, f"csrf:{gid}".encode(), hashlib.sha256).hexdigest()

    def _send(self, status: int, body: bytes, content_type: str, *, nonce: str = "", gid: str = "",
              cache: str = "no-store", location: str = "", retry_after: int = 0) -> None:
        self.send_response(status)
        scripts = f"'self' 'nonce-{nonce}'" if nonce else "'self'"
        self.send_header("Content-Security-Policy",
                         f"default-src 'self'; script-src {scripts}; style-src {scripts}; img-src 'self' data: blob:; "
                         "font-src 'self'; connect-src 'self'; media-src 'self' blob:; object-src 'none'; "
                         "base-uri 'none'; form-action 'self'; frame-ancestors 'none'; worker-src 'self' blob:")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("Permissions-Policy", "camera=(), geolocation=(), microphone=(self)")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", cache)
        if gid:
            # Sent again with every page, so the id lasts COOKIE_DAYS from the browser's last visit: "My results"
            # keeps listing your games after the browser restarts, however long ago you first played. (Sent only
            # to a new browser, the id ran out COOKIE_DAYS after the first visit and every result vanished from it.)
            self.send_header("Set-Cookie", f"gid={gid}; Path=/; HttpOnly; SameSite=Strict; "
                                           f"Max-Age={COOKIE_DAYS * 86400}")
        if location:
            self.send_header("Location", location)
        if retry_after > 0:
            self.send_header("Retry-After", str(retry_after))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, data: dict) -> None:
        wait = data.get("retry_after") if status == 429 else 0       # a refused AI request: when to try again
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json",
                   retry_after=wait if isinstance(wait, int) and not isinstance(wait, bool) else 0)

    def _page(self, title: str, body: str, nonce: str, gid: str, *, status: int = 200,
              head: str = "", scripts: str = "") -> None:
        self._send(status, page(title, body, nonce=nonce, csrf=self._csrf(gid), head=head, scripts=scripts),
                   "text/html; charset=utf-8", nonce=nonce, gid=gid)

    def _not_found(self, nonce: str, gid: str) -> None:
        self._page("Not found", '<div class="panel"><h1>Not found</h1><p><a href="/">Back to the game</a></p></div>',
                   nonce, gid, status=404)

    def _read_body(self) -> bytes | None:
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY:
            self._json(413, {"detail": "Request too large."})
            return None
        return self.rfile.read(length) if length else b""

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        return not origin or urlsplit(origin).netloc.lower() == (self.headers.get("Host") or "").lower()

    # ------------------------------------------------------------- GET
    def do_GET(self) -> None:                                   # noqa: N802 (http.server naming)
        if not self._arrived():
            return
        if not self._host_ok():
            self._send(400, b"Unknown host.", "text/plain")
            return
        path = urlsplit(self.path).path
        if path.startswith("/static/"):
            self._static(path)
            return
        if path == "/health":
            self._json(200, {"ok": True, "game": GAME.key})
            return
        if path == "/favicon.ico":
            self._send(301, b"", "text/plain", location="/static/img/favicon.svg")
            return
        gid, _new = self._visitor()          # every page (re)sends the id cookie - see _send
        nonce = secrets.token_urlsafe(16)
        if path == "/":
            self._page(GAME.title, intro_body(self._csrf(gid)), nonce, gid)
        elif path == "/history":
            self._page(f"Results · {GAME.title}", history_body(self._results_owner(gid)), nonce, gid)
        elif path.startswith("/play/"):
            session = get_session(path[6:], gid)
            if session is None:
                self._not_found(nonce, gid)
            elif session.status == "finished":
                self._send(303, b"", "text/plain", location=f"/result/{session.id}")
            elif session.status != "active":
                self._send(303, b"", "text/plain", location="/")
            else:
                self._page(GAME.title, play_body(session, self._csrf(gid), nonce), nonce, gid,
                           scripts=f'<script type="module" src="/static/js/training.js" nonce="{nonce}"></script>')
        elif path.startswith("/result/"):
            record = load_record(path[8:], self._results_owner(gid))
            if record is None:
                self._not_found(nonce, gid)                     # someone else's result looks like no result
            else:
                self._page(f"Result · {GAME.title}", result_body(record), nonce, gid)
        else:
            self._not_found(nonce, gid)

    def do_HEAD(self) -> None:                                  # noqa: N802
        self.do_GET()

    def _static(self, path: str) -> None:
        try:
            target = (STATIC / path[len("/static/"):]).resolve()
            found = STATIC in target.parents and target.is_file()        # blocks ../ tricks and symlinks out
        except (OSError, ValueError):            # e.g. a NUL byte or an over-long name in the address
            found = False
        if not found:
            self._send(404, b"Not found", "text/plain")
            return
        content_type = MIME.get(target.suffix.lower(), "application/octet-stream")
        self._send(200, target.read_bytes(), content_type, cache="public, max-age=3600")

    # ------------------------------------------------------------ POST
    def do_POST(self) -> None:                                  # noqa: N802
        if not self._host_ok() or not self._same_origin():
            self._json(403, {"detail": "Cross-site request blocked."})
            return
        gid, new = self._visitor()
        if new:
            self._json(403, {"detail": "Your browser session expired. Reload the page."})
            return
        raw = self._read_body()
        if raw is None or not self._arrived():
            return
        path = urlsplit(self.path).path
        content_type = self.headers.get("Content-Type", "")
        if content_type.startswith("application/json"):
            try:
                data = json.loads(raw.decode("utf-8") or "{}")
            except (ValueError, RecursionError):           # RecursionError: [[[[[... nested thousands deep
                self._json(400, {"detail": "Invalid JSON."})
                return
            token = self.headers.get("X-CSRF-Token", "")
        else:
            form = parse_qs(raw.decode("utf-8", "replace"))
            data = {k: v[0] for k, v in form.items()}
            token = data.get("csrf_token", "")
        # Compared as bytes: compare_digest refuses non-ASCII text, which used to crash the request.
        sent = str(token).encode("utf-8", "replace")
        if not isinstance(data, dict) or not hmac.compare_digest(sent, self._csrf(gid).encode()):
            self._json(403, {"detail": "Security token missing or expired. Reload the page."})
            return

        if path == "/start":
            country = str(data.get("country", CONFIG.get("country", "IN"))).upper()[:2]
            if not re.fullmatch(r"[A-Z]{2}", country):
                country = CONFIG.get("country", "IN")
            session = new_session(gid, country)
            if session is None:
                self._page("Too many games", '<div class="panel"><h1>Too many games right now</h1>'
                           f'<p>{MAX_SESSIONS} games are being played on this server at the moment. '
                           'Please try again in a few minutes.</p><p><a href="/">Back to the game</a></p></div>',
                           secrets.token_urlsafe(16), gid, status=503)
                return
            self._send(303, b"", "text/plain", location=f"/play/{session.id}")
            return
        if path.startswith("/abandon/"):
            session = get_session(path[9:], gid)
            if session is not None and session.status == "active":
                session.status = "abandoned"
            self._send(303, b"", "text/plain", location="/")
            return
        match = re.fullmatch(r"/api/([A-Za-z0-9_-]{8,32})/(turn|finish)", path)
        if not match:
            self._json(404, {"detail": "Not found."})
            return
        session = get_session(match.group(1), gid)
        if session is None:
            self._json(404, {"detail": "This game is no longer open (the server restarted, or it was left "
                                       "untouched for 20 minutes while the server was full). Please start a new one."})
            return
        # One request per game at a time (double clicks, two tabs). The AI-call speed limit comes after this and after
        # play_turn's or finish's own checks (see allow_ai): only a request that goes to the AI counts.
        if not session.lock.acquire(blocking=False):
            self._json(409, {"detail": "Please wait for the characters to answer."})
            return
        try:
            if match.group(2) == "turn":
                status, body = play_turn(session, data.get("text"), data.get("voice"), client_ip=self.client_address[0])
            else:
                status, body = finish(session, data.get("guesses"), data.get("decision"),
                                      client_ip=self.client_address[0])
        finally:
            session.lock.release()
        self._json(status, body)


# -------------------------------------------------------------- start-up
_BUSY_TEXT = b"Server busy - please try again in a few seconds."
BUSY = (b"HTTP/1.0 503 Service Unavailable\r\nContent-Type: text/plain\r\nRetry-After: 5\r\nConnection: close\r\n"
        b"Content-Length: " + str(len(_BUSY_TEXT)).encode() + b"\r\n\r\n" + _BUSY_TEXT)


class GameServer(ThreadingHTTPServer):
    """One thread per request, at most MAX_CONNECTIONS at once: beyond that a request is answered
    "busy, retry" straight away instead of starting ever more threads (memory stays bounded even if
    someone opens thousands of connections). Up to 128 new connections wait in line during a rush
    (older Pythons default to only 5, which can refuse players when many arrive at once)."""
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.slots = threading.BoundedSemaphore(MAX_CONNECTIONS)

    def process_request(self, request, client_address) -> None:
        if not self.slots.acquire(blocking=False):
            try:
                request.settimeout(1)
                request.sendall(BUSY)
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)     # starts the request's thread
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


def self_check() -> None:
    """python3 server.py --check : offline test of the game logic (no AI, no network)."""
    problems = catalog.validate_catalog()
    if problems:
        sys.exit("Catalog problems: " + "; ".join(problems))
    scenario = catalog.build_scenario(GAME.key, country=CONFIG.get("country", "IN"), seed=7)
    history = [{"turn": 0, "officer": "", "emotion": "", "event": "", "lines": catalog.opening_lines(scenario)}]
    out = engine.fallback_turn(scenario, history, "Please sit down, I will listen to each of you.", turn_no=1,
                               tension=GAME.start_tension, event=GAME.events.get(1))
    history.append({"turn": 1, "officer": "Please sit down, I will listen to each of you.", "emotion": "calm",
                    "lines": out["lines"], "event": out["event"]})
    result = scoring.final_result(GAME.key, scenario, judge=None, emotions=["calm"], guesses={},
                                  officer_lines=["Please sit down, I will listen to each of you."],
                                  decision="Register the complaint and take statements.", pass_mark=PASS_MARK)
    count = len(scenario['npcs'])
    print(f"Self-check OK: {GAME.title} - {count} character{'s' if count != 1 else ''}, "
          f"offline score {result['total']}%")


def main() -> None:
    if "--check" in sys.argv:
        self_check()
        return
    host, port = CONFIG.get("host", "127.0.0.1"), int(CONFIG.get("port", 8500))
    try:
        server = GameServer((host, port), Handler)
    except OSError as exc:
        sys.exit(f"Could not start on {host}:{port} ({exc}). Is the game already running? "
                 "Change \"port\" in config.json or set GAME_PORT.")
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}/"
    providers = [p["name"] for p in ai_client._providers(CONFIG)]
    print(f"\n  {GAME.title} - PoliceAI Command training game\n  Open: {url}\n"
          f"  AI: {', then '.join(providers) or 'none'}{' (offline scripted mode if unreachable)' if providers else ' - offline scripted mode'}\n"
          "  Stop: press Ctrl+C (or close this window)\n")
    threading.Thread(target=_watch_slow_requests, name="slow-request-watchdog", daemon=True).start()
    if CONFIG.get("open_browser", True):
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
