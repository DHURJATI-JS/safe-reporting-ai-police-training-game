/*
  Simulation page controller (an ES module).

  It reads the JSON config the page embeds (#sim-config), then:
    1. loads the 3D stage (sim3d.js) and the voice tools (voice.js) by URL, so the
       same code works with minified file names and in the standalone game copies;
    2. replays the conversation so far into the transcript;
    3. sends what the officer types or says to  <api>/turn  and plays the
       characters' answers (speech bubble + voice + 3D animation);
    4. opens the "Conclude" form and posts it to  <api>/finish.

  Config fields used: api, result_url, npcs, history, tension, turn, max_turns,
  game.key, game.lie_detection, game.ui, game.show_tension, room, setting,
  assets.sim3d, assets.voice, csrf (optional). A config from an older server may leave
  out game.ui, game.show_tension, room and npcs[].enters_at: the defaults below (the
  front-desk words, a tension meter, everyone there from the start) apply. The story id
  is never used (the servers keep it off the page: the versions of a story can differ
  only in who lies, so it would give the answers away).

  For Python readers: `await fetch(url, {...})` is like `await httpx.post(url, ...)`;
  `function () {}` is a small `def`; `document.getElementById("x")` finds an element.
*/
var cfg = JSON.parse(document.getElementById("sim-config").textContent);
var csrfMeta = document.querySelector('meta[name="csrf-token"]');
var csrf = cfg.csrf || (csrfMeta ? csrfMeta.getAttribute("content") : "");
var byId = function (id) { return document.getElementById(id); };
var npcs = {};
cfg.npcs.forEach(function (n, i) { n.index = i; npcs[n.id] = n; });

var transcript = byId("sim-transcript");
var textBox = byId("sim-text");
var statusLine = byId("sim-status");
var turn = cfg.turn;
var busy = false;
var voiceMetrics = null;
var stage = null;
var voice = null;
var speaker = null;
var beginButton = null;      // the "Begin" button (game.ui.begin_label), until the scene has started
var openingLines = [];
var reduceMotion = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
var handScrollAt = 0;        // when the officer last scrolled, tapped or typed (the game then leaves the page be)
var stageCheck = 0;          // timer: did the stage really come into view?
var finalOpener = null;      // what had the focus when the Conclude dialog opened (it gets it back)
var inertParts = [];         // the parts of the page made inert while the dialog is open
var scoring = false;         // the Conclude form was sent and the judge is scoring it

function wait(ms) { return new Promise(function (resolve) { setTimeout(resolve, ms); }); }
function setStatus(text) { statusLine.textContent = text || ""; }
function own(map, key) { return !!map && Object.prototype.hasOwnProperty.call(map, key); }

/* ------------------------------------------------- the game's own words */
// The play screen's words come from the game (config game.ui = catalog.ui_texts(): Game.ui over the front-desk
// defaults), so an assessment, an interview or a control room is not called "the desk". A server that sends no
// words (or an empty one) gets the defaults below, which are catalog.UI_DEFAULTS. The page itself already shows
// the roster title, the message hint and the decision hint; here: the status lines, Begin and the event banners.
var TEXT_DEFAULTS = { people_here: "the people at the desk", begin_label: "Begin the scene" };
var BANNER_DEFAULTS = { fight: "FIGHT AT THE DESK!", threat: "A THREAT WAS MADE", walkout: "SOMEONE IS WALKING OUT",
                        breakdown: "SOMEONE BROKE DOWN", interruption: "INTERRUPTION", new_call: "NEW CALL COMING IN",
                        objection: "OBJECTION", evidence: "NEW EVIDENCE" };
var NOT_BANNERS = { cast_label: 1, people_here: 1, decision_hint: 1, begin_label: 1 };   // game.ui keys that are words

function gameWord(key) {
  var words = cfg.game && cfg.game.ui;
  var word = own(words, key) && typeof words[key] === "string" ? words[key].trim() : "";
  return word || (own(TEXT_DEFAULTS, key) ? TEXT_DEFAULTS[key] : "");
}
// Who the officer speaks to, e.g. "the assessors": "The assessors are reacting…", "Your turn: speak to the assessors."
function reactingText() {
  var who = gameWord("people_here");
  return who.charAt(0).toUpperCase() + who.slice(1) + " are reacting…";
}
function yourTurnText() { return "Your turn: speak to " + gameWord("people_here") + "."; }
// The banner of an event (a catalog.EVENTS key): the game's own text, else the default, else the key itself.
function bannerText(name) {
  var words = cfg.game && cfg.game.ui;
  var word = !own(NOT_BANNERS, name) && own(words, name) && typeof words[name] === "string" ? words[name].trim() : "";
  return word || (own(BANNER_DEFAULTS, name) ? BANNER_DEFAULTS[name] : String(name).toUpperCase());
}
// A game can do without the tension meter (an assessment has no tension): config game.show_tension === false.
var tensionShown = !(cfg.game && cfg.game.show_tension === false);

// Focus without scrolling the page: a focus() that scrolls would push the 3D stage out of view.
function focusQuietly(el) { if (el) { el.focus({ preventScroll: true }); } }

// The page's security token, read when a request is SENT: it can change while a game tab stays open (in the app,
// app.js's PAI.setCsrf takes the current one from a refusal; the standalone games have no PAI).
function currentCsrf() {
  return (window.PAI && window.PAI.csrf) || csrf;
}

async function sendOnce(path, body, token) {
  var response = await fetch(cfg.api + path, {
    method: "POST", credentials: "same-origin",
    headers: { "Content-Type": "application/json", "Accept": "application/json",
               "X-Requested-With": "fetch", "X-CSRF-Token": token },
    body: JSON.stringify(body)
  });
  var data = {};
  try { data = await response.json(); } catch (err) { data = {}; }
  return { response: response, data: data || {} };
}

async function post(path, body) {
  var token = currentCsrf();
  var reply = await sendOnce(path, body, token);
  var fresh = reply.data.csrf_token;
  // The security cookie changed while this tab was open: the server refused the old token and sent the current
  // one. Take it and send ONCE more - the refused request did nothing on the server, so a turn is never sent twice.
  if (reply.response.status === 403 && reply.data.code === "csrf" && typeof fresh === "string" && fresh &&
      fresh !== token) {
    csrf = fresh;
    if (window.PAI && window.PAI.setCsrf) { window.PAI.setCsrf(fresh); }
    reply = await sendOnce(path, body, fresh);
  }
  var response = reply.response;
  var data = reply.data;
  if (!response.ok) {
    if (!data || typeof data !== "object") { data = {}; }
    var detail = typeof data.detail === "string" ? data.detail : "";
    var error = new Error(detail || ("Request failed (" + response.status + ")"));
    error.status = response.status;
    if (response.status === 429) { error.retryAfter = retrySeconds(data, response.headers.get("Retry-After")); }
    throw error;
  }
  return data;
}

/* ------------------------------------------------------- too fast: wait */
// A refused "too fast" request (429) says how long to wait: its JSON "retry_after" (seconds), else its Retry-After
// header (seconds, or an HTTP date), else 30 s. A whole number of seconds, at least 1 and at most MAX_HOLD.
var MAX_HOLD = 900;          // 15 minutes (the longest quota window is 10); reloading the page starts afresh
var holdUntil = 0;           // until then (ms) Say it and Conclude - and the Conclude dialog's Submit - wait
var holdTimer = 0;
var holdBadges = [];         // the "Please wait N s" countdowns beside those buttons
var holdWhere = null;        // the status line that says why (the page's, or the Conclude dialog's)

function secondsIn(value) {
  if (typeof value === "number") { return value; }
  return /^\s*\d+(\.\d+)?\s*$/.test(String(value)) ? Number(value) : NaN;
}

function retrySeconds(data, header) {
  var seconds = secondsIn(data && data.retry_after);
  if (!(isFinite(seconds) && seconds >= 0)) { seconds = secondsIn(header); }
  if (!(isFinite(seconds) && seconds >= 0) && header) {
    var when = Date.parse(String(header));
    seconds = isNaN(when) ? NaN : Math.max(0, (when - Date.now()) / 1000);
  }
  if (!(isFinite(seconds) && seconds >= 0)) { seconds = 30; }
  return Math.min(MAX_HOLD, Math.max(1, Math.ceil(seconds)));
}

// "45 s", "2 min 5 s" - or, for a screen reader, "45 seconds", "2 minutes 5 seconds".
function waitText(seconds, spoken) {
  var minutes = Math.floor(seconds / 60);
  var rest = seconds % 60;
  var min = spoken ? (minutes === 1 ? " minute" : " minutes") : " min";
  var sec = spoken ? (rest === 1 ? " second" : " seconds") : " s";
  return minutes ? minutes + min + (rest ? " " + rest + sec : "") : rest + sec;
}

function holding() { return holdUntil > Date.now(); }

// The countdowns: one before Say it, one after the dialog's Submit (made once, hidden while nobody waits).
function waitBadges() {
  if (!holdBadges.length) {
    [[byId("sim-send"), "before"], [byId("final-submit"), "after"]].forEach(function (place) {
      if (!place[0]) { return; }
      var badge = document.createElement("span");
      badge.className = "sim-wait hidden";
      place[0].parentNode.insertBefore(badge, place[1] === "before" ? place[0] : place[0].nextSibling);
      holdBadges.push(badge);
    });
  }
  return holdBadges;
}

function setDisabled(id, value) { var el = byId(id); if (el) { el.disabled = value; } }

// After a 429: Say it and Conclude (and Submit, in the dialog) stay disabled for `seconds` while a countdown runs
// beside them; the words stay in the box (T22). `where` (a status line) shows `message` and tells a screen reader
// once how long to wait - the countdown itself is not announced every second - and says when it is over.
function holdOff(seconds, where, message) {
  holdUntil = Date.now() + seconds * 1000;
  holdWhere = where;
  where.textContent = message;
  var spoken = document.createElement("span");
  spoken.className = "visually-hidden";
  spoken.textContent = " Please wait " + waitText(seconds, true) + ".";
  where.appendChild(spoken);
  clearInterval(holdTimer);
  holdTimer = setInterval(holdTick, 250);
  holdTick();
}

function holdTick() {
  var left = Math.ceil((holdUntil - Date.now()) / 1000);
  var on = left > 0;
  setDisabled("sim-send", busy || on);
  setDisabled("sim-conclude", on);
  setDisabled("final-submit", scoring || on);
  waitBadges().forEach(function (badge) {
    badge.textContent = on ? "Please wait " + waitText(left) : "";
    badge.classList.toggle("hidden", !on);
  });
  if (on) { return; }
  clearInterval(holdTimer);
  holdTimer = 0;
  // The dialog's line never keeps an old "wait" (it may have been closed meanwhile: it says so when opened again).
  var finalStatus = byId("final-status");
  if (finalStatus && (finalIsOpen() || holdWhere === finalStatus)) { finalStatus.textContent = "You can submit again."; }
  if (!finalIsOpen()) { setStatus("You can speak again."); }
  holdWhere = null;
}

/* ------------------------------------------------------- the stage in view */
// The top bar stays on screen (it is sticky), so the stage is only fully seen below it.
function topBarBottom() {
  var bar = document.querySelector(".pai-topbar");
  if (!bar) { return 0; }
  var position = window.getComputedStyle(bar).position;
  return position === "sticky" || position === "fixed" ? Math.max(0, bar.getBoundingClientRect().bottom) : 0;
}

// What shows the characters' answers: the 3D stage - or, without a 3D view (text mode, no WebGL), the
// transcript and the text box, since the stage then only holds a "not available" note.
function answerView() { return stage ? byId("sim-stage") : (transcript.closest(".sim-console") || transcript); }

// Where to scroll so all of it (or as much as fits) shows below the bar; -1 when it is in view.
function stageScrollTarget() {
  var box = answerView().getBoundingClientRect();
  var bar = topBarBottom();
  var seen = Math.min(box.bottom, window.innerHeight) - Math.max(box.top, bar);
  var fits = Math.min(box.height, window.innerHeight - bar);
  if (!box.height || fits <= 0 || (box.top >= bar && seen >= fits - 2)) { return -1; }
  return Math.max(0, window.scrollY + box.top - bar - 8);                     // 8 px: the bar's striped edge
}

function scrollPageTo(top, smooth) {
  try { window.scrollTo({ top: top, behavior: smooth ? "smooth" : "instant" }); }
  catch (err) { window.scrollTo(0, top); }                                    // a browser without "instant"
}

// When the characters answer, bring the 3D stage back into view if it is not (typing scrolls the page
// down to the text box; on phones and small laptops the stage and the box do not fit on screen together).
// It looks two frames later, once the browser has made any scroll it still owed for the last typed
// words, and again a moment after, in case the smooth scroll was cut short - unless the officer has
// scrolled, tapped or typed since. In text mode it is the transcript that is brought into view.
function showStage() {
  var asked = Date.now();
  var frame = window.requestAnimationFrame ? window.requestAnimationFrame.bind(window) : function (fn) { setTimeout(fn, 16); };
  frame(function () {
    frame(function () {
      var top = stageScrollTarget();
      if (top >= 0 && handScrollAt <= asked) { scrollPageTo(top, !(reduceMotion && reduceMotion.matches)); }
    });
  });
  clearTimeout(stageCheck);
  stageCheck = setTimeout(function () { keepStage(asked); }, 900);
}

// While the characters answer: if something other than the officer moved the stage away, put it back.
function keepStage(since) {
  var top = stageScrollTarget();
  if (top >= 0 && handScrollAt <= since) { scrollPageTo(top, false); }
}

/* ------------------------------------------------------------ transcript */
function addLine(kind, who, text, action, npcId) {
  var p = document.createElement("p");
  p.className = "line " + (kind === "officer" ? "officer" : (kind === "event" ? "event" : "npc-" + npcId.toLowerCase()));
  if (who) {
    var name = document.createElement("span");
    name.className = "who";
    name.textContent = who;
    p.appendChild(name);
  }
  if (action) {
    var em = document.createElement("em");
    em.className = "muted";
    em.textContent = " [" + action + "]";
    p.appendChild(em);
  }
  p.appendChild(document.createTextNode(" " + text));
  transcript.appendChild(p);
  transcript.scrollTop = transcript.scrollHeight;
  return p;
}

function showTurn() { byId("sim-turn").textContent = "TURN " + turn + "/" + cfg.max_turns; }

function showTension(value) {
  if (!tensionShown) { return; }                 // no meter, and the room keeps its light
  var bar = byId("sim-tension");
  var number = byId("sim-tension-num");
  if (bar) {
    bar.style.width = Math.max(2, value) + "%";
    bar.className = value > 70 ? "hot" : (value > 40 ? "warm" : "");
  }
  if (number) { number.textContent = String(value); }
  if (stage) { stage.setTension(value); }
}

// A game without tension: the meter (its label, bar and number) goes, if the page shows one at all.
function hideTensionMeter() {
  var bar = byId("sim-tension");
  var number = byId("sim-tension-num");
  var meter = bar ? (bar.closest(".sim-hud-right") || bar.closest(".tension") || bar) : null;
  if (meter) { meter.classList.add("hidden"); }
  if (number && !(meter && meter.contains(number))) { number.classList.add("hidden"); }
}

// An event shows twice for the eyes - the banner over the stage and an "EVENT:" line in the transcript - but is
// announced once: by the transcript, a live region that keeps it in order with the lines that follow (and in
// the record a screen-reader user can go back to). The banner is aria-hidden in the page.
function showEvent(name) {
  var box = byId("sim-event");
  box.textContent = bannerText(name);
  box.classList.remove("hidden");
  box.classList.toggle("danger", name === "fight" || name === "threat");
  addLine("event", "", "EVENT: " + box.textContent);
  setTimeout(function () { box.classList.add("hidden"); }, 4500);
}

/* ------------------------------------------------- callers who join later */
// A character whose call comes in on a later turn (npcs[].enters_at > 0, as in Emergency Triage) is not on the line
// yet: the page tags their roster row (li[data-npc] with small.roster-wait "Not on the line yet") and the 3D stage
// keeps them out of sight. On their first line the tag goes and their row in the Conclude dialog's "Who told the
// truth?" appears - nobody is asked to judge a caller they have not heard. Older configs have no enters_at.
var spoken = {};             // the characters who have said something (the history, then each new line)

function joinsLater(npc) { return (Number(npc && npc.enters_at) || 0) > 0; }

function byNpc(selector, id) {          // the element of `selector` whose data-npc is this character's id
  return Array.prototype.filter.call(document.querySelectorAll(selector), function (el) {
    return el.getAttribute("data-npc") === id;
  })[0] || null;
}

function guessRow(id) {
  var select = byNpc("#final-guesses select[data-npc]", id);
  return select ? (select.closest("#final-guesses > *") || select.parentElement) : null;
}

function joined(id) {
  if (own(spoken, id)) { return; }
  spoken[id] = true;
  var row = byNpc("#sim-roster [data-npc]", id);
  var tag = row ? row.querySelector(".roster-wait") : null;
  if (tag) { tag.remove(); }
  var guess = guessRow(id);
  if (guess) { guess.classList.remove("hidden"); }
}

// On load: everyone who has spoken (the stored history) is on the line; the guess rows of the others wait.
function markLateCallers() {
  (cfg.history || []).forEach(function (t) { (t.lines || []).forEach(function (l) { joined(l.npc); }); });
  cfg.npcs.forEach(function (n) {
    var guess = joinsLater(n) && !own(spoken, n.id) ? guessRow(n.id) : null;
    if (guess) { guess.classList.add("hidden"); }
  });
}

/* ------------------------------------------------- characters speaking */
async function playLines(lines, withVoice) {
  var started = Date.now();
  if (lines.length) { showStage(); }
  for (var i = 0; i < lines.length; i++) {
    if (i > 0) { keepStage(started); }
    var line = lines[i];
    var npc = npcs[line.npc];
    if (!npc) { continue; }
    addLine("npc", npc.first_name, line.text, line.action, line.npc);
    joined(line.npc);
    var ms = Math.max(2200, line.text.length * 55);
    if (stage) { stage.say(line.npc, line.text, line.emotion, line.action, ms); }
    if (withVoice && speaker && speaker.enabled) {        // how the line is said ("whispering") goes to the voice
      await speaker.speak(npc, line.text, npc.index, line.action || "");
    } else {
      await wait(withVoice ? Math.min(ms, 2400) : 0);
    }
  }
}

/* ------------------------------------------------------------- one turn */
// Why scripted characters stood in: "degraded_reason" is "unavailable" (no answer from the AI) or
// "unusable" (it answered, but the reply could not be used). Older servers send no reason.
function degradedText(data) {
  if (!data.degraded) { return ""; }
  return data.degraded_reason === "unusable"
    ? "The AI's answer could not be used - scripted characters are standing in for this turn."
    : "The AI is unavailable right now - scripted characters are standing in.";
}

// The officer spoke before pressing "Begin": the opening is acted out first, each line up for its reading time
// as after Begin (voice.js Speaker), then the officer's words are said. The turn is already busy meanwhile, so
// pressing Say it or Enter again cannot send it twice; words added to the box (typed, or said into the
// microphone) while the opening plays go with it. Returns the words to send.
async function openingFirst(text) {
  beginButton.remove();
  beginButton = null;
  try {
    await playLines(openingLines, true);
    if (micRecording()) { await micOff(); }      // a recording started meanwhile: its words go with this turn
  } catch (err) {
    console.error(err);                           // never a turn stuck as busy: the officer's words are still said
  }
  return textBox.value.trim() || text;
}

async function sendTurn() {
  if (micRecording()) { await micOff(); }       // "Say it" while recording: send the final words
  var text = textBox.value.trim();
  if (!text || busy) { return; }
  if (holding()) { return; }                      // told to wait (429): Enter does what the disabled Say it does
  if (turn >= cfg.max_turns) { openFinal(); return; }
  busy = true;                                    // one turn at a time, from here on
  byId("sim-send").disabled = true;
  if (beginButton) { text = await openingFirst(text); }
  var pending = addLine("officer", "YOU", text);    // shown at once: the AI can take a while to answer
  var heard = false;                                // true once the server has taken the turn
  textBox.value = "";
  setStatus(reactingText());
  try {
    var data = await post("/turn", { text: text, voice: voiceMetrics || {} });
    heard = true;
    voiceMetrics = null;
    turn = data.turn;
    showTurn();
    showTension(data.tension);
    byId("sim-emotion").textContent = "voice: " + data.emotion;
    byId("sim-emotion").className = "tag " + (data.emotion === "angry" ? "tag-red" : (data.emotion === "tense" ? "tag-amber" : "tag-green"));
    if (data.event && data.event !== "none") {
      showStage();
      if (stage) { stage.event(data.event, data.lines.map(function (l) { return l.npc; })); }
      showEvent(data.event);
    }
    setStatus(degradedText(data));
    await playLines(data.lines, true);
    if (data.last_turn) {
      setStatus("That was the last turn. Conclude the case to get your score.");
      openFinal();
    }
  } catch (err) {
    if (!heard) {
      // The characters never heard it: take the line back out of the transcript and give the words back
      // (before anything typed while waiting), so the officer can simply send them again.
      pending.remove();
      textBox.value = textBox.value.trim() ? text + " " + textBox.value : text;
    }
    if (err.status === 429) {                    // too fast: Say it and Conclude wait, with a countdown
      holdOff(err.retryAfter || retrySeconds({}, null), statusLine, "Slow down a little - " + err.message);
    } else if (!err.status && !heard) {          // fetch() itself failed: no connection to the server
      setStatus("Could not reach the server - check the connection, then press Say it again.");
    } else {
      setStatus(err.message);
    }
  } finally {
    busy = false;
    byId("sim-send").disabled = holding();
    if (!finalIsOpen()) { focusQuietly(textBox); }   // after the last turn the focus stays in the dialog
  }
}

/* --------------------------------------------------------- microphone */
// The "Hold to talk" button is a voice.MicButton: hold to talk, or press once to start and once to stop with
// the keyboard, a screen reader, switch access or voice control. It shows "recording" only while it really
// records, and says on the button when the microphone is blocked or needs https. A voice.js without
// MicButton (an older copy) gets the plain hold-to-talk wiring (micStart / micStop).
var mic = null;                 // the voice.MicButton
var recorder = null;            // without MicButton: the VoiceInput while recording
var micStartText = "";          // what was already typed when the recording started

function showLevel(db) { byId("sim-level").style.width = Math.max(0, Math.min(100, (db + 60) * 1.8)) + "%"; }

// A recording has finished: its words go in the box (after what was typed before), its voice sets the mood.
function micResult(result) {
  voiceMetrics = result.metrics;
  if (result.transcript) { textBox.value = micStartText + result.transcript; }
  var mood = voice.estimateEmotion(result.metrics, textBox.value);
  byId("sim-emotion").textContent = "voice: " + mood;
  byId("sim-emotion").className = "tag " + (mood === "angry" ? "tag-red" : (mood === "tense" ? "tag-amber" : "tag-green"));
  setStatus("Check the words, then press Say it.");
  if (!finalIsOpen()) { focusQuietly(textBox); }               // never behind the Conclude dialog
}

function wireMic() {
  var button = byId("sim-mic");
  if (typeof voice.MicButton === "function") {
    mic = new voice.MicButton(button, {
      status: setStatus,
      onStart: function () { micStartText = textBox.value ? textBox.value + " " : ""; },
      onLevel: showLevel,
      onText: function (words) { textBox.value = micStartText + words; },
      onResult: micResult
    });
    return;
  }
  button.addEventListener("pointerdown", function (event) { event.preventDefault(); micStart(); });
  button.addEventListener("pointerup", function () { micStop(); });
  button.addEventListener("pointerleave", function () { if (recorder) { micStop(); } });
  button.addEventListener("keydown", function (event) {          // keyboard users: Space/Enter toggles
    if (event.key === " " || event.key === "Enter") { event.preventDefault(); if (recorder) { micStop(); } else { micStart(); } }
  });
}

function micRecording() { return mic ? mic.recording() : !!recorder; }

// Stop recording now (before a turn is sent or the Conclude dialog opens); resolves once the words are in.
function micOff() {
  if (mic) { return mic.stop(); }
  return recorder ? micStop() : Promise.resolve(null);
}

async function micStart() {
  if (recorder || !voice) { return; }
  if (!voice.VoiceInput.supported()) { setStatus("This browser cannot use the microphone here - please type."); return; }
  micStartText = textBox.value ? textBox.value + " " : "";
  recorder = new voice.VoiceInput({
    onLevel: showLevel,
    onText: function (words) { textBox.value = micStartText + words; }
  });
  try {
    await recorder.start();
    byId("sim-mic").classList.add("recording");
    byId("sim-mic").setAttribute("aria-pressed", "true");
    setStatus(voice.VoiceInput.speechToTextSupported() ? "Listening… release to stop." :
      "Listening (voice typing is not supported in this browser - type your words too).");
  } catch (err) {
    recorder = null;
    setStatus("Microphone permission was refused - you can type instead.");
  }
}

async function micStop() {
  if (!recorder) { return; }
  var current = recorder;
  recorder = null;
  var result = await current.stop();
  byId("sim-mic").classList.remove("recording");
  byId("sim-mic").setAttribute("aria-pressed", "false");
  byId("sim-level").style.width = "0%";
  micResult(result);
}

/* ------------------------------------------------------------- finish */
// The Conclude dialog is modal: while it is open the rest of the page is inert (no focus, hidden from
// screen readers), Tab and Shift+Tab go round its own fields, Escape closes it, and the focus then
// returns to what had it before (normally the Conclude button).
function finalIsOpen() { return !byId("sim-final").classList.contains("hidden"); }

function dialogFields() {
  var all = byId("sim-final").querySelectorAll("select, textarea, input, button, a[href], [tabindex]:not([tabindex='-1'])");
  return Array.prototype.filter.call(all, function (el) { return !el.disabled && el.getClientRects().length > 0; });
}

function focusFirstField() { focusQuietly(dialogFields()[0] || byId("final-decision")); }

// Make everything outside the dialog inert: the siblings of the dialog and of each of its ancestors.
function setPageInert(on) {
  inertParts.forEach(function (el) { el.removeAttribute("inert"); });
  inertParts = [];
  if (!on) { return; }
  for (var node = byId("sim-final"); node && node.parentElement && node !== document.body; node = node.parentElement) {
    Array.prototype.forEach.call(node.parentElement.children, function (el) {
      if (el !== node && !el.hasAttribute("inert") && !/^(SCRIPT|STYLE|LINK|META|TEMPLATE)$/.test(el.tagName)) {
        el.setAttribute("inert", "");
        inertParts.push(el);
      }
    });
  }
}

function openFinal() {
  micOff();                                       // a recording never runs on behind the dialog
  if (finalIsOpen()) { focusFirstField(); return; }
  var active = document.activeElement;
  finalOpener = active && active !== document.body ? active : null;
  byId("sim-final").classList.remove("hidden");
  setPageInert(true);
  focusFirstField();
}

function closeFinal() {
  if (!finalIsOpen() || scoring) { return; }     // while the judge scores, the dialog shows how it goes
  byId("sim-final").classList.add("hidden");
  setPageInert(false);
  // Back to what opened it (normally Conclude); a disabled button cannot take the focus - Conclude waits after a
  // "too fast" refusal (holdOff) - and the focus would be lost to the page: the text box takes it then.
  var usable = function (el) { return !!el && document.body.contains(el) && !el.disabled; };
  var back = usable(finalOpener) ? finalOpener : (usable(byId("sim-conclude")) ? byId("sim-conclude") : textBox);
  finalOpener = null;
  focusQuietly(back);
}

function dialogKeys(event) {
  if (event.isComposing || event.keyCode === 229) { return; }      // an input method is still composing a word
  if (event.key === "Escape") { event.preventDefault(); closeFinal(); return; }
  if (event.key !== "Tab") { return; }
  var fields = dialogFields();
  if (!fields.length) { event.preventDefault(); return; }
  var first = fields[0];
  var last = fields[fields.length - 1];
  var here = document.activeElement;
  if (event.shiftKey && (here === first || fields.indexOf(here) < 0)) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && (here === last || fields.indexOf(here) < 0)) {
    event.preventDefault();
    first.focus();
  }
}

async function submitFinal() {
  var guesses = {};
  document.querySelectorAll("#final-guesses select[data-npc]").forEach(function (sel) {
    if (sel.value) { guesses[sel.getAttribute("data-npc")] = sel.value; }
  });
  var button = byId("final-submit");
  button.disabled = true;
  byId("final-cancel").disabled = true;          // the game is being finished: no going back to the scene
  scoring = true;
  byId("final-status").textContent = "The AI judge is scoring your handling of the case…";
  try {
    var data = await post("/finish", { guesses: guesses, decision: byId("final-decision").value });
    window.location.href = data.redirect || cfg.result_url;
  } catch (err) {
    scoring = false;
    if (err.status === 429) {                     // too fast: Submit waits, with a countdown (as Say it does)
      holdOff(err.retryAfter || retrySeconds({}, null), byId("final-status"), err.message);
    } else {
      byId("final-status").textContent = err.message;
    }
    button.disabled = holding();
    byId("final-cancel").disabled = false;
    if (button.disabled) { focusQuietly(byId("final-decision")); }   // Submit waits: the focus waits next to it
    else { focusQuietly(button); }                // the disabled button lost the focus: give it back
  }
}

/* ------------------------------------------------------------- set-up */
function wire() {
  byId("sim-form").addEventListener("submit", function (event) { event.preventDefault(); sendTurn(); });
  ["wheel", "touchmove", "pointerdown", "keydown"].forEach(function (name) {   // the officer scrolls, taps or types
    window.addEventListener(name, function () { handScrollAt = Date.now(); }, { passive: true });
  });
  textBox.addEventListener("keydown", function (event) {
    if (event.isComposing || event.keyCode === 229) { return; }    // Enter that confirms an input-method word
    if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); sendTurn(); }
  });
  byId("sim-conclude").addEventListener("click", function () {
    if (turn === 0) { setStatus("Talk to the characters at least once before concluding."); return; }
    openFinal();
  });
  byId("final-cancel").addEventListener("click", closeFinal);
  byId("final-submit").addEventListener("click", submitFinal);
  document.addEventListener("keydown", function (event) { if (finalIsOpen()) { dialogKeys(event); } });
  document.addEventListener("focusin", function (event) {            // focus never wanders behind the dialog
    if (finalIsOpen() && !byId("sim-final").contains(event.target)) { focusFirstField(); }
  });
  window.addEventListener("pageshow", function (event) {   // "Back" from the result page, out of the browser's
    if (event.persisted && scoring) { window.location.reload(); }   // page cache: the server shows the real state
  });
  var mute = byId("sim-mute");
  mute.addEventListener("click", function () {
    if (!speaker) { return; }
    speaker.enabled = !speaker.enabled;
    if (!speaker.enabled) { speaker.cancel(); }
    mute.setAttribute("aria-pressed", speaker.enabled ? "false" : "true");
    mute.querySelector("span").textContent = speaker.enabled ? "Voices on" : "Voices off";
  });
  if (!speaker) { mute.disabled = true; mute.querySelector("span").textContent = "No voices in this browser"; }
  if (voice) {                                    // last: a microphone problem never stops the rest of the page
    try { wireMic(); } catch (err) { mic = null; setStatus("The microphone cannot be used here - please type."); }
  }
}

// What the 3D stage needs to pick its set (D7): the game and the story's room ("" = the game's own set). The setting
// goes too: a stage that picks its set from the words of the setting still finds them. Never the story id.
function stageOptions() {
  return { game: String((cfg.game && cfg.game.key) || ""), room: String(cfg.room || ""),
           setting: String(cfg.setting || "") };
}

// The stage keeps a character who joins later (enters_at > 0) out of sight until their first say(); one who has
// already spoken (a game opened again later) is given to it as there from the start.
function stageNpcs() {
  return cfg.npcs.map(function (n) {
    return joinsLater(n) && own(spoken, n.id) ? Object.assign({}, n, { enters_at: 0 }) : n;
  });
}

async function start() {
  if (!tensionShown) { hideTensionMeter(); }
  markLateCallers();
  try {
    var sim = await import(cfg.assets.sim3d);
    if (sim.webglAvailable()) {
      stage = sim.createStage(byId("sim-stage"), byId("sim-overlay"), stageNpcs(), stageOptions());
    } else {
      byId("sim-fallback").classList.remove("hidden");
    }
  } catch (err) {
    byId("sim-fallback").classList.remove("hidden");
  }
  try {
    voice = await import(cfg.assets.voice);
    speaker = voice.Speaker.supported() ? new voice.Speaker() : null;
  } catch (err) {
    voice = null;
  }
  wire();
  showTurn();
  showTension(cfg.tension);

  // Earlier turns go straight into the transcript; the opening is acted out once you press Begin
  // (browsers only allow speech after a click).
  var earlier = cfg.history.filter(function (t) { return t.turn > 0; });
  var opening = cfg.history.length ? cfg.history[0].lines : [];
  if (earlier.length) {
    opening.forEach(function (l) { addLine("npc", npcs[l.npc] ? npcs[l.npc].first_name : l.npc, l.text, l.action, l.npc); });
    earlier.forEach(function (t) {
      addLine("officer", "YOU", t.officer);
      t.lines.forEach(function (l) { addLine("npc", npcs[l.npc] ? npcs[l.npc].first_name : l.npc, l.text, l.action, l.npc); });
    });
    setStatus("Welcome back - continue where you left off.");
    focusQuietly(textBox);
    return;
  }
  var begin = document.createElement("button");
  begin.type = "button";
  begin.className = "btn btn-amber sim-begin";
  begin.textContent = gameWord("begin_label");
  byId("sim-stage").appendChild(begin);
  beginButton = begin;
  openingLines = opening;
  begin.addEventListener("click", async function () {
    begin.remove();
    beginButton = null;
    await playLines(opening, true);
    setStatus(yourTurnText());
    focusQuietly(textBox);
  });
}

start();
