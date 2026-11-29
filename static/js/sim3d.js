/*
  The 3D scene for the simulations (an ES module, loaded by training.js).

  What it draws (Three.js, served from /static/vendor - no CDN):
    - the room of the game's place, one of a few light sets on the same floor and
      walls (a sign naming the place - its text shrinks to fit the frame - a
      notice, a few props, lamps): a police-station front desk (the officer's
      counter in the foreground, the people standing at it), a help desk, a
      control room (the officer at a call-taker's console; each caller on a phone
      line of their own, spaced apart, with a handset and a "LINE n" plate), an
      interview room and a training-school assessment room (the people seated at
      a table, no counter), a festival booth, a classroom. The story's room picks
      the set (D7); without one the game and its setting do (see stageSet). The
      camera is the officer's eyes; on a narrow, portrait stage it steps back so
      that everyone stays in the picture;
    - up to 4 characters built from simple shapes, each with its own clothing
      colour, a skin tone drawn from the scenario's cast (never from the role,
      story slot or truthfulness; relatives share one: see skinTones), a name tag
      and a speech bubble that follow their head, always inside the stage, below
      the HUD and clear of the event banner (long lines wrap inside the stage),
      with a pointer at the speaker even when the bubble cannot be centred on them.
      A caller whose call comes in later (enters_at > 0) is not there until their
      first line (in the control room their phone line waits, unlit).

  What it animates:
    - breathing and small head movements while idle; the mouth and head move while
      a character talks;
    - emotions: angry characters raise and shake an arm (clothes glow red),
      nervous ones fidget, scared or crying ones hold their arms in;
    - a "fight": two characters lunge at each other, the camera shakes and a red
      alarm light flashes;
    - tension (0-100) slowly turns the room light from neutral to red.
  With prefers-reduced-motion there is no camera shake, no blinking light, no
  lunging and no shaking arms (the alarm light glows steadily instead).

  Public API (what training.js uses):
      const stage = createStage(stageElement, overlayElement, npcs, {game, room, setting})
        (the 4th argument is optional, and so is each of its keys: room - front_desk,
        help_desk, interview_room, control_room, briefing_room, festival_booth or
        classroom, '' for the game's own - picks the set; what it leaves out (and the
        history: who has spoken so far) is read from the page's #sim-config block.
        The story id plays no part: the servers keep it off the page)
      stage.say(npcId, text, emotion, action, milliseconds)   // a late caller appears
      stage.setTension(0..100)
      stage.event("fight", ["A", "B"])
      stage.dispose()
      skinTones(npcs)        // one skin colour per character (also used by the checks)
      stageSet(options)      // {kind, room, sign}: the set a page gets (also used by the checks)

  For Python readers: `function f(a) {}` is `def f(a):`, and the object returned at
  the end ({ say: ..., setTension: ... }) is like returning a small Python object
  with methods.
*/
import * as THREE from "/static/vendor/three/three.module.js";

var CLOTHES = { A: 0x3d6aa0, B: 0xa04040, C: 0x5f8a3a, D: 0x7d5a96 };    // blue, red, green, purple
var SKIN = [0xe2b896, 0xc68642, 0x8d5524, 0xf1c9a0, 0xa86b45];

// A small, stable text hash (FNV-1a, 32 bit): the same text always gives the same number.
function hashText(text) {
  var h = 0x811c9dc5;
  for (var i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

// A tiny seeded random number generator (mulberry32): the same seed gives the same numbers (0 <= n < 1).
function seededRandom(seed) {
  var a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    var t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Skin tones, one per character (same order as npcs). Never taken from a character's role, story slot, age or
// truthfulness: the server draws every name from the scenario's seed, so all the names in the scene together
// seed a shuffle of the five tones, and each family takes the next one. Relatives look related: a character with
// family_of (the letter of the relative the server says they belong with) is in that relative's family, whatever
// surname each carries (Zielinska and Zielinski, a single name, a grandchild with another family name); people
// who share a surname (the words after the first name) are one family too, as before. Everyone else gets a tone
// of their own, so a scene without family ties looks exactly as it did. The same scenario always looks the same,
// and another seed gives another cast.
export function skinTones(npcs) {
  var cast = npcs || [];
  var names = cast.map(function (npc) {
    return String((npc && (npc.name || npc.first_name || npc.id)) || "").trim();
  });
  var random = seededRandom(hashText(names.join("|")));
  var order = SKIN.slice();
  for (var i = order.length - 1; i > 0; i--) {                  // Fisher-Yates shuffle
    var j = Math.floor(random() * (i + 1));
    var swap = order[i];
    order[i] = order[j];
    order[j] = swap;
  }
  // Who belongs together: everyone starts as a family of their own (the earliest member names it); the same
  // surname, or family_of naming another character of the scene, joins two families.
  var head = names.map(function (name, n) { return n; });
  function familyOf(n) { while (head[n] !== n) { n = head[n]; } return n; }
  function join(a, b) {
    a = familyOf(a);
    b = familyOf(b);
    if (a !== b) { head[Math.max(a, b)] = Math.min(a, b); }
  }
  var seen = {};                       // surname or name -> the first character with it
  var place = {};                      // character letter -> where it is in the cast
  names.forEach(function (name, n) {
    var surname = name.replace(/^\S+\s*/, "").toLowerCase();
    var family = surname ? "surname " + surname : "name " + name;
    if (Object.prototype.hasOwnProperty.call(seen, family)) { join(n, seen[family]); } else { seen[family] = n; }
    var letter = cast[n] && cast[n].id;
    if (letter && !Object.prototype.hasOwnProperty.call(place, letter)) { place[letter] = n; }
  });
  cast.forEach(function (npc, n) {
    var kin = npc && npc.family_of;
    if (kin && Object.prototype.hasOwnProperty.call(place, kin)) { join(n, place[kin]); }
  });
  var families = {};
  var taken = 0;
  return names.map(function (name, n) {
    var family = "family " + familyOf(n);
    if (!Object.prototype.hasOwnProperty.call(families, family)) {
      families[family] = order[taken % order.length];
      taken += 1;
    }
    return families[family];
  });
}

export function webglAvailable() {
  try {
    var canvas = document.createElement("canvas");
    return !!(window.WebGLRenderingContext && (canvas.getContext("webgl2") || canvas.getContext("webgl")));
  } catch (err) {
    return false;
  }
}

// A canvas texture with centred bold text inside a frame (signs, notices, posters). The font shrinks from
// `size` until every line fits clear of the frame, whatever the words and whichever font the device has
// (Arial is not everywhere; the fallbacks are often wider).
function textTexture(lines, width, height, background, color, size) {
  var canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  var ctx = canvas.getContext("2d");
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = color;
  ctx.lineWidth = 6;
  ctx.strokeRect(8, 8, width - 16, height - 16);
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  var step = height / (lines.length + 1);
  var room = width - 48;                         // 24 px each side: the frame and a margin
  function useSize() { ctx.font = "bold " + size + "px Arial, Helvetica, sans-serif"; }
  function widest() { return Math.max.apply(null, lines.map(function (line) { return ctx.measureText(line).width; })); }
  useSize();
  while (size > 12 && (widest() > room || size > step * 0.9)) {
    size -= 2;
    useSize();
  }
  lines.forEach(function (line, i) { ctx.fillText(line, width / 2, step * (i + 1), room); });
  var texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

// ---- the room: each game is dressed and labelled as the place its briefing names ("Where: ...")
// Each set: the sign and the notice on the back wall; the room (D7, catalog.ROOMS) it is one of; what stands
// between the officer (the camera) and the people - front: the front desk's "counter" (forms, a monitor), a
// call-taker's "console", a "teacher"'s desk, or nothing ("") when the people sit at a table; and how the people
// are placed - people: "line" (standing side by side at the counter), "seated" (on chairs behind a table, `table`
// metres deep towards the officer; `panel`: an assessment board's table, closed at the front) or "lines" (callers
// on phone lines of their own, spaced apart).
var SETS = {
  desk: { sign: "POLICE STATION  ·  FRONT DESK", notice: ["YOUR SAFETY", "IS OUR DUTY", "Free interpreters", "on request"],
          room: "front_desk", front: "counter", people: "line" },
  help: { sign: "POLICE HELP DESK", notice: ["HOW CAN", "WE HELP?", "Free interpreters", "on request"],
          room: "help_desk", front: "counter", people: "line" },
  control: { sign: "POLICE CONTROL ROOM", notice: ["EVERY CALL", "MATTERS", "All calls", "are recorded"],
             room: "control_room", front: "console", people: "lines" },
  interview: { sign: "INTERVIEW ROOM  ·  RECORDING", notice: ["THIS ROOM", "IS RECORDED", "Audio and video", "in use"],
               room: "interview_room", front: "", people: "seated", table: 2.3, panel: false },
  quiet: { sign: "QUIET INTERVIEW ROOM", notice: ["YOU ARE", "NOT ALONE", "Support is", "available"],
           room: "interview_room", front: "counter", people: "line" },
  briefing: { sign: "POLICE TRAINING SCHOOL  ·  ASSESSMENT", notice: ["TRAINING", "SCHOOL", "Assessment", "in progress"],
              room: "briefing_room", front: "", people: "seated", table: 0.95, panel: true },
  cyber: { sign: "CYBER CRIME HELP DESK", notice: ["YOUR SAFETY", "IS OUR DUTY", "Free interpreters", "on request"],
           room: "help_desk", front: "counter", people: "line" },
  booth: { sign: "FESTIVAL POLICE BOOTH", notice: ["LOST OR", "SEPARATED?", "Stay here,", "we will help"],
           room: "festival_booth", front: "counter", people: "line" },
  classroom: { sign: "CLASSROOM", notice: ["QUESTIONS", "ARE WELCOME", "Ask about", "anything"],
               room: "classroom", front: "teacher", people: "line" }
};
// The story's room (Variant.room, D7) -> the set it gets.
var ROOM_SETS = { front_desk: "desk", help_desk: "help", interview_room: "interview", control_room: "control",
                  briefing_room: "briefing", festival_booth: "booth", classroom: "classroom" };
// Words in the scenario's setting -> the set and (for front desks) the sign; the first match wins.
var PLACES = [
  [/control room/i, "control", ""],
  [/quiet interview room/i, "quiet", ""],
  [/interview room/i, "interview", ""],
  [/training school|briefing room/i, "briefing", ""],
  [/cyber/i, "cyber", ""],
  [/festival/i, "booth", ""],
  [/railway/i, "desk", "RAILWAY POLICE BOOTH"],
  [/traffic/i, "desk", "TRAFFIC POLICE DESK"],
  [/help desk/i, "desk", "COMMUNITY POLICE HELP DESK"],
  [/police post/i, "desk", "NEIGHBOURHOOD POLICE POST"]
];
// Otherwise the game decides (catalog keys); every other game is at a police station's front desk.
var GAME_SETS = { emergency_triage: "control", interview_room: "interview", what_if: "briefing", cyber_desk: "cyber" };

// The set for a page ({kind, room, sign}). Without a room (every story today: Variant.room is ""), the setting's
// place, else the game's own set, else the front desk (the first pass's choice, T27). With one of the seven rooms,
// that room's set - unless the setting's or the game's set already is one of that room (a quiet interview room,
// a cyber help desk, a traffic police desk keep their own set and sign). The story id is not used (the servers keep
// it off the page - it would tell which version of a story, and so which answers, is played): the setting tells
// the stories of a game apart.
export function stageSet(options) {
  var where = options || {};
  var setting = String(where.setting || "");
  var game = String(where.game || "");
  var room = String(where.room || "");
  var kind = Object.prototype.hasOwnProperty.call(GAME_SETS, game) ? GAME_SETS[game] : "desk";
  var sign = "";
  for (var i = 0; i < PLACES.length; i++) {
    if (PLACES[i][0].test(setting)) {
      kind = PLACES[i][1];
      sign = PLACES[i][2];
      break;
    }
  }
  if (Object.prototype.hasOwnProperty.call(ROOM_SETS, room) && SETS[kind].room !== room) {
    kind = ROOM_SETS[room];
    sign = "";
  }
  return { kind: kind, room: SETS[kind].room, sign: sign || SETS[kind].sign };
}

// The game, its setting and room, and the conversation so far, from the page's own config block.
function pageConfig(container) {
  try {
    var block = (container.ownerDocument || document).getElementById("sim-config");
    var cfg = block ? JSON.parse(block.textContent) : {};
    return { game: cfg.game && cfg.game.key, setting: cfg.setting, room: cfg.room, history: cfg.history };
  } catch (err) {
    return {};
  }
}

// What createStage was given ({game, room, setting}, as training.js passes it), over what the page says: the
// history is on the page only.
function stageOptions(container, options) {
  var where = pageConfig(container);
  Object.keys(options || {}).forEach(function (key) {
    if (options[key] !== undefined && options[key] !== null) { where[key] = options[key]; }
  });
  return where;
}

// The characters who have spoken in the game so far (a late caller who has is on the line already).
function spokenIn(history) {
  var spoken = {};
  (Array.isArray(history) ? history : []).forEach(function (turn) {
    (turn && Array.isArray(turn.lines) ? turn.lines : []).forEach(function (line) {
      if (line && line.npc) { spoken[line.npc] = true; }
    });
  });
  return spoken;
}

function floorTexture() {
  var canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  var ctx = canvas.getContext("2d");
  for (var y = 0; y < 4; y++) {
    for (var x = 0; x < 4; x++) {
      ctx.fillStyle = (x + y) % 2 ? "#4a5243" : "#5a6352";
      ctx.fillRect(x * 64, y * 64, 64, 64);
    }
  }
  var texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(6, 4);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function box(w, h, d, color, x, y, z) {
  var mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), new THREE.MeshStandardMaterial({ color: color, roughness: 0.85 }));
  mesh.position.set(x, y, z);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

// Props are named "prop-<what>" (handy when inspecting the scene; every group in the scene has a name).
function prop(name, object) {
  object.name = "prop-" + name;
  return object;
}

function waitingBench(scene) {
  var bench = prop("bench", new THREE.Group());
  bench.add(box(4.2, 0.12, 0.6, 0x5a4632, -0.6, 0.55, -2.4));
  [-2.5, 1.3].forEach(function (x) { bench.add(box(0.12, 0.55, 0.5, 0x3a2c1f, x, 0.27, -2.4)); });
  scene.add(bench);
}

function wallPanel(name, width, height, x, y, material) {
  var panel = new THREE.Mesh(new THREE.PlaneGeometry(width, height), material);
  panel.position.set(x, y, -2.92);
  return prop(name, panel);
}

function pottedPlant(x, z) {
  var plant = prop("plant", new THREE.Group());
  plant.add(box(0.4, 0.45, 0.4, 0x7a5a3a, x, 0.22, z));
  var leaves = new THREE.Mesh(new THREE.SphereGeometry(0.45, 12, 10), new THREE.MeshStandardMaterial({ color: 0x3f6e35, roughness: 0.9 }));
  leaves.position.set(x, 0.85, z);
  plant.add(leaves);
  return plant;
}

var TABLE_TOP = 0.78;   // height of the table the people sit at (seated sets)
var SEAT_DROP = 0.45;   // a seated person is this much lower (legs under the table, out of sight)
var LINE_GAP = 2.3;     // metres between two callers' phone lines (people at a counter: 1.75)
var LINE_IDLE = 0.05;   // how a phone line glows: no one on it yet, a caller on it, the caller speaking
var LINE_ON = 0.45;
var LINE_TALKING = 0.95;

function table(width, depth, x, z, panel) {
  var top = prop("table", new THREE.Group());
  top.add(box(width, 0.06, depth, 0x6a5238, x, TABLE_TOP - 0.03, z));
  [-1, 1].forEach(function (sx) {
    [-1, 1].forEach(function (sz) {
      top.add(box(0.07, TABLE_TOP - 0.06, 0.07, 0x3a2c1f, x + sx * (width / 2 - 0.12), (TABLE_TOP - 0.06) / 2,
                  z + sz * (depth / 2 - 0.12)));
    });
  });
  if (panel) { top.add(box(width - 0.1, TABLE_TOP - 0.22, 0.04, 0x5a4632, x, (TABLE_TOP - 0.06) / 2 + 0.08, z + depth / 2 - 0.06)); }
  return top;
}

function chair(x, z, turn) {
  var seat = prop("chair", new THREE.Group());
  seat.add(box(0.6, 0.07, 0.5, 0x3a4a5a, 0, 0.47, 0));
  seat.add(box(0.7, 0.9, 0.07, 0x3a4a5a, 0, 0.95, -0.27));                // the back shows behind the shoulders
  [[-0.25, -0.2], [0.25, -0.2], [-0.25, 0.2], [0.25, 0.2]].forEach(function (leg) {
    seat.add(box(0.05, 0.45, 0.05, 0x222222, leg[0], 0.22, leg[1]));
  });
  seat.position.set(x, 0, z);
  seat.rotation.y = turn;
  return seat;
}

// A caller's own phone line: a panel behind them that glows while they are on the line, framed, with a
// "LINE n" plate on top (the panel waits unlit until their call comes in).
function phoneLine(number, home) {
  var line = prop("line-" + number, new THREE.Group());
  var glow = new THREE.MeshStandardMaterial({ color: 0x0d1924, emissive: 0x1d4a7a, emissiveIntensity: LINE_IDLE, roughness: 0.9 });
  var panel = new THREE.Mesh(new THREE.PlaneGeometry(1.9, 2.55), glow);
  panel.position.set(home.x, 1.32, home.z - 0.55);
  line.add(panel);
  line.add(box(1.99, 0.05, 0.05, 0x58646c, home.x, 2.6, home.z - 0.54));
  line.add(box(0.05, 2.6, 0.05, 0x58646c, home.x - 0.97, 1.3, home.z - 0.54));
  line.add(box(0.05, 2.6, 0.05, 0x58646c, home.x + 0.97, 1.3, home.z - 0.54));
  var label = new THREE.MeshBasicMaterial({ map: textTexture(["LINE " + number], 256, 96, "#0b1620", "#8fd3ff", 60) });
  var plate = new THREE.Mesh(new THREE.PlaneGeometry(0.9, 0.34), label);
  plate.position.set(home.x, 2.84, home.z - 0.53);
  line.add(plate);
  return { group: line, glow: glow, label: label };
}

// A phone held to a caller's ear, along the cheek towards the mouth (it moves with the head).
function handset() {
  var phone = prop("handset", new THREE.Group());
  phone.add(box(0.07, 0.26, 0.11, 0xc9ced4, 0, 0, 0));
  phone.position.set(0.215, -0.07, 0.09);
  phone.rotation.set(-0.5, 0, 0.15);
  return phone;
}

// The few props that make each set (everything stays behind the people or on the officer's desk or table).
var PROPS = {
  desk: waitingBench,
  help: function (scene) {             // a leaflet rack and a plant instead of a waiting bench
    var rack = prop("leaflets", new THREE.Group());
    rack.add(box(0.9, 1.5, 0.3, 0x4a4f57, -2.7, 0.75, -2.6));
    [0x3d8ad6, 0xf2b632, 0x5fb35a, 0xe0483e].forEach(function (colour, n) {
      rack.add(box(0.34, 0.26, 0.04, colour, -2.7 + (n % 2 ? 0.2 : -0.2), 0.6 + Math.floor(n / 2) * 0.5, -2.43));
    });
    scene.add(rack);
    scene.add(pottedPlant(2.6, -2.4));
  },
  control: function (scene) {          // the dispatch screen on the wall (the callers' lines stand in the room)
    scene.add(wallPanel("dispatch", 2.2, 1.0, 5.7, 3.0, new THREE.MeshBasicMaterial({
      map: textTexture(["DISPATCH", "Units  ·  Map  ·  Calls"], 512, 232, "#0e2a1c", "#9fe0b8", 48)
    })));
  },
  interview: function (scene) {        // an observation window, and the recorder on the table
    scene.add(wallPanel("mirror", 3.4, 1.5, 1.4, 2.6,
      new THREE.MeshStandardMaterial({ color: 0x0d1418, roughness: 0.15, metalness: 0.6 })));
    var recorder = prop("recorder", new THREE.Group());
    recorder.add(box(0.5, 0.12, 0.3, 0x15181c, 0.7, TABLE_TOP + 0.06, 1.95));
    var light = new THREE.Mesh(new THREE.SphereGeometry(0.03, 8, 8), new THREE.MeshBasicMaterial({ color: 0xff3030 }));
    light.position.set(0.88, TABLE_TOP + 0.13, 1.95);
    recorder.add(light);
    scene.add(recorder);
  },
  quiet: function (scene) {            // a sofa, a plant and tissues instead of a bench
    var sofa = prop("sofa", new THREE.Group());
    sofa.add(box(3.0, 0.45, 0.8, 0x56607a, -0.6, 0.32, -2.45));
    sofa.add(box(3.0, 0.6, 0.2, 0x4a5368, -0.6, 0.75, -2.8));
    scene.add(sofa);
    scene.add(pottedPlant(3.2, -2.4));
    scene.add(prop("tissues", box(0.3, 0.12, 0.18, 0xf2f2f2, 0.6, 1.17, 3.45)));
  },
  briefing: function (scene) {         // a whiteboard, and the assessors' papers on their table
    scene.add(wallPanel("whiteboard", 3.6, 1.6, 1.0, 2.5, new THREE.MeshBasicMaterial({
      map: textTexture(["SCENARIO ASSESSMENT", "Facts  ·  Law  ·  Action"], 768, 340, "#f4f4ef", "#2a3a5a", 56)
    })));
    var papers = prop("papers", new THREE.Group());
    [-0.9, 0.7].forEach(function (x) { papers.add(box(0.42, 0.015, 0.3, 0xf4f1e6, x, TABLE_TOP + 0.01, 0.85)); });
    scene.add(papers);
  },
  cyber: function (scene) {            // the front desk plus a fraud poster and a second screen
    waitingBench(scene);
    scene.add(wallPanel("poster", 1.3, 1.1, 2.9, 2.4, new THREE.MeshBasicMaterial({
      map: textTexture(["NEVER SHARE", "PASSWORDS OR", "ONE-TIME CODES"], 512, 432, "#16324a", "#e8f1f8", 46)
    })));
    var screen = prop("monitor2", new THREE.Group());
    screen.add(box(0.9, 0.55, 0.06, 0x111418, -1.0, 1.45, 3.4));
    screen.add(box(0.12, 0.25, 0.12, 0x222222, -1.0, 1.2, 3.42));
    scene.add(screen);
  },
  booth: function (scene) {            // festival bunting across the top of the wall
    var flags = prop("bunting", new THREE.Group());
    var colours = [0xe0483e, 0xf2b632, 0x3d8ad6, 0x5fb35a, 0xd65fb0];
    for (var i = 0; i < 15; i++) {
      var flag = new THREE.Mesh(new THREE.ConeGeometry(0.16, 0.34, 3), new THREE.MeshStandardMaterial({ color: colours[i % 5], roughness: 0.8 }));
      flag.rotation.x = Math.PI;                  // pointing down
      flag.position.set(-7 + i, 5.5 - Math.sin(i / 14 * Math.PI) * 0.3, -2.85);
      flags.add(flag);
    }
    scene.add(flags);
  },
  classroom: function (scene) {        // a blackboard and the pupils' desks along the back wall
    scene.add(wallPanel("blackboard", 3.8, 1.5, 1.0, 2.5, new THREE.MeshBasicMaterial({
      map: textTexture(["TODAY'S LESSON", "Your rights  ·  Staying safe"], 768, 300, "#25402f", "#eef2e8", 52)
    })));
    var desks = prop("desks", new THREE.Group());
    [-4.2, -2.6, 2.6, 4.2].forEach(function (x) {
      desks.add(box(1.1, 0.06, 0.6, 0x7a5a3a, x, 0.72, -2.3));
      desks.add(box(1.0, 0.69, 0.5, 0x5a4632, x, 0.35, -2.3));
    });
    scene.add(desks);
  }
};

// What stands between the officer and the people (SETS[...].front).
var FRONTS = {
  counter: function (scene) {          // the front desk: the camera looks over it
    var desk = prop("counter", new THREE.Group());
    desk.add(box(5.6, 1.05, 0.95, 0x5a4632, 0, 0.52, 3.55));
    desk.add(box(5.8, 0.07, 1.05, 0x3e3224, 0, 1.08, 3.55));
    desk.add(box(0.9, 0.55, 0.06, 0x111418, -2.1, 1.45, 3.4));        // monitor
    desk.add(box(0.12, 0.25, 0.12, 0x222222, -2.1, 1.2, 3.42));
    var forms = prop("forms", new THREE.Group());                      // forms on the desk
    forms.add(box(0.7, 0.02, 0.5, 0xf4f1e6, 1.4, 1.13, 3.45));
    forms.add(box(0.5, 0.02, 0.35, 0xe8e2cf, 1.9, 1.135, 3.6));
    desk.add(forms);
    scene.add(desk);
  },
  console: function (scene) {          // a call-taker's console: two screens, a keyboard and a headset
    var desk = prop("console", new THREE.Group());
    desk.add(box(5.6, 0.95, 0.9, 0x262d33, 0, 0.47, 3.55));
    desk.add(box(5.8, 0.06, 1.0, 0x1b2126, 0, 0.98, 3.55));
    [[-2.2, 0x24507e], [2.2, 0x2c6b4a]].forEach(function (s) {        // low, so that no caller is hidden
      desk.add(box(0.8, 0.46, 0.05, 0x111418, s[0], 1.22, 3.35));
      var screen = new THREE.Mesh(new THREE.PlaneGeometry(0.72, 0.38), new THREE.MeshBasicMaterial({ color: s[1] }));
      screen.position.set(s[0], 1.22, 3.38);
      desk.add(screen);
    });
    desk.add(box(1.1, 0.03, 0.35, 0x15181c, -0.3, 1.03, 3.6));
    var set = prop("headset", new THREE.Group());
    var band = new THREE.Mesh(new THREE.TorusGeometry(0.14, 0.018, 8, 16, Math.PI), new THREE.MeshStandardMaterial({ color: 0x15181c, roughness: 0.6 }));
    band.position.set(1.1, 1.16, 3.6);
    set.add(band);
    [-0.14, 0.14].forEach(function (dx) { set.add(box(0.07, 0.11, 0.11, 0x15181c, 1.1 + dx, 1.07, 3.6)); });
    desk.add(set);
    scene.add(desk);
  },
  teacher: function (scene) {          // the teacher's desk, with books (no forms)
    var desk = prop("teacher-desk", new THREE.Group());
    desk.add(box(5.6, 1.05, 0.95, 0x5a4632, 0, 0.52, 3.55));
    desk.add(box(5.8, 0.07, 1.05, 0x3e3224, 0, 1.08, 3.55));
    desk.add(box(0.5, 0.1, 0.36, 0x8a3a2e, 1.5, 1.165, 3.5));
    desk.add(box(0.46, 0.08, 0.34, 0x2e5a8a, 1.52, 1.255, 3.5));
    scene.add(desk);
  }
};

function buildRoom(scene, place) {
  var set = SETS[place.kind];
  var floor = new THREE.Mesh(new THREE.PlaneGeometry(22, 14), new THREE.MeshStandardMaterial({ map: floorTexture(), roughness: 0.95 }));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  var wallMat = new THREE.MeshStandardMaterial({ color: 0x3a4433, roughness: 1 });
  var back = new THREE.Mesh(new THREE.PlaneGeometry(22, 7), wallMat);
  back.position.set(0, 3.5, -3);
  back.receiveShadow = true;
  scene.add(back);
  [-8, 8].forEach(function (x) {
    var side = new THREE.Mesh(new THREE.PlaneGeometry(14, 7), wallMat);
    side.position.set(x, 3.5, 3);
    side.rotation.y = x < 0 ? Math.PI / 2 : -Math.PI / 2;
    scene.add(side);
  });
  scene.add(box(22, 1.1, 0.12, 0x2a3324, 0, 0.55, -2.94));          // wall panelling

  var sign = new THREE.Mesh(new THREE.PlaneGeometry(5.2, 0.9), new THREE.MeshBasicMaterial({
    map: textTexture([place.sign], 1024, 176, "#1b2416", "#f2b632", 64)
  }));
  sign.position.set(0, 4.2, -2.93);
  scene.add(sign);

  // The callers' phone lines fill the middle of the room: the notice and the clock move out to the sides.
  var wide = set.people === "lines";
  var notice = new THREE.Mesh(new THREE.PlaneGeometry(1.6, 1.1), new THREE.MeshBasicMaterial({
    map: textTexture(set.notice, 512, 352, "#e6dab0", "#1b2416", 40)
  }));
  notice.position.set(wide ? -5.9 : -4.6, wide ? 3.05 : 2.4, -2.93);
  scene.add(prop("notice", notice));

  var clockFace = new THREE.Mesh(new THREE.CircleGeometry(0.42, 32), new THREE.MeshStandardMaterial({ color: 0xf1ecd9 }));
  clockFace.position.set(wide ? 3.9 : 4.6, wide ? 4.25 : 3.1, -2.92);
  scene.add(clockFace);
  var hand = box(0.04, 0.32, 0.02, 0x111111, clockFace.position.x, clockFace.position.y + 0.12, -2.9);
  hand.rotation.z = -0.6;
  scene.add(hand);

  PROPS[place.kind](scene);

  [-3, 0, 3].forEach(function (x) {                                     // ceiling lamps
    var lamp = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.08, 0.4), new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0xfff4d6, emissiveIntensity: 1.2 }));
    lamp.position.set(x, 5.6, 0.4);
    scene.add(lamp);
  });

  if (FRONTS[set.front]) { FRONTS[set.front](scene); }
}

// Where each person stands or sits: x across the room, y (lower when seated), z towards the officer, and a small
// turn towards the officer.
function placePeople(kind, count) {
  var style = SETS[kind].people;
  var homes = [];
  for (var i = 0; i < count; i++) {
    var offset = i - (count - 1) / 2;
    if (style === "lines") {              // separate phone lines: spaced apart, side by side, well back
      homes.push({ x: offset * LINE_GAP, y: 0, z: -0.9, turn: -offset * 0.05 });
    } else if (style === "seated") {      // on chairs behind the table (far enough apart for their name tags)
      homes.push({ x: offset * 2.0, y: -SEAT_DROP, z: 0.15, turn: -offset * 0.1 });
    } else {                              // standing at the counter
      homes.push({ x: offset * 1.75, y: 0, z: 0.6 - Math.abs(offset) * 0.35, turn: -offset * 0.12 });
    }
  }
  return homes;
}

// The furniture that goes with the people: chairs and the table they sit at, or each caller's phone line
// (returned in the order of the people; [] for other sets).
function furnish(scene, kind, homes) {
  var set = SETS[kind];
  if (set.people === "seated" && homes.length) {
    var xs = homes.map(function (h) { return h.x; });
    var left = Math.min.apply(null, xs);
    var right = Math.max.apply(null, xs);
    var near = homes[0].z + 0.34;                                       // the table's edge on the people's side
    scene.add(table(Math.max(3.0, right - left + 1.9), set.table, (left + right) / 2, near + set.table / 2, set.panel));
    homes.forEach(function (h) { scene.add(chair(h.x, h.z - 0.05, h.turn)); });
  }
  if (set.people !== "lines") { return []; }
  return homes.map(function (h, n) {
    var line = phoneLine(n + 1, h);
    scene.add(line.group);
    return line;
  });
}

// One character, made of simple shapes. Returns the parts we animate.
function makePerson(npc, index, skinTone) {
  var group = new THREE.Group();
  group.name = "npc-" + npc.id;
  var female = npc.gender === "female";
  var clothes = new THREE.MeshStandardMaterial({ color: CLOTHES[npc.id] || 0x777777, roughness: 0.8, emissive: 0x000000 });
  var pants = new THREE.MeshStandardMaterial({ color: 0x262a30, roughness: 0.9 });
  var skin = new THREE.MeshStandardMaterial({ color: skinTone, roughness: 0.7 });
  var hair = new THREE.MeshStandardMaterial({ color: (npc.age || 30) > 55 ? 0xbdbdbd : 0x2a1d14, roughness: 1 });

  var legGeo = new THREE.CapsuleGeometry(0.11, 0.72, 4, 8);
  [-0.13, 0.13].forEach(function (x) {
    var leg = new THREE.Mesh(legGeo, pants);
    leg.position.set(x, 0.47, 0);
    leg.castShadow = true;
    group.add(leg);
  });
  if (female) {                                   // a skirt/long coat shape as a visual cue
    var skirt = new THREE.Mesh(new THREE.CylinderGeometry(0.26, 0.38, 0.5, 16), clothes);
    skirt.position.y = 0.98;
    skirt.castShadow = true;
    group.add(skirt);
  }
  var torso = new THREE.Mesh(new THREE.CapsuleGeometry(female ? 0.26 : 0.31, 0.62, 6, 12), clothes);
  torso.position.y = 1.34;
  torso.scale.set(1, 1, 0.72);
  torso.castShadow = true;
  group.add(torso);

  function arm(side) {
    var pivot = new THREE.Group();
    pivot.position.set(side * (female ? 0.33 : 0.39), 1.7, 0);
    var upper = new THREE.Mesh(new THREE.CapsuleGeometry(0.075, 0.56, 4, 8), clothes);
    upper.position.y = -0.36;
    upper.castShadow = true;
    pivot.add(upper);
    var handMesh = new THREE.Mesh(new THREE.SphereGeometry(0.078, 10, 10), skin);
    handMesh.position.y = -0.72;
    pivot.add(handMesh);
    group.add(pivot);
    return pivot;
  }
  var armL = arm(-1);
  var armR = arm(1);

  var neck = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.09, 0.16, 10), skin);
  neck.position.y = 1.86;
  group.add(neck);
  var head = new THREE.Group();
  head.position.y = 2.06;
  group.add(head);
  var skull = new THREE.Mesh(new THREE.SphereGeometry(0.22, 20, 16), skin);
  skull.castShadow = true;
  head.add(skull);
  var cap = new THREE.Mesh(new THREE.SphereGeometry(0.235, 20, 12, 0, Math.PI * 2, 0, Math.PI / 2.1), hair);
  cap.position.y = 0.02;
  head.add(cap);
  if (female) {                                   // longer hair at the back
    var longHair = new THREE.Mesh(new THREE.CapsuleGeometry(0.17, 0.3, 4, 10), hair);
    longHair.position.set(0, -0.12, -0.12);
    head.add(longHair);
  }
  var eyeMat = new THREE.MeshBasicMaterial({ color: 0x111111 });
  [-0.075, 0.075].forEach(function (x) {
    var eye = new THREE.Mesh(new THREE.SphereGeometry(0.025, 8, 8), eyeMat);
    eye.position.set(x, 0.03, 0.2);
    head.add(eye);
  });
  var mouth = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.018, 0.02), new THREE.MeshBasicMaterial({ color: 0x5a1f1f }));
  mouth.position.set(0, -0.08, 0.205);
  head.add(mouth);

  return { group: group, torso: torso, head: head, mouth: mouth, armL: armL, armR: armR, clothes: clothes,
           emotion: "calm", talkUntil: 0, phase: index * 1.7 };
}

function clamp(value, low, high) {          // when high < low, low wins (keeps the top/left edge visible)
  return Math.max(low, Math.min(high, value));
}

var EDGE = 6;    // pixels kept free between a name tag or bubble and the stage edge, the HUD or the event banner
var POINTER = 8; // size of the pointer under a speech bubble (pixels)

// The camera is the officer's eyes, over the desk. On a narrow (portrait) stage it steps back, and when that
// is not enough it widens its view, so everyone at the desk stays in the picture; wide stages keep the
// original framing.
var FOV = 48;               // degrees (vertical) on a wide stage
var MAX_FOV = 70;
var CAMERA_Z = 6.6;         // distance on a wide stage
var MAX_CAMERA_Z = 8.8;     // the floor ends at z = 7: further back the room's edge would show

export function createStage(container, overlay, npcs, options) {
  var where = stageOptions(container, options);
  var place = stageSet(where);
  // The stage's real size in CSS pixels: the canvas and the overlay (name tags, bubbles) cover it exactly.
  function stageSize() {
    return { w: container.clientWidth || 320, h: container.clientHeight || 240 };
  }
  var width = stageSize().w;
  var height = stageSize().h;
  var renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height);
  renderer.shadowMap.enabled = true;
  renderer.domElement.className = "sim-canvas";
  container.insertBefore(renderer.domElement, container.firstChild);

  var scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0e130d);
  scene.fog = new THREE.Fog(0x0e130d, 14, 30);

  var camera = new THREE.PerspectiveCamera(FOV, width / height, 0.1, 100);
  var cameraHome = new THREE.Vector3(0, 2.15, CAMERA_Z);
  var lookTarget = new THREE.Vector3(0, 1.5, 0);
  camera.position.copy(cameraHome);
  camera.lookAt(lookTarget);

  var hemi = new THREE.HemisphereLight(0xe8efe0, 0x20261a, 1.15);
  scene.add(hemi);
  var sun = new THREE.DirectionalLight(0xfff4e0, 1.6);
  sun.position.set(3, 7, 5);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  scene.add(sun);
  var fill = new THREE.PointLight(0x9fb8ff, 0.7, 20);
  fill.position.set(-4, 3, 3);
  scene.add(fill);
  var alarm = new THREE.PointLight(0xff2a2a, 0, 16);
  alarm.position.set(0, 3.6, 0.6);
  scene.add(alarm);

  buildRoom(scene, place);
  var homes = placePeople(place.kind, npcs.length);
  var lines = furnish(scene, place.kind, homes);          // the callers' phone lines (control room), or []
  var spoken = spokenIn(where.history);

  var people = {};
  var tones = skinTones(npcs);
  npcs.forEach(function (npc, i) {
    var person = makePerson(npc, i, tones[i]);
    person.id = npc.id;
    person.home = new THREE.Vector3(homes[i].x, homes[i].y, homes[i].z);
    person.group.position.copy(person.home);
    person.group.rotation.y = homes[i].turn;            // turn slightly towards the officer
    if (lines[i]) {
      person.line = lines[i];
      person.head.add(handset());
    }
    // A caller whose call comes in later (enters_at, a turn with a "new_call" event) is not there until their
    // first line - unless the stored game shows they have spoken already (the page was opened again).
    person.onLine = !(Number(npc.enters_at) > 0) || Object.prototype.hasOwnProperty.call(spoken, npc.id);
    person.group.visible = person.onLine;
    scene.add(person.group);

    // The script places the name tag and the bubble by their top-left corner (see placeLabels), so the
    // stylesheet's centring offsets are switched off here; long words wrap instead of leaving the bubble.
    var tag = document.createElement("div");
    tag.className = "npc-tag npc-" + npc.id.toLowerCase() + (person.onLine ? "" : " hidden");
    tag.textContent = npc.id + " · " + npc.first_name;
    tag.style.marginLeft = "0px";
    var bubble = document.createElement("div");
    bubble.className = "npc-bubble hidden";
    bubble.style.marginLeft = "0px";
    bubble.style.translate = "none";
    bubble.style.overflowWrap = "break-word";
    // The bubble's pointer is drawn here, not by the stylesheet (its tail sits at the middle of the bubble): a
    // bubble kept inside the stage is often not centred on its speaker, and on a phone the middle of an outer
    // speaker's bubble is nearer the next person's head. The bubble clips the stylesheet's tail (fitBubble).
    var pointer = document.createElement("div");
    pointer.className = "npc-pointer";
    pointer.style.position = "absolute";
    pointer.style.left = "0px";
    pointer.style.top = "0px";
    pointer.style.width = "0px";
    pointer.style.height = "0px";
    pointer.style.borderStyle = "solid";
    pointer.style.borderWidth = POINTER + "px " + POINTER + "px 0";
    pointer.style.zIndex = "2";
    pointer.style.display = "none";
    overlay.appendChild(tag);
    overlay.appendChild(bubble);
    overlay.appendChild(pointer);
    person.tag = tag;
    person.bubble = bubble;
    person.pointer = pointer;
    person.pointerShown = false;
    person.x = 0;              // where the head is on screen (overlay pixels), updated every frame
    person.y = 0;
    if (person.line) { person.line.label.color.setHex(person.onLine ? 0xffffff : 0x56626c); }
    people[npc.id] = person;
  });

  // A late caller's call comes in: they appear with their name tag, and their phone line lights up.
  function join(p) {
    p.onLine = true;
    p.group.visible = true;
    p.tag.classList.remove("hidden");
    p.tagW = p.tag.offsetWidth;
    p.tagH = p.tag.offsetHeight;
    if (p.line) { p.line.label.color.setHex(0xffffff); }
  }
  function onStage() {         // the people in the scene now (not the callers still to come)
    return Object.keys(people).map(function (id) { return people[id]; }).filter(function (p) { return p.onLine; });
  }

  // ---- name tags and speech bubbles: always inside the stage, below the HUD and clear of the event banner
  var hud = container.querySelector(".sim-hud");
  var banner = container.querySelector(".sim-event");
  var hudBottom = 0;           // overlay pixels; measured on start, on resize and before each bubble
  var bannerBox = null;        // where the event banner is while it shows (null while hidden)
  var bannerText = "";         // its text when measured (a second event can change it while it shows)

  function boxOf(element) {
    var box = element.getBoundingClientRect();
    var origin = overlay.getBoundingClientRect();
    return { left: box.left - origin.left, right: box.right - origin.left, bottom: box.bottom - origin.top };
  }
  function measureHud() {      // (a HUD taller than half the stage is not respected: the bubbles need the room)
    hudBottom = hud && hud.offsetHeight ? clamp(boxOf(hud).bottom, 0, height / 2) : 0;
  }
  function updateBanner() {    // true when the banner has just appeared, gone or changed its words
    var shown = !!banner && !banner.classList.contains("hidden");
    var text = shown ? banner.textContent : "";
    if (shown === !!bannerBox && text === bannerText) { return false; }
    bannerText = text;
    bannerBox = shown ? boxOf(banner) : null;
    return true;
  }
  // A bubble's size for its text: the stylesheet's width (never wider than the stage); the whole stage width
  // when a long line would not fit between the HUD and the bottom; as a last resort cut at the bottom (every
  // line is also in the transcript).
  function fitBubble(p) {
    var b = p.bubble;
    var room = Math.max(40, height - EDGE - Math.max(hudBottom, bannerBox ? bannerBox.bottom : 0) - POINTER - EDGE);
    var full = Math.max(60, width - 2 * EDGE);
    b.style.width = "";
    b.style.maxWidth = full + "px";
    b.style.maxHeight = "";
    b.style.overflow = "hidden";             // clips the stylesheet's tail (our pointer replaces it), never the text
    if (b.offsetHeight > room) { b.style.width = full + "px"; }
    if (b.offsetHeight > room) { b.style.maxHeight = room + "px"; }
    p.bubbleW = b.offsetWidth;
    p.bubbleH = b.offsetHeight;
    p.pointer.style.borderColor = getComputedStyle(b).backgroundColor + " transparent transparent";
  }
  function refitBubbles() {
    Object.keys(people).forEach(function (id) {
      if (!people[id].bubble.classList.contains("hidden")) { fitBubble(people[id]); }
    });
  }
  function measureLabels() {
    measureHud();
    bannerBox = null;
    updateBanner();
    Object.keys(people).forEach(function (id) {
      people[id].tagW = people[id].tag.offsetWidth;
      people[id].tagH = people[id].tag.offsetHeight;
    });
    refitBubbles();
  }
  function placeBubble(p) {
    var left = clamp(p.x - p.bubbleW / 2, EDGE, width - EDGE - p.bubbleW);
    var top = hudBottom + EDGE;
    if (bannerBox && left < bannerBox.right && bannerBox.left < left + p.bubbleW) {
      top = Math.max(top, bannerBox.bottom + EDGE);
    }
    var y = clamp(p.y - 14 - p.bubbleH, top, height - EDGE - POINTER - p.bubbleH);   // above the head when it fits
    p.bubble.style.transform = "translate(" + Math.round(left) + "px," + Math.round(y) + "px)";
    // the pointer under the bubble, towards the speaker's head (clear of the bubble's rounded corners)
    var tip = clamp(p.x, left + 2 * POINTER, left + p.bubbleW - 2 * POINTER);
    p.pointer.style.transform = "translate(" + Math.round(tip - POINTER) + "px," + Math.round(y + p.bubbleH) + "px)";
    showPointer(p, true);
  }
  function showPointer(p, shown) {
    if (p.pointerShown !== shown) {
      p.pointerShown = shown;
      p.pointer.style.display = shown ? "block" : "none";
    }
  }
  function placeLabels() {
    if (updateBanner()) { refitBubbles(); }
    var placed = [];
    onStage()
      .sort(function (a, b) { return a.x - b.x; })
      .forEach(function (p) {
        var left = clamp(p.x - p.tagW / 2, EDGE, width - EDGE - p.tagW);
        var top = clamp(p.y, hudBottom + EDGE, height - EDGE - p.tagH);
        var moved = true;
        while (moved) {                    // never over a neighbour's tag (a narrow stage, a fight): a row lower
          moved = false;
          placed.forEach(function (q) {
            if (left < q.left + q.w && q.left < left + p.tagW && top < q.top + q.h + 2 && q.top < top + p.tagH + 2) {
              top = q.top + q.h + 2;
              moved = true;
            }
          });
        }
        placed.push({ left: left, top: top, w: p.tagW, h: p.tagH });
        p.tag.style.transform = "translate(" + Math.round(left) + "px," + Math.round(top) + "px)";
        if (!p.bubble.classList.contains("hidden")) { placeBubble(p); } else { showPointer(p, false); }
      });
  }
  measureLabels();

  // Everyone's shoulders (and arms raised towards the officer) must be inside the view.
  function frameCamera() {
    var aspect = width / height;
    var slope = Math.tan(FOV * Math.PI / 360) * aspect;        // half the visible width per unit of distance
    var reach = Object.keys(people).map(function (id) {
      var home = people[id].home;
      return { x: Math.abs(home.x) + 0.55, z: home.z + 0.8 };
    });
    var z = CAMERA_Z;
    var fov = FOV;
    reach.forEach(function (r) { z = Math.max(z, r.z + r.x / slope); });
    if (z > MAX_CAMERA_Z) {
      z = MAX_CAMERA_Z;
      var need = 0;
      reach.forEach(function (r) { need = Math.max(need, r.x / (z - r.z)); });
      fov = Math.min(MAX_FOV, 2 * Math.atan(need / aspect) * 180 / Math.PI);
    }
    cameraHome.z = z;
    camera.position.copy(cameraHome);
    camera.lookAt(lookTarget);
    camera.fov = fov;
    camera.aspect = aspect;
    camera.updateProjectionMatrix();
  }
  frameCamera();

  var timer = new THREE.Timer();                 // the animation time (seconds since the stage was made)
  // The time now, for a line or an event: getElapsed() alone is the time of the last frame, and no frames run in
  // a hidden tab, so a line that arrives there would start (and end) in the past - no talking when you come back
  // (the old Clock's getElapsedTime() read the time itself). Updating here is safe: the elapsed time is real time.
  function timeNow() { return timer.update().getElapsed(); }
  // Only people standing together at a counter can lunge at each other in a fight: callers on separate phone
  // lines are in different places, and people seated at a table stay in their chairs (angry, with the alarm).
  var apart = SETS[place.kind].people !== "line";
  var calmColor = new THREE.Color(0xe8efe0);
  var hotColor = new THREE.Color(0xffb0a0);
  var wantedColor = calmColor.clone();
  var headPos = new THREE.Vector3();
  var goal = new THREE.Vector3();
  var shakeUntil = 0;
  var alarmUntil = 0;
  var fight = null;
  var frame = 0;

  // prefers-reduced-motion: no camera shake, no blinking alarm (a steady red glow), no lunging fighters and no
  // shaking or fidgeting arms. Followed live: the setting can change while the page is open.
  var motionQuery = typeof window.matchMedia === "function" ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
  var reduceMotion = !!(motionQuery && motionQuery.matches);
  function onMotionSetting(event) { reduceMotion = !!event.matches; }
  if (motionQuery && motionQuery.addEventListener) {
    motionQuery.addEventListener("change", onMotionSetting);
  } else if (motionQuery && motionQuery.addListener) {      // older Safari
    motionQuery.addListener(onMotionSetting);
  }

  function animate() {
    frame = requestAnimationFrame(animate);
    timer.update();
    var t = timer.getElapsed();
    Object.keys(people).forEach(function (id) {
      var p = people[id];
      var talking = t < p.talkUntil;
      p.torso.scale.y = 1 + Math.sin(t * 1.6 + p.phase) * 0.012;              // breathing
      p.head.rotation.y = Math.sin(t * 0.5 + p.phase) * 0.15;
      p.head.rotation.x = talking ? Math.sin(t * 9) * 0.06 : (p.emotion === "crying" || p.emotion === "scared" ? 0.25 : 0);
      p.mouth.scale.y = talking ? 1 + Math.abs(Math.sin(t * 14)) * 3 : 1;

      var angry = p.emotion === "angry";
      var sway = reduceMotion ? 0 : 1;
      var rightTarget = angry ? -1.45 + Math.sin(t * 8) * 0.35 * sway : (p.emotion === "upset" || p.emotion === "defensive" ? -0.45 : 0);
      var leftTarget = p.emotion === "nervous" ? -0.3 + Math.sin(t * 6) * 0.12 * sway : (p.emotion === "crying" || p.emotion === "scared" ? -0.9 : 0);
      goal.copy(p.home);
      if (fight && t < fight.until && fight.ids.indexOf(id) >= 0) {
        var other = people[fight.ids[0] === id ? fight.ids[1] : fight.ids[0]];
        if (other && !reduceMotion && !apart) { goal.lerp(other.home, 0.36); }      // the lunge
        rightTarget = -1.6;
        leftTarget = -1.5;
      }
      p.armR.rotation.x += (rightTarget - p.armR.rotation.x) * 0.12;
      p.armL.rotation.x += (leftTarget - p.armL.rotation.x) * 0.12;
      p.clothes.emissive.setHex(angry ? 0x3a0000 : 0x000000);
      p.group.position.lerp(goal, 0.06);
      if (p.line) { p.line.glow.emissiveIntensity = !p.onLine ? LINE_IDLE : (talking ? LINE_TALKING : LINE_ON); }

      // The HTML name tag and speech bubble follow the head (placed below, after everyone has moved).
      p.head.getWorldPosition(headPos);
      headPos.y += 0.42;
      headPos.project(camera);
      p.x = (headPos.x + 1) / 2 * width;
      p.y = (1 - headPos.y) / 2 * height;
    });
    placeLabels();

    camera.position.copy(cameraHome);
    if (t < shakeUntil && !reduceMotion) {
      camera.position.x += (Math.random() - 0.5) * 0.09;
      camera.position.y += (Math.random() - 0.5) * 0.06;
    }
    camera.lookAt(lookTarget);
    alarm.intensity = t < alarmUntil ? (reduceMotion ? 2.5 : (Math.sin(t * 12) > 0 ? 7 : 0.5)) : 0;
    hemi.color.lerp(wantedColor, 0.02);
    renderer.render(scene, camera);
  }
  animate();

  function resize() {
    width = stageSize().w;
    height = stageSize().h;
    renderer.setSize(width, height);
    frameCamera();
    measureLabels();
  }
  var observer = typeof ResizeObserver === "function" ? new ResizeObserver(resize) : null;
  if (observer) { observer.observe(container); } else { window.addEventListener("resize", resize); }

  return {
    say: function (id, text, emotion, action, ms) {
      var p = people[id];
      if (!p) { return; }
      if (!p.onLine) { join(p); }
      var now = timeNow();
      // Only the person speaking now shows a bubble (bubbles of neighbours would overlap).
      Object.keys(people).forEach(function (other) {
        if (other !== id) { people[other].bubble.classList.add("hidden"); }
      });
      p.emotion = emotion || "calm";
      p.talkUntil = now + (ms || 2500) / 1000;
      p.bubble.textContent = "";
      if (action) {
        var act = document.createElement("em");
        act.textContent = action;
        p.bubble.appendChild(act);
      }
      p.bubble.appendChild(document.createTextNode(text));
      p.bubble.classList.remove("hidden");
      measureHud();
      updateBanner();
      fitBubble(p);
      placeLabels();
      clearTimeout(p.hideTimer);
      p.hideTimer = setTimeout(function () { p.bubble.classList.add("hidden"); }, (ms || 2500) + 900);
    },
    setEmotion: function (id, emotion) {
      if (people[id]) { people[id].emotion = emotion; }
    },
    setTension: function (value) {
      var level = Math.max(0, Math.min(100, value || 0)) / 100;
      wantedColor.copy(calmColor).lerp(hotColor, level * level);
    },
    event: function (name, ids) {
      var now = timeNow();
      if (name === "fight") {               // two people in the scene (never a caller who is not there yet)
        var pair = (ids || []).filter(function (id) { return people[id] && people[id].onLine; }).slice(0, 2);
        if (pair.length < 2) { pair = onStage().slice(0, 2).map(function (p) { return p.id; }); }
        fight = { ids: pair, until: now + 4.5 };
        shakeUntil = now + 1.8;
        alarmUntil = now + 6;
        pair.forEach(function (id) { people[id].emotion = "angry"; });
      } else if (name === "threat" || name === "walkout") {
        alarmUntil = now + 2;
      }
    },
    dispose: function () {
      cancelAnimationFrame(frame);
      timer.dispose();
      if (observer) { observer.disconnect(); } else { window.removeEventListener("resize", resize); }
      if (motionQuery && motionQuery.removeEventListener) {
        motionQuery.removeEventListener("change", onMotionSetting);
      } else if (motionQuery && motionQuery.removeListener) {
        motionQuery.removeListener(onMotionSetting);
      }
      renderer.dispose();
    }
  };
}
