/*
  Voice tools for the simulations (an ES module, loaded by training.js).

  - VoiceInput: the microphone. While you speak it measures, INSIDE the
    browser, how loud you are and how much your pitch jumps around (Web Audio).
    Where the browser supports it, it also turns your speech into text.
    It always lets go of the microphone and the speech recogniser: on stop()
    (safe at any time, also before the microphone is ready, and more than once),
    on errors, when the microphone goes away and when the page is hidden.
  - MicButton: the "Hold to talk" button for every way of pressing it (mouse,
    finger, keyboard, screen reader, switch access, voice control), with
    aria-pressed, and the reason on the button when the microphone cannot be used.
  - Speaker: reads the characters' lines aloud, a different voice of the right
    gender per character, and keeps every line up for its reading time (also
    when the browser has no voices). Stage directions ("(whispering)") are
    not said; a whispering character speaks quietly.
  - estimateEmotion(): calm / tense / angry, using the same rules as the server
    (app/games/scoring.py classify_emotion) - only for the live label; the
    server decides.

  For Python readers: `export class VoiceInput { ... }` is like a Python class
  other modules can import; `async start()` works like `async def start(self)`.
*/

var SILENCE_DB = -50;        // quieter than this = not speaking
var SAMPLE_MS = 50;          // measure 20 times per second
var LAST_WORDS_MS = 500;     // after stop(), the speech recogniser may still deliver the last words this long

function toDb(rms) {
  return rms > 0 ? 20 * Math.log10(rms) : -100;
}

function mean(values) {
  if (!values.length) { return null; }
  var sum = 0;
  for (var i = 0; i < values.length; i++) { sum += values[i]; }
  return sum / values.length;
}

function spread(values) {               // standard deviation
  if (values.length < 2) { return null; }
  var m = mean(values);
  var sum = 0;
  for (var i = 0; i < values.length; i++) { sum += (values[i] - m) * (values[i] - m); }
  return Math.sqrt(sum / values.length);
}

// Pitch of a short sound frame by autocorrelation: find how often the wave repeats itself.
function detectPitch(buffer, sampleRate) {
  var size = buffer.length;
  var minLag = Math.floor(sampleRate / 400);   // highest pitch we look for: 400 Hz
  var maxLag = Math.min(Math.floor(sampleRate / 70), size - 1);   // lowest: 70 Hz
  var bestLag = -1;
  var best = 0;
  for (var lag = minLag; lag <= maxLag; lag += 2) {
    var sum = 0;
    for (var j = 0; j < size - lag; j += 2) { sum += buffer[j] * buffer[j + lag]; }
    if (sum > best) { best = sum; bestLag = lag; }
  }
  return bestLag > 0 ? sampleRate / bestLag : null;
}

/* ---------------------------------------------------------------- tone */
/*
  The words' part of the tone follows the server's rules (app/games/scoring.py classify_emotion(): INSULTS and
  _PUT_DOWN read with _hits()'s context rules, SHOUTY), so the live label says what the server will say:
  - an insult counts only when it is aimed at the listener and not turned around: "You are not stupid", "Nobody
    here thinks you are a fool", "they fool careful people every day" and "this stupid app took your money" are
    calm; "You stupid fool, shut up!" and "You are an idiot." are not;
  - a put-down of a whole group counts only as a generalisation ("You people always lie", "I know your kind" - not
    "your kind of account" or "thank you for your kind words");
  - "or else" is no insult ("Call the bank now, or else the money may be moved again").
  The patterns are scoring.py's, line for line (tests/test_fix2_play-voice_tone.py checks that they stay the
  same). None of them uses a lookbehind: older Safari cannot read one, and the whole module would fail to load.
*/

// A long pattern written over several lines: the line breaks and the indentation after them are not part of it.
function joined(source) { return source.replace(/\n\s*/g, ""); }

// A pattern this browser may not know (Unicode properties): null instead of an error.
function optionalRegex(source, flags) {
  try { return new RegExp(source, flags); } catch (err) { return null; }
}

var YOU_ARE = String.raw`(?:you(?:'re|’re|re|\s+are|\s+were))`;
var INSULTS = new RegExp(joined(String.raw`
  \bshut\s+(?:up|your\s+mouth)\b|\bget\s+lost\b|\b(?:idiots?|morons?|imbeciles?|buffoons?|nincompoops?)\b
  |\b(?:you|${YOU_ARE}|such\s+an?|what\s+an?|are\s+you\s+an?)\s+(?:(?:stupid|silly|useless|pathetic|lazy|
  dirty|little|bloody|damn|old|big)\s+)*(?:fools?|clowns?|donkeys?|thugs?|losers?|rascals?|scum|animals?|
  pigs?|dogs?)\b
  |\b(?:you|${YOU_ARE}|are\s+you|don'?t\s+be|stop\s+being|you\s+people\s+are|you\s+lot\s+are)\s+
  (?:so\s+|completely\s+|totally\s+|absolutely\s+|bloody\s+)?(?:stupid|useless|pathetic|dumb)\b
  |\b(?:stop|enough\s+of|cut|cut\s+out|don'?t\s+talk|do\s+not\s+talk|stop\s+talking|quit)\s+
  (?:this\s+|that\s+|your\s+|the\s+)?(?:nonsense|rubbish|drama|crap)\b
  |\b(?:that'?s|that\s+is|this\s+is|what|utter|complete|total|absolute)\s+(?:absolute\s+|complete\s+|
  total\s+|utter\s+)?(?:nonsense|rubbish|crap)\b
  (?!\s+(?:to\s+(?:say|think|claim|believe|suggest|assume)|that\b))
  |(?:^|\s)(?:nonsense|rubbish)\s*!|\bare\s+you\s+(?:deaf|crazy|insane|out\s+of\s+your\s+mind)\b
  |\b(?:you|a|such\s+an?|what\s+an?|bloody|stupid|silly|old|little)\s+
  fools?\b|\bdamn\s+you\b`), "gi");

// Putting down a whole group: "you people always lie", "these workers cannot be trusted", "your kind".
var PEOPLE = String.raw`(?:you|these|those|such|all these|all those)\s+(?:people|lot|types?|kind of people)`;
var SOCIAL = joined(String.raw`
  (?:(?:you|these|those|such|all these|all those|all|most)\s+)?(?:(?:domestic|migrant|foreign|
  daily[- ]wage|casual|house|factory|construction)\s+)?(?:workers|migrants|immigrants|foreigners|
  outsiders|servants|maids|labou?rers|villagers|tribals|slum[- ](?:people|dwellers)|women|men|girls|
  boys|ladies|teenagers|youngsters|youths)
  |people (?:like you|like them|from (?:that|your|their|those|this) (?:area|place|village|slum|colony|
  community|caste|religion|country|side|state))`);
var STRONG = joined(String.raw`
  (?:always|usually|all|never)\s+(?:lie|lies|steal|steals|cheat|cheats|exaggerate|exaggerates|
  overreact|overreacts|cause trouble|causes trouble|make trouble|create trouble|make (?:things|stories|
  it) up|cry wolf|fight|fights|drink|drinks|beg|begs|complain|complains|tell lies|tells lies)
  |never\s+(?:tell|tells)\s+the\s+truth|never\s+(?:work|works|pay|pays|listen|listens|learn|learns)
  |(?:can'?t|cannot|can never|are not to|should not|shouldn'?t)\s+be\s+(?:trusted|believed)
  |are\s+(?:all|always)\s+(?:thieves|liars|criminals|crooks|cheats|lazy|dirty|the same|alike|like that)
  |are\s+(?:alike|like that|all the same|animals|untrustworthy|never to be trusted)`);
var TRAIT = String.raw`are\s+(?:just\s+|basically\s+)?(?:thieves|liars|lazy|dirty|troublemakers|trouble)`;
var GENERALISATION = joined(String.raw`
  \b(?:${PEOPLE})\b(?:\s+[\w'’-]+){0,3}?\s+(?:${STRONG})\b
  |\b(?:${SOCIAL})\b(?:\s+[\w'’-]+){0,3}?\s+(?:${STRONG}|${TRAIT})\b`);
var YOUR_KIND = joined(String.raw`
  \b(?:your|their)\s+kind\b(?!\s+(?:words?|help|offer|co-?operation|patience|attention|support|
  assistance|consideration|gesture|reply|response|message|note|letter|regards|permission|
  understanding|hospitality|thoughts?|act|deed|heart|nature|information|feedback|invitation|
  of\b(?!\s+(?:people|persons?|folks?|men|women|man|woman|lot|crowd)\b)))`);
var PUT_DOWN = new RegExp(GENERALISATION + "|" + YOUR_KIND, "gi");

// Raised-voice phrases - but not urgency about help being sent ("Officers are coming right now").
var SHOUTY = new RegExp(String.raw`\b(right now|immediately|i said|listen to me|do as i say)\b`, "gi");
var HELP_SENT = new RegExp(joined(String.raw`
  \b(?:(?:officers?|police|help|a\s+unit|units|an?\s+ambulance|a\s+(?:patrol|car|team|doctor)|
  someone|backup)\s+(?:is\s+|are\s+|will\s+be\s+|'s\s+|’s\s+|'re\s+|’re\s+)?
  (?:coming|on\s+(?:its|
  their|the|his|her)\s+way|arriving|being\s+sent|sent|there)|(?:i\s+am|i'm|i’m|we\s+are|we're|
  we’re|i\s+will|i'll|i’ll|we\s+will|we'll|we’ll)\s+(?:sending|dispatching|calling|send|
  dispatch|call)\s+(?:help|officers|the\s+police|police|a\s+unit|an\s+ambulance|a\s+car|
  a\s+patrol|someone|backup))\b`), "i");

// What turns a match around, in the same clause before it: a negation or rejection followed by a verb of saying
// ("please do NOT SAY ..."), a negation right before it ("you're NOT an idiot"), a frame ("remarks LIKE ..."), quote
// marks; for a put-down also someone else's words ("YOU SAID these workers ..."), a rejection right after it ("...
// IS A MYTH"), or a claim asked back and rejected ("These workers can't be trusted? That is wrong.").
var NEGATION = joined(String.raw`
  (?:not|never|nobody|no\s+one|no-one|none|neither|nor|cannot|without|\w+n['’]t|dont|doesnt|didnt|
  isnt|arent|wasnt|werent|wont|cant|couldnt|shouldnt|wouldnt|mustnt|havent|hasnt|hadnt|aint)`);
var REJECT = joined(String.raw`
  (?:stop|refuse|avoid|wrong|unfair|untrue|false|myths?|stereotypes?|prejudiced?|prejudice|bias(?:ed)?|
  offensive|unacceptable|discriminat\w*|ignorant|nonsense|rubbish)`);
var SAYING = joined(String.raw`
  (?:say|says|saying|said|call|calls|calling|called|think|thinks|thinking|thought|feel|feels|feeling|felt|
  assume|assumes|assuming|assumed|believe|believes|believing|accept|accepts|accepting|tolerate|tolerates|
  allow|allows|
  ask|asks|asking|asked|suggest|suggests|suggesting|suggested|claim|claims|claiming|imply|implies|
  implying|mean|means|meaning|meant|use|uses|using|repeat|repeats|repeating|tell|tells|telling|told|
  pretend|label|labelling|labeling|blame|blames|blaming|accuse|accuses|accusing|accused|judge|judging|
  hear|hearing|treat|treating|insult|insulting|know|knows|sure|decided|deciding|send|sends|sending|sent)`);
var NEG_OR_REJECT = new RegExp(String.raw`\b(?:${NEGATION}|${REJECT})\b`, "gi");
var SAYING_WORD = new RegExp(String.raw`\b${SAYING}\b`, "gi");
var NEGATED_HERE = new RegExp(joined(String.raw`
  \b${NEGATION}\s+(?:(?:here|else)\s+)?(?:(?:that|an?|so|such\s+an?|all|every|really|at\s+all|of|
  of\s+(?:this|it|that|what\s+happened)\s+(?:is|was))\s+
  |(?:(?:will|would|should|must|can|could|shall|is|are|was|were|be|ever|going\s+to|gonna
  |going)\s+){0,3}
  (?:(?:try|tries|need|needs|have|has|had|want|wants|ought)\s+to\s+
  |(?:ask|asks|tell|tells|expect|expects|force|forces|make|makes|pressure|let|lets|
  advise)\s+
  (?:you|him|her|them|anyone|anybody|someone|somebody|either\s+of\s+you|any\s+of\s+you)\s+
  (?:to\s+)?)?)?(?:(?:just|simply|merely|even)\s+)?$`), "i");
var GERUND_START = new RegExp(joined(String.raw`
  ^\W*(?:(?:just|simply|merely|even)\s+)?(?:saying|calling|thinking|assuming|believing|
  claiming|suggesting|accepting|repeating)\s+(?:that\s+)?$`), "i");
var FRAME = new RegExp(joined(String.raw`
  \b(?:remarks?|comments?|words|phrases?|language|statements?|talk|jokes?|slurs?|ideas?|
  stereotypes?|myths?|prejudices?)\s+(?:like|such\s+as)\b
  |\b(?:the|a|this|that|any)\s+(?:myth|idea|notion|stereotype|excuse|claim|belief|assumption|
  prejudice|lie)\s+that\b
  |\bno\s+such\s+thing\s+as\b|\bas\s+if\b|\bso-called\b`), "i");
var REPORTING = new RegExp(joined(String.raw`
  \b(?:say|says|said|saying|claim|claims|claimed|claiming|suggest|suggests|suggested|
  suggesting|think|thinks|thought|thinking|believe|believes|believed|insist|insists|insisted|
  allege|alleges|alleged|feel|feels|felt|swear|swears|swore|complain|complains|complained|
  wrote|write|writes|mentioned|mentions|told\s+(?:me|us|the\s+police)|tell\s+(?:me|us)|
  tells\s+(?:me|us))\b`), "gi");
var SUBJECT_SKIP = ("have has had always really honestly just keep keeps kept also still do does did would will " +
                    "should could must may might can actually truly certainly definitely even often already " +
                    "am is are was were be been being now then").split(" ");
var OFFICER = "i i'm im i've ive i'd id we we're we've we'd let's lets me us".split(" ");
var ACCORDING = new RegExp(joined(String.raw`
  \baccording\s+to\b|\bin\s+(?:your|his|her|their)\s+(?:words|view|opinion|statement|account
  |version)\b`), "gi");
var REJECTED_LATER = new RegExp(joined(String.raw`
  [\s,'\"’”]*(?:is|are|was|were)\s+(?:no\s+excuse|not\s+an?\s+excuse|never\s+an?\s+excuse|
  a\s+myth|wrong|not\s+true|untrue|false|nonsense|rubbish|unacceptable|not\s+acceptable|
  a\s+stereotype|prejudice|prejudiced|outdated|a\s+lie)\b`), "iy");
// "These people always lie" about the scammers or fraudsters is not a remark about a social group.
var THESE_PEOPLE = new RegExp(String.raw`\W*(?:all\s+)?(?:these|those)\s+(?:people|lot|types?|kind\s+of\s+people)\b`,
                              "iy");
var OFFENDERS = new RegExp(joined(String.raw`
  \b(?:scam(?:mer)?s?|fraud(?:ster)?s?|criminals?|con\s*(?:men|man|artists?)|hackers?|gangs?|
  crooks?|cheats?|thieves|thief|callers?|traffickers?|smugglers?|robbers?|abusers?|offenders?|
  culprits?|attackers?|fake\s+(?:officers?|police|bank|callers?|agents?))\b`), "i");
var CLAUSE_BREAK = new RegExp(String.raw`[,;:()\[\]{}]|\s[-–—]+\s|--|\b(?:but|because|however|although)\b`, "gi");
var CONTRAST = new RegExp(String.raw`[;:]|\s[-–—]+\s|--|\b(?:but|because|however|although)\b`, "gi");
var OWN_QUESTION = new RegExp(joined(String.raw`
  \s*(?:why|what|how|who|whom|whose|when|where|which|did|do|does|didn't|don't|doesn't
  |are|is|was|were|have|has|can|could|would|will|should|shall|may)\b`), "iy");
var ECHO_END = new RegExp(String.raw`[^.!?\n]{0,60}?\?`, "y");
var AGREE_TAG = new RegExp(joined(String.raw`
  (?:,|\s)\s*(?:(?:is|are|do|does|did|was|were|could|would|should|have|has|had)n'?t|won'?t
  |can'?t|ain'?t)\s+(?:it|you|they|he|she|we|i|that|there|this)\s*$
  |,\s*(?:right|ok|okay|yes|no|yeah|correct)\s*$`), "i");
var REJECTED_NEXT = new RegExp(joined(String.raw`
  \s*[\"'’”)]*\s*(?:(?:that|this|it)(?:'s|’s|\s+is|\s+was)\s+(?:a\s+|simply\s+|just\s+
  |completely\s+|totally\s+|absolutely\s+)?(?:myth|wrong|not\s+true|untrue|false|nonsense
  |rubbish|a\s+stereotype|prejudice|unfair|unacceptable|not\s+acceptable|no\s+excuse)
  |not\s+true|wrong|nonsense|rubbish|of\s+course\s+not|no)\s*(?:[.!:;,]|$)`), "iy");
var CONTEXT_CHARS = 200;     // how far back (within the clause) a negation or "you said" can still govern a match
var QUOTE_MARKS = "\"“”«»„";
var APOSTROPHES = "'‘’";
var WORDS = /[\w'’-]+/g;

// The text as the server reads it (scoring._visible): hidden "tag" letters read as the letters they copy,
// invisible characters dropped, chat control tokens read as a space, compatibility forms folded, spaces collapsed.
var TAG_LETTER = /\uDB40([\uDC20-\uDC7E])/g;
var INVISIBLE = new RegExp("[\\u00ad\\u034f\\u061c\\u115f\\u1160\\u17b4\\u17b5\\u180b-\\u180f\\u200b-\\u200f" +
                           "\\u202a-\\u202e\\u2060-\\u206f\\u2800\\u3164\\ufe00-\\ufe0f\\ufeff\\uffa0\\ufff9-\\ufffb]" +
                           "|\\uDB40[\\uDC00-\\uDC7F\\uDD00-\\uDDEF]", "g");
// Bounded like the server's (\s{0,8}): two unbounded \s* around "/?" made a scan quadratic.
var CONTROL_TOKENS = new RegExp(joined(String.raw`
  <\s{0,8}/?\s{0,8}(start_of_turn|end_of_turn|start_of_image|end_of_image|bos|eos|pad)\s{0,8}>
  |<\|[a-z_]{2,30}\|>|\[/?INST\]|<<\s{0,8}/?SYS\s{0,8}>>`), "gi");
var FORMAT_CHAR = optionalRegex("\\p{Cf}", "gu");
var LETTER = optionalRegex("^\\p{L}$", "u");
var UPPER_LETTER = optionalRegex("^\\p{Lu}$", "u");
var LETTER_OR_DIGIT = optionalRegex("^[\\p{L}\\p{N}]$", "u");

function visibleText(text) {
  var value = String(text || "").replace(TAG_LETTER, function (all, low) {
    return String.fromCharCode(low.charCodeAt(0) - 0xDC00);
  });
  value = value.replace(INVISIBLE, "").replace(CONTROL_TOKENS, " ");
  if (FORMAT_CHAR) { value = value.replace(FORMAT_CHAR, ""); }
  try { value = value.normalize("NFKC"); } catch (err) { /* no normalize(): as it is */ }
  return value.replace(/\s+/g, " ").trim();
}

function sentencesOf(text) {
  return text.replace(/([.!?…])\s+/g, "$1\n").split(/\n+/)
    .map(function (s) { return s.trim(); }).filter(function (s) { return s; });
}

// Without Unicode properties: a letter with a capital form, or one of the main scripts without capitals (Hebrew,
// Arabic, the Indian scripts, Thai, Lao, kana, Chinese, Hangul).
var UNCASED_LETTER = /[א-תؠ-يऀ-෿ก-ะກ-ະぁ-ヿ㐀-鿿가-힣]/;
function isLetter(ch) {
  return LETTER ? LETTER.test(ch) : ch.toLowerCase() !== ch.toUpperCase() || UNCASED_LETTER.test(ch);
}
function isUpperLetter(ch) {
  return UPPER_LETTER ? UPPER_LETTER.test(ch) : ch !== ch.toLowerCase() && ch === ch.toUpperCase();
}
function isLetterOrDigit(ch) { return LETTER_OR_DIGIT ? LETTER_OR_DIGIT.test(ch) : /[0-9]/.test(ch) || isLetter(ch); }

// Python's pattern.search(text, pos) (a "g" pattern) and pattern.match(text, pos) (a "y" pattern).
function searchFrom(pattern, text, from) {
  pattern.lastIndex = from || 0;
  return pattern.exec(text);
}
function matchAt(pattern, text, at) {
  pattern.lastIndex = at;
  return pattern.exec(text);
}
function allMatches(pattern, text) {           // a "g" pattern
  var found = [];
  var match;
  pattern.lastIndex = 0;
  while ((match = pattern.exec(text))) {
    found.push(match);
    if (!match[0]) { pattern.lastIndex += 1; }
  }
  return found;
}

// Where the quote marks are: a match after an odd number of them is someone else's words. An apostrophe inside a
// word is not one ("it's", "workers' passports").
function quoteMarks(sentence) {
  var marks = [];
  for (var i = 0; i < sentence.length; i++) {
    var ch = sentence[i];
    if (QUOTE_MARKS.indexOf(ch) >= 0) {
      marks.push(i);
    } else if (APOSTROPHES.indexOf(ch) >= 0) {
      var before = i ? sentence[i - 1] : " ";
      var after = i + 1 < sentence.length ? sentence[i + 1] : " ";
      var inWord = isLetterOrDigit(before) &&
        (isLetterOrDigit(after) || (/\s/.test(after) && (before === "s" || before === "S")));     // "workers' cars"
      if (!inWord) { marks.push(i); }
    }
  }
  return marks;
}

function rejected(before) {                     // "please do NOT SAY ...", "WRONG TO SAY ..."
  var first = searchFrom(NEG_OR_REJECT, before, 0);
  return !!first && !!searchFrom(SAYING_WORD, before, first.index + first[0].length);
}

// Someone else's words, restated: "you said ...", "the guard says ...", "According to the owner, ..." - not the
// officer's own ("I keep saying ...") and not agreeing with them ("as you said ...").
function reported(before, head) {
  head = head || before;
  var according = allMatches(ACCORDING, head).pop();
  if (according && !searchFrom(CONTRAST, head, according.index + according[0].length)) { return true; }
  var verbs = allMatches(REPORTING, before);
  for (var i = 0; i < verbs.length; i++) {
    var at = verbs[i].index;
    var words = (before.slice(Math.max(0, at - 120), at).match(WORDS) || []).map(function (w) {
      return w.toLowerCase().replace(/’/g, "'");
    });
    while (words.length && SUBJECT_SKIP.indexOf(words[words.length - 1]) >= 0) { words.pop(); }
    if (!words.length || OFFICER.indexOf(words[words.length - 1]) >= 0) { continue; }
    var lead = words.slice(-3, -1);              // the words before the subject ("as you", "like the guard")
    if (lead.indexOf("as") >= 0 || lead.indexOf("like") >= 0) { continue; }
    return true;
  }
  return false;
}

function clauseAfter(sentence, end) {
  var mark = searchFrom(CLAUSE_BREAK, sentence, end);
  return sentence.slice(end, mark ? mark.index : sentence.length);
}

// A put-down the officer asks back and rejects in the next sentence: "These workers can't be trusted? That is wrong."
function askedBack(sentence, start, end, following) {
  if (!following || matchAt(OWN_QUESTION, sentence, start)) { return false; }
  var text = (sentence + " " + following).replace(/’/g, "'");
  var question = matchAt(ECHO_END, text, end);
  if (!question || AGREE_TAG.test(text.slice(end, end + question[0].length - 1))) { return false; }
  return !!matchAt(REJECTED_NEXT, text, end + question[0].length);
}

// `before` is the clause before the match at sentence[start:end]; kind "insult" or "bias" (a put-down).
function turnedAround(kind, sentence, start, end, before) {
  if (FRAME.test(before) || NEGATED_HERE.test(before)) { return true; }
  if (kind === "bias") {
    var head = sentence.slice(Math.max(0, start - CONTEXT_CHARS), start);
    if (reported(before, head) || matchAt(REJECTED_LATER, sentence, end)) { return true; }
    if (GERUND_START.test(before) && searchFrom(NEG_OR_REJECT, clauseAfter(sentence, end), 0)) { return true; }
  }
  return rejected(before);
}

// Does any match of `pattern` in the sentences count (scoring._hits)?
function counts(kind, sentences, pattern) {
  for (var index = 0; index < sentences.length; index++) {
    var sentence = sentences[index];
    var matches = allMatches(pattern, sentence);
    if (!matches.length) { continue; }
    var marks = quoteMarks(sentence);
    var breaks = allMatches(CLAUSE_BREAK, sentence).map(function (m) { return m.index + m[0].length; });
    var following = sentences[index + 1] || "";
    var previous = index ? sentences[index - 1] : "";
    for (var i = 0; i < matches.length; i++) {
      var start = matches[i].index;
      var end = start + matches[i][0].length;
      if (marks.filter(function (at) { return at < start; }).length % 2) { continue; }     // inside quote marks
      var cut = 0;
      breaks.forEach(function (at) { if (at <= start) { cut = at; } });                    // where the clause starts
      if (start - cut > CONTEXT_CHARS) {        // a very long clause: start at a word boundary near the match
        var space = sentence.indexOf(" ", start - CONTEXT_CHARS);
        cut = space >= 0 && space < start ? space + 1 : start - CONTEXT_CHARS;
      }
      if (turnedAround(kind, sentence, start, end, sentence.slice(cut, start))) { continue; }
      if (kind === "bias") {
        if (askedBack(sentence, start, end, following)) { continue; }
        var around = [sentence.slice(0, start), sentence.slice(end), previous, following];
        if (matchAt(THESE_PEOPLE, sentence.slice(0, end), start) &&
            around.some(function (text) { return OFFENDERS.test(text); })) { continue; }    // the scammers
      }
      return true;
    }
  }
  return false;
}

function raisedVoice(sentences) {               // "listen to me", "right now" - not "help is coming right now"
  return sentences.some(function (sentence) {
    return allMatches(SHOUTY, sentence).some(function (m) {
      var words = m[0].toLowerCase();
      return !((words === "right now" || words === "immediately") && HELP_SENT.test(sentence));
    });
  });
}

function capitals(text) {                       // SHOUTING IN CAPITALS
  var letters = Array.from(text).filter(isLetter);
  return letters.length >= 12 && letters.filter(isUpperLetter).length / letters.length > 0.6;
}

export function estimateEmotion(metrics, text) {
  var score = 0;
  metrics = metrics || {};
  if (metrics.rms_db != null) { score += metrics.rms_db > -14 ? 2 : (metrics.rms_db > -22 ? 1 : 0); }
  if (metrics.loud_var != null && metrics.loud_var > 9) { score += 1; }
  if (metrics.pitch_var != null) { score += metrics.pitch_var > 70 ? 1 : (metrics.pitch_var > 45 ? 0.5 : 0); }
  if (metrics.wpm != null && metrics.wpm > 200) { score += 0.5; }
  text = String(text || "");
  var sentences = sentencesOf(visibleText(text));
  if (counts("insult", sentences, INSULTS) || counts("bias", sentences, PUT_DOWN)) { score += 2; }
  var bangs = (text.match(/!/g) || []).length;
  score += bangs >= 2 ? 1 : (bangs === 1 ? 0.5 : 0);
  if (capitals(text)) { score += 2; }
  if (raisedVoice(sentences)) { score += 0.5; }
  return score >= 3 ? "angry" : (score >= 1.5 ? "tense" : "calm");
}

/* ------------------------------------------------------------ microphone */

// Every VoiceInput that holds the microphone or is waiting for it. When the page is hidden or closed they all
// stop, so the microphone never stays on behind the officer's back.
var liveInputs = [];

function stopTracks(stream) {
  if (!stream) { return; }
  try { stream.getTracks().forEach(function (track) { track.stop(); }); } catch (err) { /* already stopped */ }
}

function stopAllInputs() {
  liveInputs.slice().forEach(function (input) { input.endByItself(); });
}

if (typeof window !== "undefined" && window.addEventListener) {
  window.addEventListener("pagehide", stopAllInputs);
  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "hidden") { stopAllInputs(); }
  });
}

export class VoiceInput {
  static supported() {
    return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && (window.AudioContext || window.webkitAudioContext));
  }

  static speechToTextSupported() {
    return !!(window.SpeechRecognition || window.webkitSpeechRecognition);
  }

  // Stop every recording on the page at once (as when the page is hidden).
  static stopAll() { stopAllInputs(); }

  constructor(options) {
    options = options || {};
    this.onLevel = options.onLevel || function () {};   // called with the loudness in dB
    this.onText = options.onText || function () {};     // called with the words heard so far
    this.onEnd = options.onEnd || function () {};       // the recording ended by itself (page hidden, microphone gone)
    this.lang = options.lang || "en-US";
    this.state = "new";             // new -> starting -> recording -> stopped (one recording per VoiceInput)
    this.startedAt = 0;             // when the recording began (0: it never did)
    this.levels = [];
    this.pitches = [];
    this.voiced = 0;
    this.finalText = "";
    this.peak = -100;
    this.starting = null;
    this.stopping = null;
    this.lastWords = null;
  }

  /*
    Ask for the microphone and start measuring. Resolves once recording has started; rejects when the browser
    refuses (err.name "NotAllowedError": not allowed or blocked; "NotFoundError": no microphone).
    If stop() comes first - a quick tap, or the finger lifted to answer the permission prompt - the microphone is
    let go as soon as the browser hands it over, and the promise never resolves: whoever called stop() has already
    dealt with the end of the recording, so nobody shows a recording that is not there. (A refusal still rejects,
    so the page can say why.)
  */
  start() {
    if (this.starting) { return this.starting; }
    if (this.stopping) {                        // one recording per VoiceInput: this one has been stopped
      var over = new Error("This recording has already been stopped.");
      over.name = "InvalidStateError";
      return Promise.reject(over);
    }
    var self = this;
    this.state = "starting";
    liveInputs.push(this);
    this.starting = new Promise(function (resolve, reject) {
      var fail = function (err) { self.stop(true); reject(err); };
      var asked;
      try {
        asked = navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
      } catch (err) {
        fail(err);
        return;
      }
      asked.then(function (stream) {
        if (self.state !== "starting") { stopTracks(stream); return; }   // stopped while we waited: let go at once
        self.stream = stream;
        try { self.listen(stream); } catch (err) { fail(err); return; }
        self.state = "recording";
        self.startedAt = Date.now();
        resolve();
      }, fail);
    });
    return this.starting;
  }

  // Measure the sound and, where the browser can, turn the speech into text.
  listen(stream) {
    var self = this;
    var AudioCtx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AudioCtx();
    var source = this.ctx.createMediaStreamSource(stream);
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 2048;
    source.connect(this.analyser);
    this.buffer = new Float32Array(this.analyser.fftSize);
    this.timer = setInterval(function () { self.sample(); }, SAMPLE_MS);
    // A microphone that goes away by itself (unplugged, permission taken back) ends the recording.
    stream.getTracks().forEach(function (track) {
      track.addEventListener("ended", function () { self.endByItself(); });
    });

    var Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (Recognition) {
      this.recognition = new Recognition();
      this.recognition.lang = this.lang;
      this.recognition.continuous = true;
      this.recognition.interimResults = true;
      this.recognition.onresult = function (event) {
        var interim = "";
        for (var i = event.resultIndex; i < event.results.length; i++) {
          var piece = event.results[i][0].transcript;
          if (event.results[i].isFinal) { self.finalText += piece + " "; } else { interim += piece; }
        }
        self.onText((self.finalText + interim).trim());
      };
      this.recognition.onerror = function () { /* typing still works */ };
      this.recognition.onend = function () { if (self.lastWords) { self.lastWords(); } };   // after stop(): all words in
      try { this.recognition.start(); } catch (err) { this.dropRecognition(); }
    }
  }

  sample() {
    if (!this.analyser) { return; }
    this.analyser.getFloatTimeDomainData(this.buffer);
    var sum = 0;
    for (var i = 0; i < this.buffer.length; i++) { sum += this.buffer[i] * this.buffer[i]; }
    var db = toDb(Math.sqrt(sum / this.buffer.length));
    this.onLevel(db);
    if (db > SILENCE_DB) {
      this.levels.push(db);
      this.voiced += 1;
      if (db > this.peak) { this.peak = db; }
      var pitch = detectPitch(this.buffer, this.ctx.sampleRate);
      if (pitch) { this.pitches.push(pitch); }
    }
  }

  /*
    Stop recording and let go of the microphone and the speech recogniser. Safe to call at any time - also before
    start() has finished - and more than once: every call gets the same promise. It resolves with
    { transcript, metrics } once the recogniser has delivered its last words (at most LAST_WORDS_MS later);
    stop(true) does not wait for them.
  */
  stop(now) {
    if (now && this.lastWords) { this.lastWords(); }
    if (this.stopping) { return this.stopping; }
    var self = this;
    this.state = "stopped";
    var at = liveInputs.indexOf(this);
    if (at >= 0) { liveInputs.splice(at, 1); }
    clearInterval(this.timer);
    this.timer = null;
    this.analyser = null;
    stopTracks(this.stream);                    // the browser's "recording" light goes off now
    this.stream = null;
    if (this.ctx) {
      try {
        var closing = this.ctx.close();
        if (closing && closing.catch) { closing.catch(function () {}); }
      } catch (err) { /* already closed */ }
      this.ctx = null;
    }
    this.stopping = new Promise(function (resolve) {
      self.lastWords = function () {
        self.lastWords = null;
        self.dropRecognition();
        var text = self.finalText.trim();
        resolve({ transcript: text, metrics: self.metrics(text) });
      };
      if (self.recognition && !now) {
        try { self.recognition.stop(); } catch (err) { /* already stopped */ }
        setTimeout(function () { if (self.lastWords) { self.lastWords(); } }, LAST_WORDS_MS);
      } else {
        self.lastWords();
      }
    });
    return this.stopping;
  }

  // Detach and abort the speech recogniser: after this it can never type anything again.
  dropRecognition() {
    var recognition = this.recognition;
    if (!recognition) { return; }
    this.recognition = null;
    recognition.onresult = null;
    recognition.onerror = null;
    recognition.onend = null;
    try { recognition.abort(); } catch (err) { /* already stopped */ }
  }

  // The page was hidden or closed, or the microphone went away: stop at once and tell the owner (onEnd).
  endByItself() {
    if (this.state === "stopped") { return; }
    var self = this;
    this.onLevel(-100);
    this.stop(true).then(function (result) { self.onEnd(result); });
  }

  metrics(text) {
    var seconds = this.voiced * SAMPLE_MS / 1000;
    var words = text ? text.split(/\s+/).length : 0;
    var round = function (v) { return v == null ? null : Math.round(v * 100) / 100; };
    return {
      rms_db: round(mean(this.levels)), loud_var: round(spread(this.levels)),
      pitch_hz: round(mean(this.pitches)), pitch_var: round(spread(this.pitches)),
      speak_seconds: round(seconds), wpm: seconds > 1.5 && words ? round(words / (seconds / 60)) : null,
      peak_db: this.peak > -100 ? round(this.peak) : null
    };
  }
}

/* ----------------------------------------------------- microphone button */

var TAP_MS = 300;             // a pointer press shorter than this is a tap, not a hold
var PRESS_CLICK_MS = 1000;    // a click this soon after a pointer or key press belongs to that press
var WAIT_HINT_MS = 400;       // still no microphone after this long: the browser is probably asking

// [text on the button, description (tooltip, read out by screen readers)]
var MIC_TEXTS = {
  ready: ["Hold to talk", "Hold the button while you speak and release it to stop - or press Space or Enter to start and stop."],
  blocked: ["Microphone blocked", "The microphone is blocked for this site. Allow it in the browser's site settings " +
            "(on a computer, also in its privacy settings), then press again - or type instead."],
  insecure: ["Voice needs https", "Browsers only allow the microphone on a secure https:// address or on this " +
             "computer's own address (localhost). Please type instead."],
  unsupported: ["No microphone here", "This browser cannot record from the microphone. Please type instead."]
};

function permissionState() {
  try {
    return navigator.permissions.query({ name: "microphone" }).then(function (p) { return p.state; }, function () { return ""; });
  } catch (err) {
    return Promise.resolve("");
  }
}

/*
  MicButton: the play screen's "Hold to talk" button, for every way of pressing it.
    - mouse, finger or pen: hold to talk, release to stop. A quick tap records nothing and says how to hold;
      sliding the finger a little does not end the recording.
    - keyboard (Space or Enter), and screen readers, switch access or voice control (a click with no press
      before it): press once to start, once more to stop. A key held down does not toggle again and again.
  aria-pressed (and the "recording" style) is true only while the microphone really records. On a plain-http
  address, without microphone support, or when the site's microphone permission is blocked, the button's own
  text says so.

    var mic = new MicButton(document.getElementById("sim-mic"), {
      status: function (text) {},         // show a message to the officer
      onStart: function () {},            // a recording is starting (e.g. remember what is already typed)
      onLevel: function (db) {}, onText: function (words) {},     // as for VoiceInput
      onResult: function (result) {}      // a recording finished: { transcript, metrics }
    });
    mic.stop();        // stop now (e.g. before "Say it" sends or the Conclude dialog opens); resolves once the
                       // microphone is off and the words are in (after onResult)
    mic.recording();   // true from the press until the words are in (also while the last words still arrive)
  The callbacks always come in order, one recording after the other: onStart, onText..., onResult. A press while
  the last recording's final words are still arriving (up to LAST_WORDS_MS) starts the new recording right after.
*/
export class MicButton {
  constructor(button, options) {
    var self = this;
    var nothing = function () {};
    options = options || {};
    this.button = button;
    this.label = button.querySelector("span");
    this.status = options.status || nothing;
    this.onStart = options.onStart || nothing;
    this.onLevel = options.onLevel || nothing;
    this.onText = options.onText || nothing;
    this.onResult = options.onResult || nothing;
    this.lang = options.lang;
    this.input = null;          // the VoiceInput while recording or waiting for the microphone
    this.ending = null;         // while a stopped recording's last words come in: its result (never rejects)
    this.mode = "";             // "hold" (pointer held down) or "toggle" (key or assistive technology)
    this.pointerId = null;
    this.pointerType = "";
    this.pressedAt = 0;
    this.lastPress = 0;         // last pointer or key press on the button
    this.problem = window.isSecureContext === false ? "insecure" : (VoiceInput.supported() ? "" : "unsupported");

    var icon = button.querySelector("i");
    if (icon) { icon.setAttribute("aria-hidden", "true"); }
    // Holding the button must not turn into a scroll (which cancels the press), a text selection or a menu.
    button.style.touchAction = "none";
    button.style.userSelect = "none";
    button.style.webkitUserSelect = "none";
    button.style.webkitTouchCallout = "none";
    button.disabled = !!this.problem;

    button.addEventListener("pointerdown", function (event) { self.pointerDown(event); });
    button.addEventListener("pointerup", function (event) { self.pointerUp(event); });
    button.addEventListener("pointercancel", function (event) { self.pointerUp(event); });
    button.addEventListener("contextmenu", function (event) { event.preventDefault(); });
    button.addEventListener("keydown", function (event) { self.keyDown(event); });
    button.addEventListener("keyup", function (event) { if (event.key === " ") { event.preventDefault(); } });
    button.addEventListener("click", function () { self.clicked(); });
    window.addEventListener("blur", function () { if (self.mode === "hold") { self.end("release"); } });
    this.paint();
    this.watchPermission();
  }

  recording() { return !!(this.input || this.ending); }

  stop() { return this.input ? this.end("stop") : (this.ending || Promise.resolve(null)); }

  pointerDown(event) {
    if (event.pointerType === "mouse" && event.button !== 0) { return; }
    event.preventDefault();                     // no focus jump, text selection or long-press menu
    this.lastPress = Date.now();
    if (this.button.disabled || this.mode === "hold") { return; }
    if (this.input) { this.end("toggle"); return; }       // started by a key or a screen reader: this press stops it
    this.mode = "hold";
    this.pointerId = event.pointerId;
    this.pointerType = event.pointerType;
    this.pressedAt = Date.now();
    try { this.button.setPointerCapture(event.pointerId); } catch (err) { /* the finger may leave the button */ }
    this.begin();
  }

  pointerUp(event) {
    if (this.mode !== "hold" || event.pointerId !== this.pointerId) { return; }
    this.lastPress = Date.now();
    this.end(Date.now() - this.pressedAt < TAP_MS ? "tap" : "release");
  }

  keyDown(event) {
    if (event.key !== " " && event.key !== "Enter") { return; }
    event.preventDefault();                     // handled here: no second "click" from the key
    if (event.repeat) { return; }               // a key held down repeats: toggle once only
    this.lastPress = Date.now();
    this.toggle();
  }

  clicked() {
    // Pointer presses and keys were handled as they happened. A click without one comes from a screen reader,
    // switch access or voice control: it starts or stops like a key.
    if (Date.now() - this.lastPress < PRESS_CLICK_MS) { return; }
    this.toggle();
  }

  toggle() {
    if (this.input) { this.end("toggle"); return; }
    if (this.button.disabled) { this.status((MIC_TEXTS[this.problem] || MIC_TEXTS.unsupported)[1]); return; }
    this.mode = "toggle";
    this.begin();
  }

  begin() {
    var self = this;
    var input = new VoiceInput({
      lang: this.lang, onLevel: this.onLevel, onText: this.onText,
      onEnd: function (result) { self.endedByItself(input, result); }
    });
    this.input = input;
    var go = function () {
      if (self.input !== input) { return; }                 // let go (or stopped) before it could start
      if (document.visibilityState === "hidden") {          // the page was hidden meanwhile: do not start now
        self.input = null;
        self.mode = "";
        self.pointerId = null;
        self.paint();
        return;
      }
      self.onStart();
      setTimeout(function () {
        if (self.input === input && input.state === "starting") {
          self.status("Waiting for the microphone - allow it if the browser asks.");
        }
      }, WAIT_HINT_MS);
      input.start().then(function () {
        if (self.input !== input) { return; }
        if (self.problem === "blocked") { self.problem = ""; }       // allowed again in the site settings
        self.paint();
        var how = self.mode === "hold" ? "release the button to stop." : "press the button again to stop.";
        self.status(VoiceInput.speechToTextSupported() ? "Listening… " + how :
          "Listening (voice typing is not supported in this browser - type your words too) - " + how);
      }, function (err) {
        if (self.input === input) {
          self.input = null;
          self.mode = "";
          self.paint();
        }
        self.refused(err);
      });
    };
    // The last recording's final words may still be arriving: start once they are in, so its result reaches the
    // page before this recording's onStart (otherwise its words would land on top of the new recording's).
    if (this.ending) { this.ending.then(go); } else { go(); }
  }

  // Stop recording, or waiting for the microphone. Resolves with the result (null when nothing was recorded)
  // after the result of any earlier recording.
  end(how) {
    var input = this.input;
    var mode = this.mode;
    var self = this;
    this.mode = "";
    this.pointerId = null;
    if (!input) { return this.ending || Promise.resolve(null); }
    this.input = null;
    this.paint();
    var state = input.state;      // "new": it was waiting for the last recording's words and never started
    var stopped = input.stop(how === "tap");      // a tap's words are not wanted: no waiting for them
    var ending = Promise.all([stopped, this.ending]).then(function (done) {
      var result = done[0];
      if (state === "new") { return null; }
      self.onLevel(-100);
      if (state === "recording" && how !== "tap") {
        self.onResult(result);
        return result;
      }
      if (how === "tap") {
        self.status(self.pointerType === "mouse" ?
          "Hold the button down while you speak - or press Space or Enter to start and stop." :
          "Hold the button down while you speak.");
      } else if (how !== "stop") {
        self.status(mode === "hold" ? "Allow the microphone if the browser asks, then hold the button down while you speak." :
          "Stopped before the microphone was ready - press again to start.");
      }
      return null;
    });
    // Until this result is in, recording() stays true, stop() waits for it and a new press waits to start.
    // (An error in the page's callback still shows in the console, and the button keeps working.)
    var settled = ending.then(null, function (err) { setTimeout(function () { throw err; }, 0); return null; });
    this.ending = settled;
    settled.then(function () { if (self.ending === settled) { self.ending = null; } });
    return ending;
  }

  endedByItself(input, result) {
    if (this.input !== input) { return; }
    this.input = null;
    this.mode = "";
    this.pointerId = null;
    this.paint();
    if (input.startedAt) { this.onResult(result); }       // keep what was said so far
  }

  refused(err) {
    var self = this;
    var name = (err && err.name) || "";
    if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
      permissionState().then(function (state) {
        if (state === "prompt") {                // the question was dismissed: it will be asked again
          self.status("The microphone was not allowed. Press the button to be asked again, or type instead.");
          return;
        }
        self.problem = "blocked";
        self.paint();
        self.status(MIC_TEXTS.blocked[1]);
      });
    } else if (name === "NotFoundError" || name === "OverconstrainedError" || name === "DevicesNotFoundError") {
      this.status("No microphone was found. Connect one and try again - or type instead.");
    } else if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") {
      this.status("The microphone could not be started (another app may be using it). Try again - or type instead.");
    } else {
      this.status("This browser cannot use the microphone here - please type.");
    }
  }

  // Say "Microphone blocked" as soon as the site's permission says so, and drop it once it is allowed again.
  watchPermission() {
    var self = this;
    if (this.button.disabled) { return; }
    try {
      navigator.permissions.query({ name: "microphone" }).then(function (permission) {
        var update = function () {
          var blocked = permission.state === "denied";
          if (blocked === (self.problem === "blocked")) { return; }
          self.problem = blocked ? "blocked" : "";
          self.paint();
        };
        update();
        permission.addEventListener("change", update);
      }, function () { /* this browser cannot tell: the first press will */ });
    } catch (err) { /* no Permissions API */ }
  }

  // Show the real state: pressed (and red) only while recording; the reason when the microphone cannot be used.
  paint() {
    var recording = !!(this.input && this.input.state === "recording");
    var texts = MIC_TEXTS[this.problem] || MIC_TEXTS.ready;
    this.button.classList.toggle("recording", recording);
    this.button.setAttribute("aria-pressed", recording ? "true" : "false");
    if (this.label) { this.label.textContent = texts[0]; }
    this.button.setAttribute("aria-label", texts[0]);
    this.button.title = texts[1];
  }
}

/* ---------------------------------------------------------------- voices */

// Voice names that usually sound female / male on common systems (used to match characters). Whole words only:
// "Female" is not "male" and "Woman" is not "man" (Edge's "AvaMultilingual" counts as "Ava").
var FEMALE_HINTS = /\b(?:female|woman|google us english|samantha|victoria|karen|moira|tessa|veena|fiona|zira|susan|hazel|serena|kate|allison|ava|nicky|lekha|heera|sonia|libby|aria|jenny|emma|michelle|ana|maisie|natasha|clara|neerja|martha|catherine|zoe|stephanie|matilda|isha|sangeeta)(?:multilingual)?\b/i;
var MALE_HINTS = /\b(?:male|man|daniel|alex|fred|rishi|david|mark|george|james|tom|oliver|arthur|aaron|guy|ravi|ryan|thomas|lee|andrew|brian|christopher|eric|roger|steffan|prabhat|william|liam|gordon|evan|nathan)(?:multilingual)?\b/i;

function voiceGender(voice) {
  var name = (voice && voice.name) || "";
  if (FEMALE_HINTS.test(name)) { return "female"; }
  return MALE_HINTS.test(name) ? "male" : "";
}

// How long a line stays up when nobody (or no voice) reads it out: 400 ms + 60 ms per character, at most 7 s.
export function readingTime(text) {
  return Math.min(7000, 400 + 60 * String(text || "").length);
}

/*
  Stage directions are for the eyes: the speech bubble and the transcript show "(whispering) Please...", the voice
  says "Please...". Not said: words in round or square brackets ("(whispering)", "[sighs]", also an aside such as
  "FIR (First Information Report)"), and words in stars between sentences ("*sobs* He is here.", "Fine. *sighs*"),
  with the colon or dash some lines put after them. Still said: a number in brackets ("(2)"), and words in stars
  inside a sentence ("I *really* need help") or ending in "!" or "?" ("*Help!* He is breaking the door!"), which
  are speech - without the stars.
*/
var DIRECTION = /\(([^()]{1,80})\)|\[([^\[\]]{1,80})\]|\*([^*\s](?:[^*]{0,78}[^*\s])?)\*/g;    // "* 3 *" is no span
var DIRECTIONS_AHEAD = /^(?:\s*(?:\([^()]{1,80}\)|\[[^\[\]]{1,80}\]|\*[^*\s](?:[^*]{0,78}[^*\s])?\*))+/;
var AFTER_DIRECTION = /^\s*(?::|[–—]+|-+(?=\s))?/;      // "(whispering): ...", "*sighs* - ..." ("-5" stays)
var TAKEN_OUT = "\u0000";     // marks where a direction was, until the line is tidied
var WHISPER = /whisper/i;

function lettersIn(text) { return Array.from(text).filter(isLetter).length; }

function speakable(text) { return /[0-9]/.test(text) || lettersIn(text) > 0; }

// A new sentence starts here: a capital of any alphabet, a letter of a script without capitals, a digit, an opening
// quote or "..." (engine._begins_sentence).
function beginsSentence(text) {
  var first = Array.from(text)[0] || "";
  return /^[0-9"'“‘.…¡¿]$/.test(first) || (isLetter(first) && first === first.toUpperCase());
}

// Words in stars stand on their own between sentences: at the start or after a sentence (or another direction),
// and followed by a new sentence, another direction or nothing more to say.
function betweenSentences(line, start, end, inner) {
  if (/[!?]["'”’]*\s*$/.test(inner)) { return false; }                    // "*Help!*" is said
  var before = line.slice(0, start).trim();
  var after = line.slice(end).replace(DIRECTIONS_AHEAD, "").replace(AFTER_DIRECTION, "").trim();
  var opens = !before || /[.!?…)\]*\u0000]["'”’)\]]*$/.test(before);
  return opens && (!speakable(after) || beginsSentence(after));
}

// What a line says out loud, and the stage directions taken out of it.
function spokenParts(text) {
  var directions = [];
  var said = String(text || "").replace(/\*\*([^*]{1,80})\*\*/g, "$1");     // **bold** is emphasis
  for (var pass = 0; pass < 3; pass++) {        // "(quietly (to herself))": the inner one goes first
    var last = said;
    said = said.replace(DIRECTION, function (all, round, square, star, at, line) {
      var inner = round != null ? round : (square != null ? square : star);
      if (lettersIn(inner) < 3) { return star != null ? inner : all; }               // "(2)": a number is said
      if (star != null && !betweenSentences(line, at, at + all.length, inner)) { return inner; }   // emphasis
      directions.push(inner.split(TAKEN_OUT).join(" ").trim());
      return TAKEN_OUT;
    });
    if (said === last) { break; }
  }
  said = said.split(TAKEN_OUT).map(function (part, i) { return i ? part.replace(AFTER_DIRECTION, " ") : part; })
    .join(" ")
    .replace(/\s+/g, " ")
    .replace(/\s+([,.;:!?…])/g, "$1")
    .replace(/^[\s,;:–—]+/, "")
    .trim();
  return { text: said, directions: directions };
}

export class Speaker {
  static supported() {
    return "speechSynthesis" in window && typeof window.SpeechSynthesisUtterance === "function";
  }

  constructor() {
    this.enabled = true;
    this.voices = [];
    this.byNpc = {};
    var self = this;
    var load = function () {
      self.voices = window.speechSynthesis.getVoices().filter(function (v) { return /^en/i.test(v.lang); });
      self.byNpc = {};
    };
    load();
    window.speechSynthesis.onvoiceschanged = load;
  }

  // A voice of the character's gender (else one that is neither; the other gender only when nothing else
  // exists), and one no other character has yet, while there are enough.
  pick(npc, index) {
    if (this.byNpc[npc.id]) { return this.byNpc[npc.id]; }
    var gender = npc.gender === "female" ? "female" : "male";
    var own = this.voices.filter(function (v) { return voiceGender(v) === gender; });
    var neutral = this.voices.filter(function (v) { return voiceGender(v) === ""; });
    var pool = own.length ? own : (neutral.length ? neutral : this.voices);
    var byNpc = this.byNpc;
    var taken = Object.keys(byNpc).map(function (id) { return byNpc[id].voice; });
    var free = pool.filter(function (v) { return taken.indexOf(v) < 0; });
    if (free.length) { pool = free; }
    var voice = pool.length ? pool[index % pool.length] : null;
    var settings = {
      voice: voice,
      pitch: (npc.gender === "female" ? 1.12 : 0.9) + (index % 2 ? 0.06 : -0.04),
      rate: 0.98 + (index % 3) * 0.05
    };
    this.byNpc[npc.id] = settings;
    return settings;
  }

  // Read a line aloud - without its stage directions, and quietly and a little slower when the line's action (or
  // a direction in it) says the character whispers. Resolves when the voice has finished, but never before the
  // line's reading time, so each speech bubble stays up long enough to read - also when there is no voice, speech
  // fails, voices are off or the line has nothing to say ("(nods)").
  speak(npc, text, index, action = "") {
    var self = this;
    var started = Date.now();
    text = String(text || "");
    var line = spokenParts(text);
    var whisper = WHISPER.test(String(action || "")) || line.directions.some(function (d) { return WHISPER.test(d); });
    var voiced = new Promise(function (resolve) {
      if (!self.enabled || !speakable(line.text)) { resolve(); return; }
      var settings = self.pick(npc, index || 0);
      var utterance = new SpeechSynthesisUtterance(line.text);
      if (settings.voice) { utterance.voice = settings.voice; }
      utterance.pitch = settings.pitch;
      utterance.rate = whisper ? settings.rate * 0.9 : settings.rate;
      if (whisper) { utterance.volume = 0.35; }
      var done = false;
      var finish = function () { if (!done) { done = true; resolve(); } };
      utterance.onend = finish;
      utterance.onerror = finish;
      setTimeout(finish, 2500 + line.text.length * 90);     // never hang if the browser drops the event
      try { window.speechSynthesis.speak(utterance); } catch (err) { finish(); }
    });
    return voiced.then(function () {
      var left = readingTime(text) - (Date.now() - started);
      return left > 0 ? new Promise(function (resolve) { setTimeout(resolve, left); }) : undefined;
    });
  }

  cancel() {
    try { window.speechSynthesis.cancel(); } catch (err) { /* ignore */ }
  }
}
