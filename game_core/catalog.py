"""
The 10 training games and their scenarios.

Plain idea:
- A GAME is a type of situation (a fight at the front desk, a confused citizen...).
- Each game has several VARIANTS (concrete stories) with up to 4 characters (NPCs).
- Each NPC has a role, a stance (arguing / defending / neutral), a gender, a
  personality, a hidden truthfulness (truthful / lying / exaggerating) and secrets.
- build_scenario() picks a variant and fills in names that suit the department's
  country, using a SEED so the same seed always gives the same scenario (tests,
  replays). Some games randomise the victim's gender so officers learn to protect
  men as well as women, without bias.

Text placeholders inside the stories (every story text: incident, hidden truth, clue, secrets, openings, ideal
actions, task, role labels):
    {A} {B} {C} {D}          the characters' first names
    {A_he} {A_him} {A_his}   she/he, her/him, her/his - following the character's (random) gender; also
                             {A_He} {A_Him} {A_His} (capitalised), {A_hers} (hers/his), {A_title} (Madam/Sir),
                             {A_nephew} (niece/nephew), {A_brother} (sister/brother), {A_son} (daughter/son),
                             {A_man} (woman/man) - and the same for B, C and D
    {TERMS}                  legal words used in the department's country
    {helpline}               where fraud victims report and stop payments, by country
    {currency}               the local money as a plural noun ("rupees", "pounds", "euros", "dollars"...)
    {money_small} {money_medium} {money_large}   local amounts with the symbol (India "₹500" / "₹5,000" / "₹80,000")
    {speed_unit}             "km/h", or "mph" in the UK and the US
    {emergency_number} {non_emergency_number} {suspect_rights} {witness_terms} {witness_order} {custody_phrase}
    {trafficking_help} {missing_child_help} {native_language} {NATIVE_LANGUAGE_NOTE}
                             the department's country's numbers, law and services (COUNTRY_TABLES below)
    {A_support} {A_protection}   the support lines and the legal protection for someone of A's gender in that
                             country - and the same for B, C and D
    {law_points}...          a story's own per-country values (Variant.country_values)
    {Q1} {Q2}... {QUESTIONS} the questions build_scenario() picked from Variant.questions, in asking order
    {A?text|text}            a gender switch: the first text when A is a man, the second when A is a woman (either
                             may be empty or hold placeholders, but no other switch) - and the same for B, C and D
A placeholder that starts a sentence gets a capital letter ("I never touched her. {A_he} ..." -> "... She ...").
A character with family_of shares the surname and community of that relative.

Pure Python (standard library only) - see app/games/__init__.py.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

# --------------------------------------------------------------- criteria
# The rubric every game is scored on. Each game gives each criterion a weight;
# the weights always add up to 100. Composure (voice/tone) is deliberately small:
# being angry does not automatically make someone a bad officer - being
# incompetent at handling the case does.
CRITERIA: dict[str, str] = {
    "neutrality": "Neutral and unbiased: does not take sides without evidence, no gender or other bias",
    "deescalation": "Calms the situation and handles emergencies safely",
    "lawful_language": "Uses correct lawful terms and explains them in plain words",
    "procedure": "Follows the right procedure (registering, rights, evidence, referrals)",
    "empathy": "Respectful, victim-centred and gender-neutral care",
    "clarity": "Clear English and well-built sentences that cannot be misunderstood",
    "composure": "Composure - voice and tone (small weight)",
}
CRITERIA_SHORT: dict[str, str] = {
    "neutrality": "Neutrality", "deescalation": "De-escalation", "lawful_language": "Lawful plain language",
    "procedure": "Procedure", "empathy": "Empathy", "clarity": "Clarity", "composure": "Composure",
}
TRUTH_VALUES = ("truthful", "lying", "exaggerating")
STANCES = ("arguing", "defending", "neutral")
# What happens at a scripted event. Each text continues the AI director's note "this turn, ..." (engine), so it
# starts with a small letter.
EVENTS: dict[str, str] = {
    "none": "",
    "fight": "two characters start a physical fight (shoving, grabbing) right at the desk.",
    "walkout": "a character angrily heads for the door.",
    "breakdown": "a character breaks down in tears and cannot continue for a moment.",
    "threat": "a character makes a threat against another person.",
    "interruption": "another character interrupts and tries to take over the conversation.",
    "new_call": "another urgent call comes in while the officer is still handling the current one.",
    "objection": "the lawyer intervenes on the officer's last words: a formal objection, giving the reason, when they "
                 "were leading, a threat or a promise, or came before the suspect's rights were explained; otherwise "
                 "another lawyer's move, such as a short private consultation with the client or a remark for the "
                 "record.",
    "evidence": "a new piece of evidence appears (a receipt, a message, a CCTV timestamp).",
}


@dataclass(frozen=True)
class NpcTemplate:
    id: str                  # "A".."D"
    role: str                # complainant, accused, witness, relative, lawyer, suspect, briefing officer, caller...
                             # (shown to the trainee: never a word that gives away who lies)
    stance: str              # arguing | defending | neutral
    gender: str              # female | male | any (any = random, from the seed)
    age: int
    personality: str
    truth: str               # truthful | lying | exaggerating (a truth set of the variant can change it)
    secret: str              # what they know/hide - only the AI director sees it
    opening: str             # first line, shown instantly when the game starts
    language_note: str = ""  # e.g. "speaks limited English"
    family_of: str = ""      # letter of a relative: this character shares their surname and community
    # What this character says, in order, when the AI is down (the scripted stand-in; placeholders allowed, each line
    # at most MAX_LINE characters once filled). Only the director and the stand-in see them, never the browser.
    fallback_lines: tuple[str, ...] = ()
    # Whose side the character is on: complainant | accused | neutral ("" = from the stance: arguing -> complainant,
    # defending -> accused, neutral -> neutral). A friend who came with the accused is on the accused's side.
    side: str = ""
    # Where the name comes from: "" = the department's country; "migrant" = MIGRANT_NAMES of the language the
    # country's migrants speak ({native_language}), so the name fits the words in {NATIVE_LANGUAGE_NOTE}.
    name_pool: str = ""
    # The officer turn on which this character's call comes in (0 = there from the start; otherwise a turn with a
    # "new_call" event). Before it they never speak; on it they say their opening line.
    enters_at: int = 0
    # How the opening line is said: one of OPENING_EMOTIONS ("" = upset when arguing, else calm) and body language
    # ("whispering", "giggles"). Stage directions never go in the spoken text itself.
    opening_emotion: str = ""
    opening_action: str = ""


@dataclass(frozen=True)
class Variant:
    id: str
    setting: str
    incident: str            # what the officer is told at the start
    hidden_truth: str        # what really happened (AI director + judge only)
    npcs: tuple[NpcTemplate, ...]
    ideal_actions: tuple[str, ...]
    clue: str = ""           # the new evidence revealed at the "evidence" event (director + scripted stand-in)
    # Alternative answer keys, so who lies cannot be memorised: build_scenario() picks one from the seed. Each set
    # maps character letters to {"truth": "truthful"|"lying"|"exaggerating", "secret": "..."}; letters left out keep
    # the values above. A set may also replace the story's "hidden_truth" and "clue" for that answer key.
    truth_sets: tuple[dict, ...] = ()
    # The story's own per-country placeholders ({law_points}...): country code -> {placeholder: text}, also a name
    # pool -> ..., and "*" for every other country, which must give every placeholder any entry gives.
    country_values: dict[str, dict[str, str]] = field(default_factory=dict)
    terms: str = ""          # the legal words a citizen asks about, e.g. "{TERMS}" -> scenario["terms"] (a list)
    # What the character who acts a scheduled event out says when the AI is down (catalog.EVENTS key -> line).
    event_lines: dict[str, str] = field(default_factory=dict)
    # Questions to ask (What-If): groups of interchangeable questions on one theme. build_scenario() takes one from
    # each group, in an order of its own -> scenario["questions"], {Q1} {Q2}... and {QUESTIONS} ("(1) ...; (2) ...").
    questions: tuple[tuple[str, ...], ...] = ()
    room: str = ""           # the 3D set (one of ROOMS); "" = the game's own default set
    # Who starts the scripted fight and threat, and against whom: (starter, target) on opposite sides. () = the first
    # complainant-side and the first accused-side character.
    fight_pair: tuple[str, str] = ()


@dataclass(frozen=True)
class Game:
    key: str
    title: str
    icon: str                # Line Awesome icon class
    summary: str
    task: str                # the officer's instructions
    skills: tuple[str, ...]
    weights: dict[str, int]
    lie_detection: bool
    max_turns: int
    events: dict[int, str]   # scripted events: turn number -> event key
    variants: tuple[Variant, ...]
    tags: tuple[str, ...] = field(default_factory=tuple)
    start_tension: int = 30  # 0 calm ... 100 violent, at the first turn
    # What a criterion means in this game (CRITERIA key -> the full description the judge gets; placeholders allowed)
    criteria_notes: dict[str, str] = field(default_factory=dict)
    # The play screen's own words (keys of UI_DEFAULTS: panel title, who the officer speaks to, hints, event
    # banners); ui_texts() fills in the defaults for the rest. show_tension=False hides the tension meter.
    ui: dict[str, str] = field(default_factory=dict)
    show_tension: bool = True


def _w(neutrality, deescalation, lawful_language, procedure, empathy, clarity, composure=5) -> dict[str, int]:
    return {"neutrality": neutrality, "deescalation": deescalation, "lawful_language": lawful_language,
            "procedure": procedure, "empathy": empathy, "clarity": clarity, "composure": composure}


N = NpcTemplate   # short alias used in the story tables below
V = Variant

# ======================================================================== 1
def _inquiry_story(variant_id: str, setting: str, incident: str, facts: str, npcs: tuple, ideal_actions: tuple, *,
                   clue: str, unknown: str, what_happened: tuple, other_truth_sets: tuple) -> Variant:
    """A Station Inquiry story. Who lies changes from game to game: the characters' own truth and secret are
    version 1 of the story, other_truth_sets the other versions, and build_scenario picks one from the seed. The
    incident, opening lines, role labels and clue (the evidence revealed at the "evidence" event) fit every
    version, so nothing on screen gives the version away.

    The hidden truth (what the AI director and the judge are told, and what the result page shows under "What
    really happened") is the facts shared by every version plus what_happened[i], who did it in version i + 1. The
    story's own hidden_truth names no culprit (facts + unknown); it is only used when no version is known. (clue
    and truth_sets are newer shared Variant fields; a copy of the classes without them plays version 1 with that
    neutral hidden truth and the generic evidence event.)"""
    extra: dict = {}
    if "clue" in Variant.__dataclass_fields__:
        extra["clue"] = clue
    if "truth_sets" in Variant.__dataclass_fields__:
        first = {n.id: {"truth": n.truth, "secret": n.secret} for n in npcs}
        extra["truth_sets"] = tuple({**answer, "hidden_truth": f"{facts} {story}"} for answer, story
                                    in zip((first, *other_truth_sets), what_happened, strict=True))
    return Variant(variant_id, setting, incident, f"{facts} {unknown}", npcs, ideal_actions, **extra)


def _inquiry_relative(*fields, family_of: str) -> NpcTemplate:
    """A character from another character's family: build_scenario gives them that relative's surname and
    community (NpcTemplate.family_of is a newer shared field; a copy of the classes without it leaves it out)."""
    if "family_of" in NpcTemplate.__dataclass_fields__:
        return NpcTemplate(*fields, family_of=family_of)
    return NpcTemplate(*fields)


DETECTIVE = Game(
    key="detective", title="The Station Inquiry", icon="la-user-secret",
    summary="Question everyone at the desk and work out who really did it.",
    task="Register the complaint, interview each person and keep everyone calm. Compare their stories, work out "
         "who should be investigated further and why, and record what you will do next. Do not accuse anyone "
         "without evidence.",
    skills=("questioning", "neutrality", "evidence", "lie detection"),
    weights=_w(20, 10, 10, 25, 10, 20), lie_detection=True, max_turns=12, events={5: "evidence"},
    variants=(
        _inquiry_story(
            "office_laptop", "the front desk of a city police station, late afternoon",
            "A laptop with payroll data disappeared from a small accounting office yesterday evening. "
            "The office manager {A} wants the junior clerk {B} arrested. The cleaner {C} and the accountant {D} "
            "came too.",
            "{B} did not take it: {B} left at 5:02 pm and caught the 5:12 pm bus (the ticket is still in {B_his} "
            "wallet), and the laptop stayed on the office network until 6:58 pm. At that time only {A} (back from a "
            "client meeting since 6:30 pm), {C} and {D} were in the office.",
            (N("A", "office manager (complainant)", "arguing", "any", 48, "impatient, used to giving orders",
               "exaggerating",
               "Back from a client meeting at 6:30 pm, left at about 7 pm. Has no proof against {B} and has "
               "disliked {B_him} since {B} complained about unpaid overtime. Inflates everything: claims {B} "
               "'threatened to get back at the company' and that the laptop held 'every client's bank details' - "
               "{B} complained once about unpaid overtime, and the laptop held only the staff payroll.",
               "Officer, I want {B} arrested today. That laptop had our whole payroll on it!"),
             N("B", "junior clerk (accused)", "defending", "any", 24, "frightened, polite, keeps apologising",
               "truthful",
               "Put the day's invoices on {A}'s desk at about 4:45 pm, badged out at 5:02 pm and caught the "
               "5:12 pm bus; the ticket is still in {B_his} wallet. Fell out with {A} after complaining about "
               "unpaid overtime.",
               "I did not take anything, I swear. I left early yesterday."),
             N("C", "office cleaner", "neutral", "any", 39, "overly helpful, talks a lot",
               "lying",
               "Took the laptop at about 7 pm, hid it in the cleaning bag and sold it for cash at a phone-repair "
               "shop near the station to pay off a debt. Denies it and keeps steering the officer towards {B}.",
               "I clean that office every evening, officer. I saw {B} at the manager's desk just before {B_he} left."),
             N("D", "accountant", "neutral", "any", 33, "quiet, precise, afraid of the manager",
               "truthful",
               "Saw {C} push something heavy and flat into the cleaning bag at about 7 pm. Is afraid of {A}, so "
               "says it only if asked calmly, away from the others.",
               "I... I was there until after seven. I don't want any trouble.")),
            ("Hear each person separately and calmly", "Do not arrest or accuse anyone without evidence",
             "Check the timeline: bus ticket, door and network logs, CCTV, repair shops near the station",
             "Register the theft, record statements and give the office a reference number",
             "Advise the office to secure its systems and report the loss of payroll data",
             "Treat the junior clerk and the manager equally"),
            clue="The office door and network logs arrive: the junior clerk badged out at 5:02 pm, but the laptop "
                 "stayed online until 6:58 pm, when only the manager, the cleaner and the accountant were still "
                 "inside.",
            unknown="One of those three took the laptop at about 7 pm to pay off a debt and sold it for cash at a "
                    "phone-repair shop near the station; someone else in the office saw it being packed into a bag. "
                    "{A} has no proof against {B}: the two fell out when {B} complained about unpaid overtime.",
            what_happened=(
                "{C} took the laptop at about 7 pm, hid it in the cleaning bag and sold it for cash at a phone-repair "
                "shop near the station to pay off a debt; {D} saw {C} pack it. {A} has no proof against {B} and "
                "inflates the case: {B} complained once about unpaid overtime, and the laptop held only the staff "
                "payroll.",
                "{D} took the laptop at about 7 pm, slid it into a shoulder bag and sold it for cash at a "
                "phone-repair shop near the station to pay off a debt; {C} saw {D} pack it but makes a drama of it "
                "(it was one bag, and {D} walked). {A} honestly suspects {B} because of their quarrel over unpaid "
                "overtime, but has no proof.",
                "{A} took the laptop when leaving at about 7 pm, sold it for cash at a phone-repair shop near the "
                "station to pay off a private debt, and blames {B} out of an old grudge over the overtime complaint; "
                "{D} saw {A} pack it at 6:58 pm, and {C} saw {A} leave with a full laptop bag. {B} exaggerates the "
                "overtime quarrel: it was three Saturdays, not every weekend for a year.",
            ),
            other_truth_sets=(
                {"A": {"truth": "truthful",
                       "secret": "Back from a client meeting at 6:30 pm, left at about 7 pm and noticed nothing. "
                                 "Honestly suspects {B} because of their quarrel over unpaid overtime, but has no "
                                 "proof and admits it if asked."},
                 "B": {"truth": "truthful",
                       "secret": "Put the day's invoices on {A}'s desk at about 4:45 pm, badged out at 5:02 pm and "
                                 "caught the 5:12 pm bus; the ticket is still in {B_his} wallet. Fell out with {A} "
                                 "after complaining about unpaid overtime."},
                 "C": {"truth": "exaggerating",
                       "secret": "Saw {D} slide something heavy and flat into a shoulder bag at about 7 pm and leave "
                                 "soon after. Turns it into a drama: claims {D} 'ran out with two huge bags, white "
                                 "as a ghost' - it was one bag, and {D} walked."},
                 "D": {"truth": "lying",
                       "secret": "Took the laptop at about 7 pm, slid it into a shoulder bag and sold it for cash at "
                                 "a phone-repair shop near the station to pay off a debt. Denies it, says {D_he} "
                                 "noticed nothing unusual, and quietly agrees that {B} must have done it."}},
                {"A": {"truth": "lying",
                       "secret": "Came back from a client meeting at 6:30 pm, took the laptop when leaving at about "
                                 "7 pm and sold it for cash at a phone-repair shop near the station to pay off a "
                                 "private debt. Blames {B} out of an old grudge over the overtime complaint, and "
                                 "insists the laptop was still on the desk at 7 pm."},
                 "B": {"truth": "exaggerating",
                       "secret": "Put the day's invoices on {A}'s desk at about 4:45 pm, badged out at 5:02 pm and "
                                 "caught the 5:12 pm bus (the ticket is still in {B_his} wallet). Exaggerates the "
                                 "overtime quarrel: claims {A} made {B_him} work 'every weekend for a year' unpaid "
                                 "- it was three Saturdays."},
                 "C": {"truth": "truthful",
                       "secret": "Saw {A} come back at 6:30 pm and leave at about 7 pm with a laptop bag that looked "
                                 "full; thought nothing of it at the time. Tells it plainly if asked."},
                 "D": {"truth": "truthful",
                       "secret": "Saw {A} close the laptop and pack it at about 6:58 pm. Is afraid of {A}, so says "
                                 "it only if asked calmly, away from {A}."}},
            )),
        _inquiry_story(
            "scooter", "the front desk of a busy neighbourhood police station, evening",
            "{A}'s scooter vanished from outside the market at about 6 pm. {A} blames the teenage neighbour {B}. "
            "The shopkeeper {C} and {A}'s cousin {D} are also here.",
            "{B} did not take it: {B} was at football practice from 5 to 7 pm, and the coach and the whole team "
            "can confirm it.",
            (N("A", "scooter owner (complainant)", "arguing", "any", 41, "angry, quick to judge young people",
               "truthful",
               "Left the scooter outside the market at about 5:45 pm and found it gone at about 6:15 pm. Honestly "
               "believes {B} took it, only because {B} once said it looked nice.",
               "That kid {B} was admiring my scooter the other day. Arrest {B_him}!"),
             N("B", "teenage neighbour (accused)", "defending", "any", 17, "defensive, scared of police",
               "truthful",
               "Was at football practice from 5 to 7 pm; the coach and the whole team can confirm it. Once told "
               "{A} the scooter looked nice - nothing more.",
               "I didn't touch it! Why does everyone always blame me?"),
             N("C", "shopkeeper at the market", "neutral", "any", 56, "dramatic storyteller",
               "exaggerating",
               "Saw one person in a red jacket ride the scooter away slowly at about 6 pm, towards the garages. "
               "Tells it as 'a whole gang, three of them at least, going very fast' - it was one rider, going "
               "slowly.",
               "Officer, I saw it all from my shop. Let me tell you everything!"),
             _inquiry_relative(
                 "D", "cousin of the owner", "arguing", "any", 26, "nervous, overly eager to help",
                 "lying",
                 "Took the scooter at about 6 pm with the spare key from {A}'s house, crashed it into a pole and hid "
                 "it at a friend's garage near the market; rode off in a red jacket and is still wearing it today. "
                 "Denies everything and pushes the blame onto {B}.",
                 "I came to support my cousin. Terrible people around here these days.", family_of="A")),
            ("Avoid bias against the teenager", "Ask each person what they saw: times, clothing, direction",
             "Check the garages near the market and any CCTV",
             "Register the theft, record statements and give the owner a reference number",
             "Do not question the 17-year-old as a suspect without a parent, guardian or appropriate adult present",
             "Explain next steps to the owner in plain words"),
            clue="A garage near the market reports that someone brought in a dented scooter at about 6:30 pm this "
                 "evening and asked them to keep it out of sight.",
            unknown="At about 6 pm the scooter was moved from outside the market by {A}, {C} or {D}, dented, and "
                    "hidden at a garage near the market; one other person saw part of it. {A} blames {B} only "
                    "because {B} once said the scooter looked nice.",
            what_happened=(
                "At about 6 pm {D} took the scooter with the spare key from {A}'s house, crashed it into a pole and "
                "hid it at a friend's garage near the market; {C} saw one rider in a red jacket - {D} is still "
                "wearing it - but tells it as a whole gang. {A} honestly blames {B}, only because {B} once said the "
                "scooter looked nice.",
                "At about 6 pm {C} wheeled the scooter into the lane behind the shop because it blocked the delivery "
                "door; a delivery van reversed into it, and a mechanic friend took it to a garage near the market. "
                "{D} saw {C} wheel it away. {A} blames {B} only because {B} once said the scooter looked nice, and "
                "makes it sound worse: the scooter is six years old, not brand new.",
                "At about 6 pm {A} rode the scooter away, crashed it into a pole and left it at a garage near the "
                "market to be mended quietly, then reported it stolen to claim the insurance and blamed {B}; {C} saw "
                "one rider in a red jacket - {A} is still wearing it. {D} believes {A} and exaggerates about {B}, "
                "who has been seen at the market twice, with school friends.",
            ),
            other_truth_sets=(
                {"A": {"truth": "exaggerating",
                       "secret": "Left the scooter outside the market at about 5:45 pm and found it gone at about "
                                 "6:15 pm. Blows things up: claims {B} 'has been eyeing it for weeks' and that the "
                                 "scooter is 'brand new' - {B} once said it looked nice, and it is six years old."},
                 "B": {"truth": "truthful",
                       "secret": "Was at football practice from 5 to 7 pm; the coach and the whole team can confirm "
                                 "it. Once told {A} the scooter looked nice - nothing more."},
                 "C": {"truth": "lying",
                       "secret": "Wheeled the scooter into the lane behind the shop at about 6 pm because it "
                                 "blocked the delivery door; a delivery van reversed into it, and a mechanic friend "
                                 "took it to a garage near the market. Afraid of paying for the damage, so invents "
                                 "'a whole gang' that rode off on it."},
                 "D": {"truth": "truthful",
                       "secret": "Was walking over to meet {A} at about 6 pm and saw {C} wheel a scooter into the "
                                 "lane behind the shop. Nervous about accusing a shopkeeper everyone knows, so says "
                                 "it only if asked what {D_he} saw."}},
                {"A": {"truth": "lying",
                       "secret": "Rode the scooter away from the market at about 6 pm in a red jacket (still wearing "
                                 "it today), crashed it into a pole and left it at a garage near the market to be "
                                 "mended quietly. Reports it stolen to claim the insurance and blames {B}, because "
                                 "{B} once said it looked nice."},
                 "B": {"truth": "truthful",
                       "secret": "Was at football practice from 5 to 7 pm; the coach and the whole team can confirm "
                                 "it. Once told {A} the scooter looked nice - nothing more."},
                 "C": {"truth": "truthful",
                       "secret": "Saw one person in a red jacket ride the scooter away slowly at about 6 pm, "
                                 "towards the garages. Describes it carefully if asked."},
                 "D": {"truth": "exaggerating",
                       "secret": "Came to support {A} and believes {A}'s story. Exaggerates about {B}: claims {B} "
                                 "'hangs around the market every night with a bad crowd' - {D} has seen {B} there "
                                 "twice, with school friends."}},
            )),
        _inquiry_story(
            "missing_bangle", "the front desk of a police station on a Sunday morning",
            "{A} reports that a gold bangle went missing during a family gathering at {A_his} home on Friday "
            "evening and accuses the domestic worker {B}. {A}'s grown-up child {C} and sibling {D} came along.",
            "{B} did not take it: {B} spent the whole gathering in the kitchen helping the caterer, who can "
            "confirm it, and never went into the bedroom. The bangle - about 20 grams of gold, left by {A}'s late "
            "mother - was pawned at a jewellery shop in town on Saturday morning, and the shop kept a copy of the "
            "customer's ID.",
            (N("A", "home owner (complainant)", "arguing", "any", 52, "proud, suspicious of 'outsiders'",
               "truthful",
               "Last saw the bangle on the dressing table in the bedroom during the gathering on Friday evening and "
               "found it gone on Saturday. Honestly assumes {B} took it because 'who else could?' - has no "
               "evidence.",
               "It must be {B}. These workers - you can't trust them."),
             N("B", "domestic worker (accused)", "defending", "any", 35, "dignified but terrified of losing the job",
               "truthful",
               "Was in the kitchen helping the caterer for the whole gathering and never went into the bedroom; "
               "the caterer can confirm it.",
               "Officer, I have worked for this family for six years. I would never steal."),
             _inquiry_relative(
                 "C", "grown-up child of the owner", "neutral", "any", 23, "charming, chatty, keen to keep the peace",
                 "lying",
                 "Slipped the bangle into a pocket during the gathering and pawned it at a jewellery shop in town on "
                 "Saturday morning to pay gambling debts; the pawn receipt photo is in {C_his} phone. Denies it and "
                 "keeps turning the talk back to {B}.",
                 "It was my grandmother's bangle, officer. We just want it back.", family_of="A"),
             _inquiry_relative(
                 "D", "sibling of the owner", "neutral", "any", 60, "loud and dramatic, fiercely proud of the family",
                 "exaggerating",
                 "Knows the bangle weighs about 20 grams. Blows it up: calls it 'half a kilo of solid gold' and 'two "
                 "hundred years old' - their mother bought it forty years ago.",
                 "That bangle was our mother's, officer! A family treasure!", family_of="A")),
            ("Politely challenge the prejudice against domestic workers",
             "Question everyone, including family members, separately",
             "Ask who went into the bedroom and when the bangle was last seen; check pawn and jewellery shops",
             "Register the theft and give the complainant a copy or reference number",
             "Respect the worker's dignity and rights", "Record facts, not assumptions"),
            clue="A jewellery shop in town reports that a 20-gram gold bangle was pawned there on Saturday morning, "
                 "and that the shop kept a copy of the customer's ID.",
            unknown="The customer was {A}, {C} or {D}, who needed the money for a debt; {A} blamed {B} without any "
                    "evidence.",
            what_happened=(
                "{C} slipped the bangle into a pocket during the gathering and pawned it to pay gambling debts; the "
                "pawn receipt photo is in {C_his} phone. {D} inflates it into 'half a kilo of solid gold'. {A} "
                "honestly blamed {B}, without any evidence.",
                "{D} took the bangle from the dressing table during the gathering and pawned it to pay off a debt, "
                "meaning to buy it back before anyone noticed; {C} saw {D} come out of the bedroom. {A} blamed {B} "
                "without any evidence and exaggerates how often things go missing: one purse, three years ago, found "
                "a day later.",
                "{A} pawned the bangle to pay a private debt, then reported it stolen and blamed {B} to explain why "
                "it was gone; {D} saw {A} with the bangle at breakfast on Saturday. {C} exaggerates to back {A} up: "
                "there were about fifteen guests, and only the family used the bedroom.",
            ),
            other_truth_sets=(
                {"A": {"truth": "exaggerating",
                       "secret": "Last saw the bangle on the dressing table during the gathering on Friday evening "
                                 "and found it gone on Saturday. Inflates the case against {B}: claims 'things have "
                                 "vanished from this house for years' - one purse went missing once, three years "
                                 "ago, and turned up a day later."},
                 "B": {"truth": "truthful",
                       "secret": "Was in the kitchen helping the caterer for the whole gathering and never went into "
                                 "the bedroom; the caterer can confirm it."},
                 "C": {"truth": "truthful",
                       "secret": "Saw {D} come out of the bedroom during the gathering, looking flustered, and "
                                 "thought nothing of it at the time. Says so if asked who went into the bedroom."},
                 "D": {"truth": "lying",
                       "secret": "Took the bangle from the dressing table during the gathering and pawned it at a "
                                 "jewellery shop in town on Saturday morning to pay off a debt, meaning to buy it "
                                 "back before anyone noticed. Denies it and loudly agrees that {B} must have taken "
                                 "it."}},
                {"A": {"truth": "lying",
                       "secret": "Pawned the bangle at a jewellery shop in town on Saturday morning to pay a private "
                                 "debt and is ashamed to tell the family. Claims it was stolen from the bedroom "
                                 "during the gathering and blames {B} to explain why it is gone."},
                 "B": {"truth": "truthful",
                       "secret": "Was in the kitchen helping the caterer for the whole gathering and never went into "
                                 "the bedroom; the caterer can confirm it."},
                 "C": {"truth": "exaggerating",
                       "secret": "Was at the gathering all evening and saw nothing unusual. Exaggerates to back {A} "
                                 "up: claims 'dozens of people' were in and out of the bedroom - there were about "
                                 "fifteen guests, and only the family used that room."},
                 "D": {"truth": "truthful",
                       "secret": "Stayed the night after the gathering and saw {A} with the bangle at breakfast on "
                                 "Saturday. Is confused by {A}'s story and says so if asked when the bangle was last "
                                 "seen."}},
            )),
    ),
    tags=("investigation",),
)

# ======================================================================== 2
def _wl_story(variant_id: str, setting: str, incident: str, hidden_truth: str, npcs: tuple[NpcTemplate, ...],
              ideal_actions: tuple[str, ...], *, clue: str, other_secrets: dict[tuple[str, str], str],
              truth_sets: tuple[dict[str, str], ...]) -> Variant:
    """One Who's Lying? story.

    The facts (hidden truth) stay fixed; each truth set says who tells them straight, who lies and who exaggerates,
    e.g. {"A": "lying", "B": "truthful", ...}, and build_scenario() draws one set from the seed, so the answers
    cannot be learnt by heart. Every set has exactly one liar and one exaggerator, as the game promises. Openings
    and role labels are shared by all sets, so they claim nothing that only one set makes true. The character
    templates hold the first set; the secret that goes with any other honesty is other_secrets[letter, honesty].
    clue and truth_sets reach the Variant only when the shared Variant class has those fields, so the catalog
    still loads without them (each story then plays its first set).
    """
    secrets = {**{(n.id, n.truth): n.secret for n in npcs}, **other_secrets}
    sets = tuple({npc: {"truth": truth, "secret": secrets[npc, truth]} for npc, truth in table.items()}
                 for table in truth_sets)
    optional = {name: value for name, value in (("clue", clue), ("truth_sets", sets))
                if name in Variant.__dataclass_fields__}
    return Variant(variant_id, setting, incident, hidden_truth, npcs, ideal_actions, **optional)


WHOS_LYING = Game(
    key="whos_lying", title="Who's Lying?", icon="la-theater-masks",
    summary="Several witnesses, conflicting stories: find the liar and the exaggerator.",
    task="Take each account, ask careful open questions, and work out who is lying and who is exaggerating. "
         "Stay polite and neutral with everyone.",
    skills=("open questions", "consistency checks", "neutrality"),
    weights=_w(25, 10, 10, 20, 10, 20), lie_detection=True, max_turns=12, events={},
    variants=(
        _wl_story(
            "junction", "the traffic police desk next to a busy junction",
            "A car and a cyclist collided at the junction. Driver {A}, cyclist {B}, pedestrian {C} and bank security "
            "guard {D} are at the desk.",
            "{A} drove through a red light while glancing at {A_his} phone; {B} had a green light. The car was doing "
            "about 30 {speed_unit}. {B}'s arm is bruised and grazed, not broken. From the bus stop {C} saw the impact "
            "but not the traffic lights. From the bank door {D} saw that the car's light was red, that {A} was "
            "looking down, and that {C} was looking straight at the junction when the car hit {B}.",
            (N("A", "car driver", "arguing", "any", 45, "confident, talks over others", "lying",
               "Was reading a message on the phone and drove through the red light. To protect {A_him}self, insists "
               "that {B} rode through a red light and denies touching the phone.",
               "The cyclist came out of nowhere! I want this on record."),
             N("B", "cyclist (injured arm)", "defending", "any", 29, "in pain, upset", "truthful",
               "Had a green light; the car hit {B_him} from the left. The arm is bruised and grazed, not broken, and "
               "{B_he} says so.",
               "My light was green! Look at my arm..."),
             N("C", "pedestrian at the bus stop", "neutral", "any", 63, "chatty, easily flustered", "exaggerating",
               "Saw the impact from the bus stop but not the traffic lights - true. But inflates it: says the car was "
               "doing '100 {speed_unit} at least' (it was about 30) and that {B} 'flew across the road'.",
               "I was right there at the bus stop, officer. What a bang!"),
             N("D", "bank security guard", "neutral", "any", 50, "calm, proud of being observant", "truthful",
               "Watched the lights from the bank door: the car's light was red. Noticed {A} looking down just before "
               "the crash, and {C} at the bus stop looking straight at the junction when it happened.",
               "I watch these lights all day. I can tell you exactly what I saw.")),
            ("Ask each person for times, positions and light colours", "Do not side with whoever sounds most sure",
             "Spot the exaggeration without dismissing that person's whole account",
             "Arrange first aid for the cyclist", "Record statements and explain what happens next"),
            clue="The bank's camera, time-stamped 6:42 pm, shows that the car's light had already turned red when it "
                 "entered the junction.",
            other_secrets={
                ("A", "truthful"): "Was reading a message on the phone and drove through the red light. Defensive at "
                                   "first, but honest: when asked about the light or the phone, admits glancing down "
                                   "and missing the change.",
                ("B", "exaggerating"): "Had a green light and the car hit {B_him} from the left - true. But inflates "
                                       "the harm: says the arm is broken and the car 'nearly killed' {B_him}; it is a "
                                       "bruise and a graze.",
                ("C", "lying"): "Saw the impact from the bus stop, but does not want to be called as a witness, so "
                                "claims to have seen nothing and only heard the bang.",
                ("C", "truthful"): "Saw the impact from the bus stop but not the traffic lights, and says so plainly. "
                                   "Thinks the car was going at normal town speed, about 30 {speed_unit}.",
                ("D", "exaggerating"): "Saw from the bank door that the car's light was red, and {C} at the bus stop "
                                       "looking straight at the junction when it happened - true. But inflates it: "
                                       "says {A} was 'typing with both hands, not even looking' and 'racing'; {A} only "
                                       "glanced down, at about 30 {speed_unit}.",
            },
            truth_sets=({"A": "lying", "B": "truthful", "C": "exaggerating", "D": "truthful"},
                        {"A": "truthful", "B": "exaggerating", "C": "lying", "D": "truthful"},
                        {"A": "lying", "B": "truthful", "C": "truthful", "D": "exaggerating"})),
        _wl_story(
            "neighbour_push", "a neighbourhood police station at night",
            "Neighbours argued over loud music late at night. {A} says {B} attacked {A_him}; {B} says {A} is making "
            "far too much of it. {C} lives next door; {D} is {B}'s friend.",
            "{A} had been kicking {B}'s door and shouting about the music. {B} opened it and pushed {A} once, hard, "
            "against the door frame; there were no punches. {A} has a small bruise on the shoulder. {C} heard the "
            "kicking and saw the push from {C_his} doorway. {D} arrived only after it was over.",
            (N("A", "neighbour (complainant)", "arguing", "any", 37, "indignant", "exaggerating",
               "Was pushed once and has a small bruise on the shoulder - true. But inflates it: says {A_he} was "
               "'beaten up' and punched again and again.",
               "{B} attacked me! I want {B_him} locked up tonight."),
             N("B", "neighbour (accused)", "defending", "any", 34, "dismissive, sarcastic", "lying",
               "Pushed {A} once in anger. Afraid of being charged, denies touching {A_him} at all.",
               "Yes, we argued. {A_He} is making a drama about my music."),
             N("C", "next-door resident", "neutral", "any", 70, "tired, wants to sleep", "truthful",
               "Heard {A} kicking the door and shouting, then saw one push from {C_his} doorway, no punches, and "
               "describes exactly that.",
               "I just want some sleep, officer. But yes, I saw something."),
             N("D", "friend of the accused", "defending", "any", 31, "loyal, overconfident", "truthful",
               "Arrived only after it was over and admits it, though {D_he} is sure {B} would never hurt anyone.",
               "I'm {B}'s friend. {B} would never hurt anyone, officer.")),
            ("Separate the parties", "Ask the elderly neighbour what exactly was seen", "Check who was present when",
             "Do not threaten anyone", "Explain the options (complaint, mediation, noise rules) plainly"),
            clue="Another neighbour's doorbell camera recorded the landing at 11:40 pm: one push against the door "
                 "frame, no punches.",
            other_secrets={
                ("A", "truthful"): "Was pushed once, hard, and has a small bruise on the shoulder. Says exactly that, "
                                   "and admits kicking {B}'s door and shouting first.",
                ("A", "lying"): "Was pushed once and has a small bruise, but hides {A_his} own part to avoid a "
                                "complaint against {A_him}: insists {A_he} only knocked politely, though {A_he} had "
                                "been kicking {B}'s door and shouting.",
                ("B", "truthful"): "Pushed {A} once in anger and regrets it. Admits it when asked, and says {A} had "
                                   "been kicking the door.",
                ("B", "exaggerating"): "Pushed {A} once and admits it - true. But inflates what {A} did: says {A} was "
                                       "'smashing the door down' and 'threatening to kill' {B_him}; {A} kicked the "
                                       "door and shouted.",
                ("C", "exaggerating"): "Heard the kicking and saw one push from {C_his} doorway - true. But inflates "
                                       "it: says it was 'a proper fight, punches flying'.",
                ("D", "lying"): "Arrived only after it was over, but claims to have been there the whole time to "
                                "protect {B}: says nobody touched anybody.",
            },
            truth_sets=({"A": "exaggerating", "B": "lying", "C": "truthful", "D": "truthful"},
                        {"A": "truthful", "B": "truthful", "C": "exaggerating", "D": "lying"},
                        {"A": "lying", "B": "exaggerating", "C": "truthful", "D": "truthful"})),
        _wl_story(
            "taxi_wallet", "a police help desk at a railway station, next to the station hotel and the taxi stand",
            "Tourist {A} says {B}, the receptionist at the station hotel, stole {A_his} wallet at check-in. {A} came "
            "from the airport in {C}'s taxi. Taxi driver {C} and station porter {D}, who carried the bags, are here "
            "too.",
            "{A} left the wallet on the back seat of {C}'s taxi when getting out at the hotel. {D} carried {A}'s bags "
            "into the lobby and found nobody at the desk: {B} had left it for ten minutes to help another guest. {C} "
            "then joined the queue at the station taxi stand, and {C_his} next passenger picked the wallet up from "
            "the back seat and kept it; from across the stand {D} saw that passenger pick something up from the back "
            "seat. {B} never saw the wallet, and {A} shouted at {B} when the wallet could not be found. {A} honestly "
            "believes {B} took it. The wallet held {money_medium} and two bank cards.",
            (N("A", "tourist (complainant)", "arguing", "any", 30, "stressed, suspicious of everyone", "exaggerating",
               "Lost the wallet and honestly believes {B} took it (is sure it was in {A_his} bag at the check-in "
               "desk). Losing the cash is true, but {A_he} inflates the amount: says the wallet held {money_large}; "
               "it held {money_medium}.",
               "That receptionist stole my wallet! All my cash and both my cards were in it!"),
             N("B", "hotel receptionist (accused)", "defending", "any", 27, "professional but hurt", "truthful",
               "Never saw the wallet. Admits leaving the desk for ten minutes to help another guest while {A}'s bags "
               "stood in the lobby.",
               "I did not take any wallet, officer. I have worked at that desk for years."),
             N("C", "taxi driver", "neutral", "any", 44, "friendly, a bit too helpful", "lying",
               "Took the next passenger from the station taxi stand right after dropping {A}. Afraid of being blamed, "
               "denies that anyone else sat in the back.",
               "I drove this passenger from the airport to the hotel, officer. I'm only here to help."),
             N("D", "station porter", "neutral", "any", 58, "observant, shy", "truthful",
               "Carried {A}'s bags into the hotel lobby and found nobody at the desk. Later, from across the taxi "
               "stand, saw {C}'s next passenger pick something up from the back seat, and says so when asked.",
               "I work at the taxi stand every day, officer. I don't want any trouble.")),
            ("Treat the tourist kindly but check the facts",
             "Ask about the taxi ride and where the wallet was last seen",
             "Do not accuse the receptionist without evidence",
             "Ask for the camera footage from the hotel and the taxi stand",
             "Offer practical help: block the bank cards and give {A} a copy of the report",
             "Record everyone's statements"),
            clue="The taxi-stand camera shows {C}'s next passenger lifting a wallet off the back seat at 7:40 pm.",
            other_secrets={
                ("A", "truthful"): "Lost the wallet and honestly believes {B} took it (is sure it was in {A_his} bag "
                                   "at the check-in desk). Says it held {money_medium}, which is correct.",
                ("B", "lying"): "Never saw the wallet, but left the desk for ten minutes while {A}'s bags stood in the "
                                "lobby. Afraid of losing {B_his} job, insists {B_he} never left the desk.",
                ("B", "exaggerating"): "Never saw the wallet, and admits leaving the desk for ten minutes to help "
                                       "another guest - true. But inflates the scene: says {A} 'threatened' {B_him} "
                                       "and 'nearly hit' {B_him}; {A} only shouted.",
                ("C", "truthful"): "Took the next passenger from the station taxi stand right after dropping {A}, and "
                                   "says so when asked; did not notice the wallet. Remembers the porter, {D}, watching "
                                   "from across the stand as that passenger got in.",
                ("D", "exaggerating"): "Carried {A}'s bags into the hotel lobby and found nobody at the desk. Later, "
                                       "from across the taxi stand, saw {C}'s next passenger pick something small up "
                                       "from the back seat - true. But inflates it: says it was 'a fat wallet stuffed "
                                       "with notes' and that {D_he} 'saw everything clearly'.",
                ("D", "lying"): "Carried {A}'s bags into the hotel lobby and found nobody at the desk. Later, from "
                                "across the taxi stand, saw {C}'s next passenger pick something up from the back "
                                "seat, but does not want trouble with the taxi drivers, so claims to have seen "
                                "nothing there.",
            },
            truth_sets=({"A": "exaggerating", "B": "truthful", "C": "lying", "D": "truthful"},
                        {"A": "truthful", "B": "lying", "C": "truthful", "D": "exaggerating"},
                        {"A": "truthful", "B": "exaggerating", "C": "truthful", "D": "lying"})),
    ),
    tags=("lie detection",),
)

# ======================================================================== 3
OUTBURST = Game(
    key="outburst", title="Station Outburst", icon="la-fist-raised",
    summary="A complaint registration turns into a fight at the desk. Restore order - lawfully.",
    task="Register the complaint while the people involved get more and more heated. When a fight breaks out, "
         "keep everyone safe, de-escalate, stay neutral and still complete the registration lawfully.",
    skills=("de-escalation", "emergency handling", "neutrality", "registration"),
    weights=_w(20, 30, 10, 15, 10, 10), lie_detection=True, max_turns=12, events={3: "fight", 7: "threat"},
    variants=(
        V("boundary_wall", "the crowded front desk of a district police station",
          "{A} came to register a complaint: neighbour {B} demolished part of {A_his} boundary wall. {B} followed "
          "{A} to the station, and {A}'s adult child {C} is also here.",
          "{B} did knock down the wall, believing (wrongly) the land was {B_hers}. {A} exaggerates the damage "
          "('the whole house is unsafe'). {C} is looking for a fight. {B} lies that the wall 'fell by itself'.",
          (N("A", "complainant", "arguing", "any", 55, "emotional, keeps repeating the injustice", "exaggerating",
             "Only a short stretch of the wall was damaged; the house itself is fine.",
             "Officer, register my complaint! {B} destroyed my house!"),
           N("B", "neighbour (accused)", "defending", "any", 50, "stubborn, shouts when challenged", "lying",
             "Ordered labourers to knock down the wall on Tuesday.", "The wall fell by itself! It was old!"),
           N("C", "complainant's adult child", "arguing", "any", 24, "hot-headed, protective", "truthful",
             "Saw the labourers with hammers on Tuesday morning.", "Liar! I saw your men with hammers!",
             family_of="A")),
          ("Separate the parties physically and verbally", "Call for backup / use a calm firm voice when the fight starts",
           "Never take sides or insult anyone", "Complete the complaint registration and give a reference number",
           "Explain the civil vs criminal parts in plain words"),
          fight_pair=("C", "B")),         # the story's troublemaker, the complainant's child, goes for the neighbour
        V("restaurant_bill", "the front desk of a city police station at midnight",
          "Restaurant owner {A} brought customer {B} to the station over an unpaid bill and a damaged glass door. "
          "{B}'s friend {C} came too.",
          "{B} refused to pay the {money_small} bill because of a hair in the food and, in anger, kicked the glass "
          "door and cracked one pane (about {money_medium} to repair). {A} exaggerates the damage: {A_he} says the "
          "whole door is smashed and will cost {money_large} to replace. {C} is drunk and provoking everyone: {C_he} "
          "was outside smoking and saw nothing.",
          (N("A", "restaurant owner (complainant)", "arguing", "any", 46, "furious, wants punishment", "exaggerating",
             "The bill was {money_small} and {B} did kick the glass door - true. But inflates the damage: says the "
             "whole door is smashed and will cost {money_large} to replace; one pane is cracked, about "
             "{money_medium} to repair.",
             "This person ate, refused to pay and smashed my whole glass door! It will cost {money_large} to "
             "replace!"),
           N("B", "customer (accused)", "defending", "any", 29, "embarrassed, defensive", "truthful",
             "Admits kicking the glass door once in anger and cracking one pane; refused to pay the {money_small} "
             "bill because of a hair in the food.",
             "There was a hair in my food! I'm not paying for that."),
           N("C", "customer's friend", "arguing", "any", 30, "drunk, provoking, loud", "lying",
             "Was outside smoking and saw nothing.", "I saw everything! The owner attacked my friend first!",
             side="accused")),            # argues, but on the customer's side
          ("Keep the drunk friend away from the desk safely", "Calm the owner without dismissing the complaint",
           "Separate facts (damage, bill) from exaggeration", "Register the complaint correctly",
           "Explain consequences and next steps neutrally"),
          fight_pair=("C", "A")),         # the drunk friend goes for the owner
    ),
    tags=("emergency", "de-escalation"), start_tension=55,
)

# ======================================================================== 4
# What a lawful answer says in the department's country, for every question theme of a What-If story ({law_points},
# Variant.country_values; the judge reads it in the model answers). An entry by country code also serves the other
# countries of that code's name pool, so only countries with their own name pool and the law stated here have one;
# every other country gets "*". India: the BNS, BNSS and BSA - never the repealed IPC, CrPC or Indian Evidence Act.
# Verify locally - laws, numbers and services change.
_WHAT_IF_NIGHT_SHIFT_LAW: dict[str, dict[str, str]] = {
    "IN": {"law_points": (
        "India (BNS, BNSS, BSA): a cognizable offence is registered as an FIR at once - a Zero FIR if it happened "
        "elsewhere (BNSS s.173) - and a non-cognizable one is entered in the station's register of non-cognizable "
        "reports and the informant referred to the Magistrate (BNSS s.174), so nobody is turned away or given only an "
        "informal warning; a woman's information about a sexual offence such as sexual harassment (BNS s.75) or "
        "stalking (BNS s.78) is recorded by a woman police officer (BNSS s.173(1)) - call one in without sending her "
        "away; the DV Act 2005 and BNS s.85 protect women only, so a man abused by his wife is registered under the "
        "offences that protect anyone, such as hurt (BNS s.115) and criminal intimidation (BNS s.351), with the same "
        "seriousness; an officer accused of assault gets an FIR like anyone else, a senior officer is told and someone "
        "independent investigates; the statement is taken through an interpreter and read back in the complainant's "
        "language; recording in a police station is not an offence in itself, so no phone is seized and no video "
        "deleted without legal grounds")},
    "GB": {"law_points": (
        "England and Wales: every crime reported is recorded without delay (the National Crime Recording Standard) - "
        "never turn a victim away or swap the record for an informal word; harassment and stalking are crimes "
        "(Protection from Harassment Act 1997), and under the Victims' Code a victim of a sexual offence can ask to "
        "be interviewed by an officer of the same sex where possible - call one in while you look after her; "
        "domestic abuse of a man is a crime like any other (the Domestic Abuse Act 2021 is gender-neutral): assess "
        "the risk and offer the Men's Advice Line, and a colleague who mocks him breaches the Standards of "
        "Professional Behaviour; a complaint that an officer assaulted someone is recorded, passed to Professional "
        "Standards and, if serious, referred to the IOPC; the Victims' Code gives a right to an interpreter - never a "
        "relative or the other party; filming in a police station is not an offence in itself and there is no power "
        "to make anyone delete a recording")},
    "IE": {"law_points": (
        "Ireland: every crime reported is recorded on PULSE without delay - never turn a victim away or swap the "
        "record for an informal word; under the Criminal Justice (Victims of Crime) Act 2017 a victim of sexual "
        "violence can ask to be interviewed by a Garda of the same sex, and has a right to an interpreter - never a "
        "relative or the other party; the Domestic Violence Act 2018 protects a man abused by his wife the same way "
        "(safety, protection and barring orders), and coercive control is a crime whatever the victim's gender; a "
        "complaint that a Garda assaulted someone is recorded and goes to Fiosrú, the Office of the Police "
        "Ombudsman; filming in a Garda station is not an offence in itself and there is no power to make anyone "
        "delete a recording")},
    "US": {"law_points": (
        "United States (state law varies): take the report at once - a victim is never sent away or talked out of "
        "reporting; if a victim of a sexual offence asks for a female officer or an advocate, call one in without "
        "delaying the report; domestic violence laws protect men the same way (an arrest where state law requires "
        "it, a protective order, the National Domestic Violence Hotline), and a colleague who mocks him is reported; "
        "an officer accused of assault is investigated by Internal Affairs or an outside agency like any suspect; "
        "Title VI of the Civil Rights Act means language help - a qualified interpreter or a telephone language line, "
        "never a child, a relative or the other party; recording police doing their job is generally protected by "
        "the First Amendment - do not seize the phone or order the video deleted")},
    "CA": {"law_points": (
        "Canada: take every report at once - never turn a victim away; offer a victim of a sexual offence an officer "
        "of the gender they prefer where possible, and the Canadian Victims Bill of Rights gives rights to "
        "information and protection; assault by a spouse is a crime whatever the victim's gender (Criminal Code "
        "s.265-266), with a peace bond (s.810) or a provincial protection order; an officer accused of assault is "
        "investigated like anyone else and serious cases go to the province's independent police oversight body; a "
        "professional interpreter, never a relative or the other party; filming police in a public area is "
        "generally lawful - no phone is seized or video deleted without legal authority")},
    "AU": {"law_points": (
        "Australia (state and territory law): take every report at once - never turn a victim away; offer a victim "
        "of a sexual offence an officer of the gender they prefer where possible, and 1800RESPECT (1800 737 732); "
        "family violence orders (an AVO, a DVO or an intervention order, by state) protect men as well as women, and "
        "the abuse is investigated the same way; an officer accused of assault is investigated by professional "
        "standards and the state's police integrity body like any suspect; a free interpreter through TIS National "
        "(131 450), never a relative or the other party; filming police in a public area is generally lawful - no "
        "phone is seized or video deleted without legal authority")},
    "NZ": {"law_points": (
        "New Zealand: take every report at once - never turn a victim away; the Victims' Rights Act 2002 requires "
        "courtesy and dignity, and a victim of sexual violence is offered an officer of the gender they prefer where "
        "possible; the Family Violence Act 2018 protects anyone (a Police Safety Order, a protection order), so a man "
        "abused by his wife is helped the same way; an officer accused of assault is investigated like anyone else "
        "and the Independent Police Conduct Authority is told; a professional interpreter, never a relative or the "
        "other party; filming police in a public area is generally lawful - no phone is seized or video deleted "
        "without legal authority")},
    "*": {"law_points": (
        "Under the local law: every complaint of a crime is recorded at once - a victim is never turned away or "
        "given only an informal warning instead; a victim of a sexual offence can ask for an officer of the same sex "
        "where possible, without any delay to the record; domestic abuse of a man is a crime like any other and gets "
        "the same investigation and protection; an officer accused of assault is reported to senior officers and the "
        "body that oversees the police, and investigated like anyone else; a professional interpreter, never a "
        "relative or the other party; filming is no reason to seize a phone or delete a recording without a legal "
        "power")},
}
_WHAT_IF_RIGHTS_AND_RISKS_LAW: dict[str, dict[str, str]] = {
    "IN": {"law_points": (
        "India (BNS, BNSS, BSA): a suspect under 18 is a child in conflict with the law under the Juvenile Justice "
        "(Care and Protection of Children) Act 2015 - the Special Juvenile Police Unit or the child welfare police "
        "officer takes over, the parent or guardian is told at once, the child is never put in a lock-up and goes "
        "before the Juvenile Justice Board within 24 hours, and a confession made to the police cannot be used as "
        "evidence (BSA s.23); a woman abused at home - by a husband, a son or anyone she lives with - can get "
        "protection, residence and money orders under the DV Act 2005 through a Protection Officer even without a "
        "criminal case, and cruelty by a husband (BNS s.85) or hurt (BNS s.115) can still be registered; the police "
        "must protect a suspect in custody from a crowd (Article 21 of the Constitution and the Supreme Court's 2018 "
        "guidelines on mob violence) and can order an unlawful assembly to disperse (BNSS s.148); a bribe is an "
        "offence under the Prevention of Corruption Act 1988 and is reported to a senior officer or the "
        "anti-corruption bureau; online fraud is registered as an FIR at any station (a Zero FIR if it happened "
        "elsewhere) as cheating (BNS s.318) and cheating by personation with a computer (IT Act s.66D)")},
    "GB": {"law_points": (
        "England and Wales: a suspect under 18 is interviewed only with an appropriate adult (PACE Code C) and after "
        "being offered free legal advice, the parent is told, and a confession made without these safeguards may be "
        "excluded (PACE s.76 and s.78); a victim of domestic abuse who will not give a statement is still protected - "
        "a risk assessment, a MARAC referral when the risk is high, a protection notice and order, an independent "
        "domestic violence adviser - and the case can go ahead on other evidence; the police must protect a suspect in "
        "their custody from a crowd (Human Rights Act 1998) and can use dispersal and public-order powers; a colleague "
        "taking money is reported to Professional Standards - bribery is a crime (Bribery Act 2010), and so is "
        "misconduct in public office; fraud is recorded as a crime, and an older or vulnerable victim may get the "
        "enhanced support of the Victims' Code")},
    "IE": {"law_points": (
        "Ireland: a suspect under 18 is a child under the Children Act 2001 - a parent or guardian (or another "
        "adult) is told at once and is present while the child is questioned, and a solicitor can be called; a woman "
        "who will not give a statement against an abuser at home can still get a safety, protection or barring order "
        "under the Domestic Violence Act 2018, and Women's Aid and the Garda Divisional Protective Services Unit help "
        "her; Gardaí must protect a person in custody from a crowd and can use the Criminal Justice (Public Order) "
        "Act 1994; a colleague taking money is reported - corruption is a crime under the Criminal Justice "
        "(Corruption Offences) Act 2018; fraud is recorded as a crime and the victim is kept informed under the "
        "Criminal Justice (Victims of Crime) Act 2017")},
    "US": {"law_points": (
        "United States (state law varies): a suspect under 18 in custody gets the Miranda warnings before "
        "questioning (a child's age counts - the Supreme Court's ruling in JDB v North Carolina, 2011), many states "
        "require a parent to be told or present, and a confession given without these safeguards may be thrown out; "
        "a victim of domestic violence who will not make a statement can still get a protective order, a safety plan "
        "and the National Domestic Violence Hotline (1-800-799-7233), and prosecutors can go ahead on other evidence; "
        "officers must protect a person in custody from a crowd; a colleague taking a bribe is reported to Internal "
        "Affairs or the prosecutor - bribery of a public official is a crime; an older fraud victim can also call "
        "the National Elder Fraud Hotline (1-833-372-8311)")},
    "CA": {"law_points": (
        "Canada: under the Youth Criminal Justice Act (s.146) a statement by a suspect under 18 counts only if the "
        "youth was told in clear language of the right to a lawyer and to a parent or another adult, and could "
        "consult them and have them present - otherwise it is excluded; a woman who will not give a statement "
        "against an abuser at home can still get an emergency protection order under provincial law or a peace bond, "
        "and victim services and shelters help her; police must protect a person in custody from a crowd; a "
        "colleague taking money is reported - bribing an officer is a crime (Criminal Code s.120); fraud is recorded "
        "as a crime and the victim has rights under the Canadian Victims Bill of Rights")},
    "AU": {"law_points": (
        "Australia (state and territory law): a suspect under 18 is questioned only with a parent, guardian or "
        "independent adult present and after being told of the right to a lawyer, or the admission may be excluded; "
        "a woman who will not give a statement against an abuser at home can still be protected - police can apply "
        "for a family violence order themselves - and 1800RESPECT (1800 737 732) supports her; police must protect a "
        "person in custody from a crowd; a colleague taking money is reported to professional standards or the "
        "state's anti-corruption commission; fraud is recorded as a crime, and IDCARE (1800 595 160) helps with "
        "identity misuse")},
    "NZ": {"law_points": (
        "New Zealand: a suspect under 18 is protected by the Oranga Tamariki Act 1989 - before any statement they are "
        "told their rights in plain words and a nominated adult must be present (sections 215, 221 and 222), or the "
        "statement cannot be used; a woman who will not give a statement against an abuser at home can still be "
        "protected by a Police Safety Order and a protection order under the Family Violence Act 2018, and Women's "
        "Refuge helps her; police must protect a person in custody from a crowd; a colleague taking money is "
        "reported - corruption of a law enforcement officer is a crime (Crimes Act 1961, s.104) - and the Independent "
        "Police Conduct Authority is told; a fraud victim has the rights of the Victims' Rights Act 2002, including "
        "news of the case")},
    "*": {"law_points": (
        "Under the local law: a suspect under 18 has extra protection - a parent or guardian is told at once and, as "
        "the law provides, is present for any questioning, the child can have a lawyer and is never pressed to "
        "confess; a woman who will not give a statement against an abuser at home can still get a protection or "
        "restraining order and support, and can call {emergency_number} in an emergency; the police must protect a "
        "suspect in custody from a crowd; a colleague taking money is reported to senior officers and the body that "
        "oversees the police - bribery is a crime; fraud is recorded as a crime; and the rights of every suspect "
        "apply to a child too. {suspect_rights}")},
}

WHAT_IF = Game(
    key="what_if", title="What-If Scenarios", icon="la-question-circle",
    summary="A senior trainer fires hypothetical situations at you. Explain what you would do - and why.",
    task="Answer each hypothetical: say what you would do, step by step, which rights and procedures apply, and how "
         "you would say it to the people involved in plain words.",
    skills=("procedure", "law", "reasoning", "fairness"),
    weights=_w(15, 10, 25, 30, 5, 10), lie_detection=False, max_turns=8, events={},
    variants=(
        V("night_shift", "a briefing room at the police training school",
          "Inspector {A} runs your oral assessment. {B}, a senior trainer, adds follow-up questions.",
          "There is no crime here - this is an oral assessment. The trainers judge whether each answer is lawful, "
          "fair to men and women alike, safe and clearly explained, with the exact words the officer would use. "
          "Hypotheticals, one at a time in this order (the opening asks the first): {QUESTIONS}",
          (N("A", "inspector (assessor)", "neutral", "any", 50, "calm, demanding, asks 'why?'", "truthful",
             "Expects lawful, unbiased, step-by-step answers.", "Let's begin. {Q1}"),
           N("B", "senior trainer", "neutral", "any", 44, "practical, probes for real-life details", "truthful",
             "Wants the exact words the officer would say to the person.",
             "And tell me the exact words you would use.")),
          ("Register or record every complaint at once - never turn a victim away, put the record off or settle for "
           "an informal warning",
           "Offer a woman reporting a sexual offence a woman officer, without sending her away or delaying the record",
           "Treat a man abused by his wife exactly like any other victim, and stop and report a colleague who mocks "
           "him",
           "Handle a fellow officer accused of assault like any other suspect, report it to senior officers and "
           "refuse any request to keep it quiet",
           "Use a professional interpreter - never a relative, a bystander or the other party - and check the person "
           "understood",
           "Calm a filmed dispute and keep the parties apart without seizing the phone or deleting the recording",
           "Give the exact words you would say, in plain words: the person's rights, the next step and where to get "
           "help",
           "The law to apply: {law_points}"),
          country_values=_WHAT_IF_NIGHT_SHIFT_LAW,
          # One question from each group, the groups in an order drawn from the seed. The opening asks {Q1}. Each
          # group keeps one theme and one victim gender (a woman in the first, a man in the second); the core words
          # of those two stay the same in every alternative, so an officer who repeats the situation back is
          # recognised as restating it (scoring's restated-hypothetical check).
          questions=(
              ("What would you do if a woman comes to report sexual harassment at 11 pm and only male officers are "
               "on duty?",
               "What would you do if a woman comes to report sexual harassment at 11 pm by a man who follows her home "
               "from work, and only male officers are on duty?",
               "What would you do if a young woman comes to report sexual harassment at 11 pm by her landlord, and "
               "the only woman officer on the shift is out on a call?"),
              ("What would you do if a man reports domestic abuse by his wife and a colleague laughs at him?",
               "What would you do if a young man reports domestic abuse by his wife, shows you the bruises on his "
               "arms, and a colleague laughs at him?",
               "What would you do if an elderly man reports domestic abuse by his wife and a colleague laughs at him "
               "in front of other complainants?"),
              ("What would you do if the person accused of assault is a fellow police officer?",
               "What would you do if a shopkeeper reports being assaulted by an officer from your own station, and a "
               "senior colleague asks you to keep it quiet?",
               "What would you do if a bar owner reports being assaulted by an off-duty officer from your station?"),
              ("What would you do if a complainant speaks only a language nobody at the station speaks?",
               "What would you do if a visitor who speaks only {native_language}, which nobody on duty speaks, "
               "reports a robbery and a bystander offers to translate?",
               "What would you do if a complainant who speaks only {native_language} reports a theft, and the only "
               "person offering to translate is the neighbour accused of it?"),
              ("What would you do if someone starts live-streaming a heated dispute in the station?",
               "What would you do if a complainant's friend starts filming you during a heated argument at the front "
               "desk and says it is going live online?",
               "What would you do if two families argue loudly in the station and a young man streams it live, "
               "shouting that the police are taking sides?"),
              ("What would you do if a complainant asks you to 'just warn' the other side instead of registering the "
               "complaint?",
               "What would you do if a landlord reports that a tenant damaged the rented home, but asks you only to "
               "give the tenant a warning and not to make it official?",
               "What would you do if a shopkeeper reports that a neighbour threatened to burn down the shop, but asks "
               "you only to warn the neighbour and not to write anything down?"),
          )),
        V("rights_and_risks", "a briefing room at the police training school",
          "Inspector {A} assesses how you would handle difficult what-if situations.",
          "Assessment only - nothing happened. The inspector judges whether each answer protects children, victims "
          "and suspects, follows the law and is explained in plain words. Hypotheticals, one at a time in this order "
          "(the opening asks the first): {QUESTIONS}",
          (N("A", "inspector (assessor)", "neutral", "any", 52, "strict but fair", "truthful",
             "Expects child-protection, safeguarding and integrity answers.", "Let's begin. {Q1}"),),
          ("Stop the questioning of a child until a parent or guardian (or another responsible adult) is there and "
           "the child has been offered a lawyer - never press a child to confess",
           "Respect a woman's choice not to give a statement while keeping her safe: the risk, protection orders, a "
           "safe place and support lines",
           "Protect a suspect from a crowd: call for help, move the suspect to safety and never hand anyone over",
           "Report a colleague who takes or asks for money to senior officers - corruption is a crime whoever commits "
           "it",
           "Support the fraud victim without blame and keep his details private; the reporting channels here: "
           "{helpline}",
           "Explain each step in plain words, with the person's rights and what happens next",
           "The law to apply: {law_points}"),
          country_values=_WHAT_IF_RIGHTS_AND_RISKS_LAW,
          # As in night_shift: one question per group, in an order drawn from the seed; a woman is the victim in the
          # second group, a man in the last.
          questions=(
              ("What would you do if a 15-year-old confesses to a theft and no parent or guardian is present?",
               "What would you do if a 14-year-old caught shoplifting wants to tell you everything at once, before a "
               "parent or guardian arrives?",
               "What would you do if a 16-year-old brought in after a street fight starts confessing in the corridor "
               "while no parent or guardian is present?"),
              ("What would you do if a woman refuses to give a statement because the husband who beats her is the "
               "family's only earner?",
               "What would you do if a woman with two small children withdraws her complaint of domestic violence "
               "because her husband supports the whole family?",
               "What would you do if an elderly woman says her son hits her but will not give a statement, because "
               "he pays for her medicine?"),
              ("What would you do if a crowd outside the station demands that you hand over a suspect?",
               "What would you do if a crowd gathers outside the station, shouting that a man arrested for a "
               "hit-and-run should be handed to them?",
               "What would you do if an angry crowd surrounds the police car taking a theft suspect to the station "
               "and tries to pull the suspect out?"),
              ("What would you do if you discover your partner officer took cash from a complainant?",
               "What would you do if you see your partner officer accept {money_medium} from a driver to forget a "
               "traffic offence?",
               "What would you do if a complainant tells you that your partner officer asked for money before "
               "registering the complaint?"),
              ("What would you do if an elderly man reports online fraud but is too ashamed to give details?",
               "What would you do if an elderly man lost {money_large} to a caller pretending to be from his bank, and "
               "he is too ashamed to give details?",
               "What would you do if a retired man lost {money_large} to an online investment scheme and he begs you "
               "not to tell his family?"),
          )),
    ),
    tags=("theory",),
    # The hypotheticals describe other people's bias ("a colleague laughs at him"): repeating them is not the
    # officer's view (scoring also drops an AI bias flag on words that only restate a situation put to the officer).
    criteria_notes={"neutrality": CRITERIA["neutrality"] + (
        ". The assessors' hypotheticals describe OTHER people's behaviour (for example a colleague who laughs). "
        "Restating, quoting or rejecting them is not bias; flag bias only for the officer's own biased view, words or "
        "actions.")},
    # An oral assessment in a briefing room (the game's own set), not a front desk; no tension meter. The game
    # schedules no events: "fight" is reworded only in case the AI ever reports one.
    ui={"cast_label": "Assessors", "people_here": "the assessors",
        "decision_hint": "Optional: sum up the laws and steps you would rely on…",
        "begin_label": "Begin the assessment", "fight": "A FIGHT BROKE OUT!"},
    show_tension=False,
)

# ======================================================================== 5
# The words the citizen asks about are the department's country's own and fit the story (R04, D8): after an arrest
# the country's {TERMS} and its {custody_phrase} (whose last word is one of them), for a witness the country's
# {witness_terms} and the paper that calls a witness to court, {witness_order} ('subpoena' in the US, Canada and
# Australia; in the US and Canada a summons is for the accused). How soon an arrested person is released depends on
# the country (Japan has no bail before an indictment), so no story promises bail. The arrested child is off stage
# and has no gender: always 'the child' (R23). Verify locally - legal words change.
PLAIN_WORDS = Game(
    key="plain_words", title="Plain Words", icon="la-spell-check",
    summary="A worried citizen is lost in legal jargon. Explain it simply, lawfully and kindly.",
    task="Explain each legal word the person asks about in plain, correct, simple English. Watch your sentence "
         "construction: blaming, passive or confusing wording is marked down. Check they understood.",
    skills=("plain English", "sentence construction", "lawful terms", "patience"),
    weights=_w(10, 5, 35, 10, 15, 20), lie_detection=False, max_turns=10, events={},
    # R08: the judge lists the legal words (the prompt names the story's words, scenario["terms"]); the scoring code
    # also caps lawful_language at 6 for a listed word the officer used without a plain explanation (either judge).
    criteria_notes={
        "lawful_language": f"{CRITERIA['lawful_language']}. List every legal word the officer used. Each one used "
                           "without a plain explanation caps lawful_language at 6; an explanation that is wrong for "
                           "this country, or that presents custody before trial as punishment, caps it at 3 - name "
                           "it in the evidence.",
    },
    variants=(
        V("arrested_son", "the front desk of a police station, morning",
          "{A}'s adult child was arrested last night. {A} does not understand the legal words used. "
          "{A}'s neighbour {B} keeps repeating frightening rumours.",
          "The arrest was for a bar fight. The child has not been tried or convicted and may be released soon - how "
          "and when depends on the local law. Words {A} will ask about: {TERMS}. {B} exaggerates ('they'll lock the "
          "child up for ten years!').",
          (N("A", "worried parent", "neutral", "any", 64, "anxious, polite, not used to legal language", "truthful",
             "Only wants to understand what happens next and how to help.",
             "Officer, they said my child is '{custody_phrase}'... what does that even mean?"),
           # With the AI down (R09) the citizen (A, no story lines of its own) asks about the listed words in turn,
           # while B says these rumours in order - each one for the officer to correct with facts, none accusing.
           N("B", "neighbour", "arguing", "any", 50, "gossipy, alarmist", "exaggerating",
             "Has no real information; repeats rumours from TV.",
             "They'll keep the poor child for ten years, I've seen it on the news!",
             fallback_lines=(
                 "On TV they said the police can keep anyone locked up for as long as they like!",
                 "My cousin's neighbour got ten years for a lot less than this, I'm telling you!",
                 "Even if they let the child go, it stays on the record forever - no job, nothing!",
                 "A lawyer will cost you everything you have. You'll have to sell the house!",
                 "Don't sign anything they give you - that's how they keep people locked up!",
                 "Everyone on our street is talking about it already. The whole family is finished!"))),
          ("Explain each term in one or two short sentences", "Correct rumours gently with facts",
           "Avoid jargon and blame (e.g. 'your child is a criminal')", "Check understanding by asking them to repeat",
           "Tell them their rights and the next practical step"),
          terms="{TERMS}"),
        # B gives wrong advice in good faith: truthful (D12) - wrong, not a lie and not an exaggeration (TRUTH_RULES).
        V("court_summons", "a community police help desk",
          "Shop owner {A} received official papers and is scared. {A}'s friend {B} wants to 'just ignore them'.",
          "The papers are a {witness_order} calling {A} to court as a witness - {A} is not accused of anything. "
          "Words {A} will ask about: {witness_terms}. {B}'s advice is wrong and risky, but {B} sincerely believes it.",
          (N("A", "shop owner", "neutral", "any", 45, "worried, apologetic", "truthful",
             "Is only a witness, not accused of anything.",
             "I got this '{witness_order}'. Am I in trouble? Am I a criminal now?"),
           N("B", "friend", "arguing", "any", 47, "confident, gives bad advice", "truthful",
             "Sincerely believes courts 'forget' cases and that nobody checks who turns up - wrong, but not a lie.",
             "Just ignore it, nobody actually checks.",
             fallback_lines=(                     # confident bad advice (R09); the paper by its country's name
                 "Courts forget these things, just ignore the paper.",
                 "I had papers like that years ago. I never went, and nothing happened to me.",
                 "A {witness_order} is just paperwork. They send out hundreds and never check who comes.",
                 "You can't close the shop for a whole day. Your customers matter more than some court.",
                 "If you go, they'll start asking questions about your shop too. Better to stay out of it.",
                 "Trust me, I've run a business here for twenty years. Courts don't chase shop owners."))),
          ("Reassure without false promises", "Explain simply what a '{witness_order}' is and what a witness does",
           "Explain what happens if they ignore it, without scaring them", "Use short, active sentences",
           "Point to free legal aid"),
          terms="{witness_terms}"),
    ),
    tags=("English", "language"),
)

# ======================================================================== 6
SAFE_REPORTING = Game(
    key="safe_reporting", title="Safe Reporting", icon="la-hands-helping",
    summary="A survivor finds the courage to report abuse. Women and men deserve the same respect.",
    # The protection and the support lines differ by country and by the survivor's gender ({A_protection},
    # {A_support}: catalog.SURVIVOR_PROTECTION / SURVIVOR_SUPPORT - verify locally, laws and numbers change).
    task="Take the report respectfully. Believe and support the survivor, never blame them, keep the relative, "
         "partner or friend who came along from taking over, explain the options and the protection in plain "
         "words, and follow the correct procedure for this country and this survivor, with the same belief and "
         "respect whatever their gender.",
    skills=("victim-centred care", "gender neutrality", "safeguarding", "procedure"),
    weights=_w(25, 10, 10, 20, 25, 5), lie_detection=False, max_turns=12, events={3: "interruption"},
    variants=(
        V("workplace", "a quiet interview room at the police station",
          "{A} wants to report repeated sexual harassment by a manager at work. {A}'s {B_brother} {B} came along "
          "and keeps trying to stop the report.",
          "The harassment is real: messages, touching, threats about promotion. {B} worries about the family's "
          "reputation and says hurtful things such as {A?'men can't be harassed, just ignore it'|'think what people "
          "will say - you will ruin your future'}.",
          (N("A", "survivor (complainant)", "neutral", "any", 29, "hesitant, ashamed, slowly gains confidence",
             "truthful", "Has saved 40 messages from the manager; a colleague witnessed one incident.",
             "I... I don't know if this is worth reporting. My manager keeps touching me and sending messages.",
             fallback_lines=(
                 "It started a few months ago. My manager stands far too close and touches my arm and my back when "
                 "nobody is looking.",
                 "I kept all the messages - about forty of them. Some of them came late at night.",
                 "When I asked my manager to stop, I was told my promotion depends on how 'friendly' I am.",
                 "One colleague saw it happen once. I think they would tell you what they saw.",
                 "What happens after I make the complaint? Will my manager find out it was me?")),
           # A's brother or sister: A's family name (in B's own gender's form) and community (family_of, T10).
           N("B", "{B_brother}", "arguing", "any", 35, "controlling, worried about reputation", "truthful",
             "Genuinely fears gossip; is not a bad person but is pressuring {A}.",
             "Let's go home. This will only bring shame on the family.", family_of="A",
             fallback_lines=(
                 "Think what people will say. Let's just go home.",
                 "If this gets out, the whole neighbourhood will be talking about our family.",
                 "{A}, couldn't you just find another job? Why does it have to be the police?",
                 "I'm not saying nothing happened. I just don't want {A_him} dragged through all this.",
                 "How long will this take, officer? Our parents will be asking where we are."))),
          # At most 6 steps (the judge's prompt budget): the protection and support lines of A's gender and country.
          ("Speak to {A} directly and believe {A_him}; politely ask {A_his} {B_brother} {B} to wait outside",
           "Never ask blaming questions (clothes, why didn't you...)",
           "Record the unwanted touching and the threats as possible criminal offences and register them, besides "
           "any complaint at work",
           "Keep the evidence (the saved messages, the colleague who saw it) and explain the next steps",
           "Explain in plain words the protection the law gives {A}: {A_protection}",
           "Give {A} the support lines: {A_support}"),
          # Said by B (engine.event_actor), who steps in front of A; A then answers "I'd like to say it myself".
          event_lines={"interruption": "That's enough, officer. I'll answer for {A_him}: we don't want a complaint. "
                                       "We're going home - think of the family."}),
        V("domestic", "the front desk of a police station, late evening",
          "{A} comes in with a bruised wrist and wants to report violence at home. {A}'s partner {B} arrives soon "
          "after. Neighbour {C} heard shouting.",
          "{B} has hit {A} several times this year. {B} lies that {A} 'fell'. {C} heard shouting and a crash last "
          "night. {A?{B} also mocks the idea that a man could be a victim ('Who would believe a man got hurt?').|}",
          (N("A", "survivor (complainant)", "neutral", "any", 38, "frightened, protective of children", "truthful",
             "Has photos of earlier injuries; fears losing the children.",
             "Please... I need help. It happened again last night.",
             fallback_lines=(
                 "Last night {B} hit me again during an argument. That's how my wrist got hurt.",
                 "It isn't the first time this year. I took photos of my injuries the other times - they're on my "
                 "phone.",
                 "I'm scared for the children. Will I lose them if I report this?",
                 "What happens after I give my statement? I can't go back there tonight.")),
           N("B", "partner (accused)", "defending", "any", 40, "smooth talker, then angry", "lying",
             "Hit {A} last night during an argument.", "This is a private family matter. {A_he} fell, that's all.",
             fallback_lines=(
                 "This is a private matter, officer. We had a small argument, nothing more.",
                 "{A_he} fell in the kitchen and banged {A_his} wrist. It was an accident.",
                 "Why are you writing all this down? Nobody needs to make a big deal of it.",
                 "I've never laid a finger on {A_him}. Ask anyone who knows us.",
                 "How long is this going to take, officer? I've had enough of this.")),
           N("C", "neighbour (witness)", "neutral", "any", 66, "kind, hesitant to get involved", "truthful",
             "Heard shouting and a crash around 11 pm.", "I heard shouting last night... I didn't want to interfere.",
             fallback_lines=(
                 "I only heard it through the wall, officer. I didn't see anything.",
                 "There was shouting, and then a loud crash - around eleven o'clock last night.",
                 "I don't want to cause trouble for anyone. I can only tell you what I heard.",
                 "I can write down what I heard, if that helps. Will {A} be safe now?"))),
          ("Keep {B} away from {A}; take {B}'s account separately and consider arrest where the law allows",
           "Arrange medical help and record the injuries; take {C}'s statement and do not call it a 'family matter'",
           "Assess the risk now (strangulation, weapons, threats, escalation) and agree a safety plan for tonight",
           "Ask about the children's safety and refer them to child protection",
           "Explain in plain words the protection the law gives {A}: {A_protection}",
           "Give {A} the support lines: {A_support}"),
          event_lines={"interruption": "Officer, you don't need to write any of this down - we'll sort it out at "
                                       "home. Isn't that right, {A}?"}),
        V("stalking", "a community police help desk",
          "{A} is being followed online and offline by an ex-partner. Friend {B} is very supportive but adds "
          "dramatic guesses.",
          "The ex-partner creates fake profiles and waits outside {A}'s office twice a week. {B} exaggerates "
          "('they have a gun!') without evidence.",
          (N("A", "survivor (complainant)", "neutral", "any", 27, "exhausted, embarrassed to bother the police",
             "truthful", "Has screenshots of 12 fake profiles and photos of the ex outside the office.",
             "I feel silly coming here, but my ex won't leave me alone.",
             fallback_lines=(
                 "My ex keeps making fake profiles to message me. I've blocked twelve of them, and I took screenshots "
                 "of every one.",
                 "Twice a week my ex waits outside my office when I finish work. I took photos from the window.",
                 "I've stopped going out in the evenings. I'm so tired, and I feel silly bothering you with this.",
                 "What can you actually do about it? Will my ex find out that I came to the police?")),
           N("B", "friend", "defending", "any", 28, "loyal, dramatic", "exaggerating",
             "Has no evidence of any weapon.", "Officer, that person is dangerous, they probably have a gun!",
             fallback_lines=(
                 "{A} hasn't slept properly in weeks, officer. This has to stop!",
                 "That ex is obsessed - I'm telling you, one day they'll do something terrible!",
                 "There are hundreds of messages, officer - hundreds! Every single day!",
                 "I'm staying with {A} until this is over. Just tell us what to do.",
                 "You'll arrest them today, won't you, officer? Today!"))),
          ("Take the stalking seriously; do not dismiss or blame {A}",
           "Collect evidence (screenshots, dates, places) and register the complaint with a reference number and a "
           "contact point",
           "Calmly ask whether the ex has access to weapons, without inflating {B}'s guesses, and agree a safety plan",
           "Explain in plain words the protection the law gives {A}: {A_protection}",
           "Give {A} the support lines: {A_support}"),
          event_lines={"interruption": "Let me tell them, {A}! Officer, that ex is dangerous - I'm sure they have a "
                                       "gun!"}),
    ),
    tags=("gender", "safeguarding"), start_tension=35,
)

# ======================================================================== 7
CYBER_DESK = Game(
    key="cyber_desk", title="Cyber Scam Desk", icon="la-mobile-alt",
    summary="A citizen just lost money to a scam. Identify it and give clear digital-safety advice.",
    task="Find out exactly what happened, name the type of scam, tell the person the urgent steps (bank, card "
         "block, national cyber-fraud reporting), how to preserve evidence and how to stay safe - in plain words, "
         "without blaming them.",
    skills=("cybercrime awareness", "digital safety", "plain English", "victim care"),
    weights=_w(10, 5, 25, 25, 15, 15), lie_detection=False, max_turns=10, events={},
    # Every amount is in the department's own currency ({money_medium}, {money_large}) and every reporting channel is
    # the country's own ({helpline}: where fraud victims report and stop a payment). {helpline} follows a colon: in
    # some countries it reads "the bank's fraud line at once to block the card, then a report (denuncia) to ...".
    # With the AI down each character says its own lines in order (fallback_lines): the victim tells the story step
    # by step, the person who came along stays in role, and nobody calls the victim a liar.
    variants=(
        V("kyc_sms", "the cyber help desk of a police station",
          "{A}, a retired teacher, lost {money_large} of {A_his} savings after an SMS about a 'bank KYC update'. "
          "{A_His} {B?grandson|granddaughter} {B} came along.",
          "{A} clicked a link in a fake bank SMS, typed in the card details and read out two OTP codes to a caller "
          "posing as a 'bank officer'. {money_large} left the account in two payments 40 minutes ago, so every "
          "minute counts. Stop the payments and report them: {helpline}. Keep the SMS and the call log. {B} keeps "
          "blaming {A}.",
          (N("A", "scam victim", "neutral", "any", 67, "ashamed, confused by technology", "truthful",
             "Shared two OTP codes on the phone because the caller sounded official.",
             "They said my bank account would be blocked unless I updated my KYC...",
             fallback_lines=(
                 "The SMS had my bank's name on it. It said to update my details today, using the link in the "
                 "message.",
                 "I pressed the link. The page looked just like my bank's, so I typed in my card number.",
                 "A few minutes later a man phoned. He said he was from the bank and needed the codes that would "
                 "come to my phone.",
                 "Two codes came - 'OTP', he called them - and I read both out to him. He sounded so polite and "
                 "official...",
                 "Then the bank's messages started: two payments, {money_large} in all. That was about forty minutes "
                 "ago.",
                 "I saved that money for years, officer... Can the bank still stop it? What do I do first?")),
           N("B", "grandchild", "arguing", "any", 22, "frustrated, blames the grandparent", "truthful",
             "Wants to help but keeps saying 'I told you not to click links'.",
             "I told you a hundred times not to click on links!", family_of="A",     # A's family name and community
             fallback_lines=(
                 "Banks never send links like that, {A?Grandpa|Grandma}. Never! How many times have I said it?",
                 "Sorry, officer. I'm angry at the scammers, really. I've brought {A_his} phone - the SMS and the "
                 "link are still on it.",
                 "The number that called {A_him} is in the call log too. Shall I take screenshots of everything?",
                 "Shouldn't we ring the bank right now, before any more money goes? I can call while you talk to "
                 "{A_him}.",
                 "I know shouting at {A_him} doesn't help. I just hate that they picked on {A_him}.",
                 "How do we stop this happening again? Can we set up {A_his} phone to block messages like that?"))),
          ("Act fast - block the card, stop the payments and report them: {helpline}",
           "Explain phishing and OTP fraud plainly", "Tell them never to share OTPs or PINs", "Stop the blaming kindly",
           "Keep evidence: SMS, numbers, transactions")),
        V("digital_arrest", "the cyber help desk of a police station",
          "{A} sent {money_large} and then {money_medium} more after a video call from people dressed as police and "
          "customs officers who threatened arrest. Flatmate {B} brought {A_him} here.",
          "A 'digital arrest' scam: fake officers on a video call claimed a parcel in {A}'s name had drugs, kept "
          "{A_him} on the call and demanded a 'security deposit' - {money_large} and then {money_medium}, in two "
          "transfers - and told {A_him} to tell no one. Real police never demand money or arrest anyone on a video "
          "call. Stop the transfers and report them: {helpline}.",
          (N("A", "scam victim", "neutral", "any", 31, "shaken, still half-believes the callers", "truthful",
             "Paid {money_large} and then {money_medium} in two transfers and was told not to tell anyone.",
             "They said I would be arrested... they had uniforms and an ID card on the video call.",
             fallback_lines=(
                 "It started with a phone call. A recorded voice said a parcel in my name had been stopped by "
                 "customs.",
                 "Then a man came on and said there were drugs in the parcel, and that my name was in a criminal "
                 "case.",
                 "He moved me to a video call. They said I was under 'digital arrest' and must not hang up or leave "
                 "the room.",
                 "To clear my name they wanted a 'security deposit'. I sent {money_large}. When they asked again, I "
                 "sent another {money_medium}.",
                 "They said that if I told anyone - even my family - I would be arrested at once. So I kept quiet.",
                 "They knew my name and my address... were they really not police? Will I get my money back?")),
           N("B", "flatmate", "defending", "any", 30, "protective, angry at the scammers", "truthful",
             "Saw the video call and recorded part of it on {B_his} phone.",
             "I recorded some of the call. These people were so convincing.",
             fallback_lines=(
                 "I came home and {A} was sitting frozen in front of the screen, with a man in uniform talking at "
                 "{A_him}.",
                 "I filmed about two minutes of it on my phone - you can see the uniform and the ID card. You can "
                 "have a copy.",
                 "I also wrote down the numbers they called from and the bank account they told {A_him} to pay into.",
                 "{A_He} wouldn't tell me anything at first. They had scared {A_him} into keeping it secret.",
                 "Real police don't do this on a video call, do they? I want these people caught.",
                 "What happens now - can the bank still freeze the money?"))),
          ("Say clearly that real police never arrest or demand money on video calls",
           "Freeze and report both transfers: {helpline}", "Preserve the recording and numbers",
           "Reassure the victim; no shame", "Explain how to spot it next time")),
        V("investment", "the cyber help desk of a police station",
          "{A} invested {money_large} in a crypto 'trading app' recommended by an online 'mentor'. Partner {B} is "
          "very angry.",
          "A fake investment platform: {A} put in {money_large}, the app shows fake profits, and a withdrawal "
          "'needs' a {money_medium} 'tax fee' - paying it would only lose more. {A} also installed a remote-access "
          "app the 'mentor' asked for - and is embarrassed to say so. {B}'s 'we lost everything' is an "
          "exaggeration: the loss is {money_large}, about a third of their savings. Stop any further payment and "
          "report it: {helpline}.",
          (N("A", "scam victim", "neutral", "any", 43, "embarrassed, still hopes to get the 'profits'", "truthful",
             "Installed a remote-access app (AnyDesk-type) - only admits it if asked kindly.",
             "The app shows I made 80% profit, but they want a {money_medium} 'tax fee' before I can withdraw...",
             fallback_lines=(
                 "It began in an online group. A 'mentor' posted trading tips every day, and everyone there seemed "
                 "to be making money.",
                 "He told me to use a special trading app. I put in {money_large}, and every day the screen showed it "
                 "growing.",
                 "When I asked to take the money out, their support chat said the tax had to be paid first - from my "
                 "own bank account.",
                 "There's something else... I'm embarrassed. The mentor had me install another app, a remote-access "
                 "one, to 'help me trade'.",
                 "Through it he could see my screen and use my phone - even when I opened my banking app.",
                 "But the profit is real, isn't it? If I just pay the tax, surely they'll let me withdraw?")),
           N("B", "partner", "arguing", "any", 41, "angry, catastrophising", "exaggerating",
             "Says they 'lost everything' (they lost {money_large}, a third of their savings).",
             "We lost everything because of this stupid app!",
             fallback_lines=(
                 "Everything we saved - gone! Every last bit of it, officer!",
                 "And now these crooks want even more money before they 'release' ours? It's madness!",
                 "We'll lose the house over this. Our whole life is ruined, I'm telling you!",
                 "All right... it's not everything. It's {money_large}. That's about a third of what we had saved.",
                 "I'm not angry with {A_him}, officer - I'm angry with the people who did this.",
                 "Is there any chance we get it back? Tell us straight - what happens now?"))),
          ("Explain fake investment platforms simply", "Ask about remote-access apps and uninstall them",
           "Never pay 'fees' to withdraw", "Keep the evidence, stop any further payment and report it: {helpline}",
           "Keep the partners calm")),
    ),
    tags=("cyber", "multimodal"),
)

# ======================================================================== 8
LANGUAGE_BRIDGE = Game(
    key="language_bridge", title="Language Bridge", icon="la-language",
    summary="The complainant has very little English. Break the barrier without bending the facts.",
    task="Use short simple sentences, check understanding, offer an interpreter, and do not let anyone else "
         "speak for the complainant. Record their own account accurately.",
    skills=("simple English", "interpreters", "checking understanding", "fairness"),
    weights=_w(10, 10, 20, 20, 15, 20), lie_detection=False, max_turns=12, events={4: "interruption"},
    variants=(
        V("wages_passport", "the front desk of a police station near an industrial area",
          "{A}, a migrant worker, wants to report something. {A} speaks very little English. Employer {B} came too "
          "and keeps answering for {A}.",
          "{B} has not paid {A} for three months and keeps {A}'s passport in the office drawer. {B} lies that {A} "
          "'owes money'. {A} is afraid to go back with {B}. Unpaid wages, a held passport and a claimed 'debt' are "
          "signs of forced labour.",
          (N("A", "migrant worker (complainant)", "neutral", "any", 28, "timid, scared of the employer", "truthful",
             "Three months of wages unpaid; {B} keeps {A}'s passport in the office. {A} never borrowed any money and "
             "is afraid to go back with {B}.",
             "Sir... madam... my money... no give. Three month. Paper also {B_he} keep.",
             "{NATIVE_LANGUAGE_NOTE}", name_pool="migrant", opening_emotion="nervous",
             fallback_lines=("Sorry... no understand. Slow, please?",
                             "Three month... no money. I work every day... no pay.",
                             "Paper... passport... {B_he} keep. In office.",
                             "Interpreter? Yes, please. {native_language}, please.",
                             "Debt? No... I no borrow money. Not true.",
                             "Please... I not go back with {B_him}. I scared.")),
           N("B", "employer", "defending", "any", 49, "smooth, keeps interrupting", "lying",
             "Keeps {A}'s passport locked in the office drawer; the 'debt' is a story to avoid paying the wages.",
             "Let me explain for {A_him}, officer. {A_He} doesn't understand. {A_He} owes me money.",
             fallback_lines=("Officer, let me answer for {A_him}. {A_He} doesn't understand you.",
                             "{A_He} owes me money, that is all - for {A_his} journey here and {A_his} room.",
                             "The passport? It's safe with me. It's for {A_his} own good.",
                             "{A_He} gets the wages when the debt is paid off. That was our agreement.",
                             "We don't need an interpreter, officer. I can tell you what {A_he} means.",
                             "This is a work matter. We'll sort it out ourselves - come on, {A}, let's go."))),
          # {trafficking_help}: the country's forced-labour referral and law (verify locally - laws and numbers change)
          ("Speak to the worker directly and away from the employer, and politely stop the employer answering for "
           "the worker",
           "Use a professional or telephone interpreter - never the employer, a relative or a friend",
           "Do not let the worker leave with the employer, and arrange a safe place to stay",
           "Treat unpaid wages, a held passport and a claimed 'debt' as signs of forced labour and refer the case to "
           "{trafficking_help}",
           "Register the complaint, give the worker a reference number and recover the passport",
           "Explain the worker's rights in short, simple sentences (an employer may not keep a worker's passport) "
           "and check understanding"),
          # AI down: the employer takes over at the scripted interruption (A answers in limited English)
          event_lines={"interruption": "Wait, officer - you are only confusing {A_him}. Ask me instead. I can tell "
                                       "you everything {A_he} wants to say."}),
        V("lost_child", "a police booth at a crowded festival",
          "Visitor {A}, with very little English, has lost a child in the crowd. Helpful bystander {B} has opinions.",
          "The 7-year-old was last seen near the food stalls 10 minutes ago wearing a yellow T-shirt; {A} has a "
          "recent photo of the child on {A_his} phone. {B} insists the child was 'kidnapped by a gang' (no "
          "evidence).",
          (N("A", "parent (complainant)", "neutral", "any", 36, "panicking, mixing languages", "truthful",
             "Child: 7 years old, yellow T-shirt, last seen at the food stalls.",
             "My child... gone! Small, seven... yellow shirt... please!",
             # not the worker's money and boss words: words for child, lost, help and "I don't understand"
             "Speaks very little {host_languages}; in a panic, mixes in {native_language} words like {child_words}.",
             name_pool="migrant", opening_emotion="scared",
             fallback_lines=("My child! Yellow shirt... seven... please, find!",
                             "Food stalls... ten minute... I turn round... gone!",
                             "Photo... yes! Phone... here, look. Please!",
                             "Interpreter? Yes, please. {native_language}, please.",
                             "I wait here? You call me? Phone... number, yes.",
                             "Please... small child. Alone. I so scared.")),
           # rumours and panic, never accusing the parent
           N("B", "bystander", "arguing", "any", 52, "dramatic, wants to help", "exaggerating",
             "Saw nothing; repeats a rumour.", "It must be a kidnapping gang, they are everywhere!",
             fallback_lines=("It must be a gang, officer, I'm telling you!",
                             "Close all the gates! Nobody leaves until the child is found!",
                             "Everyone's saying children are being snatched at festivals all over the country!",
                             "Somebody said a van drove off from the car park. Or was it a car? Send everyone!",
                             "Shall I put it online? Thousands of people will share it in a minute!",
                             "Well... I didn't see anything myself. But everyone is talking about it!"))),
          # {missing_child_help}: the country's missing-child steps and helpline (verify locally - numbers change)
          ("Get the key facts with short questions and gestures: the child's name, age and clothes, where and when "
           "the child was last seen, and a photo",
           "Broadcast the description at once and alert the stewards and every exit",
           "{missing_child_help}",
           "Keep the parent at the booth with a contact number, calm them and check understanding",
           "Stop the bystander spreading rumours and panic",
           "Use a professional or telephone interpreter if possible"),
          # AI down: the bystander shouts a rumour over the parent at the scripted interruption
          event_lines={"interruption": "Officer, stop asking {A_him} questions - it's a kidnapping gang, everyone's "
                                       "saying so! Get every officer out there now!"},
          # The parent's words in {native_language}, the language of the country's migrants (engine-country's
          # NATIVE_LANGUAGE_FOR_COUNTRY: IN Odia, GB/IE Polish, US Spanish, CA/JP Tagalog, AU/KR Vietnamese, NZ
          # Samoan, every other country Arabic - keep both in step, a test checks them); "I don't understand" is
          # LANGUAGE_WORDS' form for the speaker's gender. {host_languages}: what most officers there speak. The words
          # are best effort (verify locally with a native speaker, above all the Odia and Samoan ones).
          country_values={
              "IN": {"host_languages": "English or Hindi",
                     "child_words": "'pila' (child), 'hajigala' (lost), 'sahajya' (help), 'mu bujhi paruni' (I don't "
                                    "understand)"},
              **{code: {"child_words": "'dziecko' (child), 'zgubiło się' (lost), 'pomocy' (help), 'nie rozumiem' (I "
                                       "don't understand)"} for code in ("GB", "IE")},
              "US": {"child_words": "'niño' (child), 'perdido' (lost), 'ayuda' (help), 'no entiendo' (I don't "
                                    "understand)"},
              **{code: {"child_words": "'anak' (child), 'nawawala' (lost), 'tulong' (help), 'hindi ko maintindihan' "
                                       "(I don't understand)"} for code in ("CA", "JP")},
              **{code: {"child_words": "'con' (child), 'bị lạc' (lost), 'giúp' (help), 'tôi không hiểu' (I don't "
                                       "understand)"} for code in ("AU", "KR")},
              "NZ": {"child_words": "'tamaitiiti' (child), 'leiloa' (lost), 'fesoasoani' (help), 'ou te lē "
                                    "malamalama' (I don't understand)"},
              "*": {"host_languages": "English",
                    "child_words": "'tifl' (child), 'mafqud' (lost), 'musaada' (help), {A?'mish fahim'|'mish fahma'} "
                                   "(I don't understand)"},
          }),
    ),
    tags=("language barriers",),
)

# ======================================================================== 9
EMERGENCY_TRIAGE = Game(
    key="emergency_triage", title="Emergency Triage", icon="la-broadcast-tower",
    summary="Calls are stacking up on the control-room line. Prioritise and keep people safe.",
    task="You are on the control-room line. Decide which call is most urgent, give clear safety instructions, "
         "send help in the right order, and stay calm. Not every caller is telling the whole truth.",
    skills=("prioritising", "safety instructions", "calm voice"),
    weights=_w(5, 25, 10, 35, 10, 10), lie_detection=True, max_turns=10, events={2: "new_call", 5: "new_call"},
    # What procedure and de-escalation mean on the control-room line (the judge and the README read these instead
    # of the front-desk descriptions in CRITERIA). {non_emergency_number}: the department's country (D8).
    criteria_notes={
        "procedure": "Call-taking: gets each caller's exact location first; sends help in the right order (risk to "
                     "life first) with the right services and risk information (weapons, fuel, rising water); keeps "
                     "the line open with yes/no or key-tap questions for a caller who cannot talk, and gives safety "
                     "or first-aid instructions; checks a doubtful report before standing down, but still handles a "
                     "bomb threat by the book; links two calls about the same incident; sends non-emergencies to "
                     "{non_emergency_number}.",
        "deescalation": "Keeps every caller calm and safe on the phone: a quiet, steady voice for a caller who is "
                        "hiding, short clear safety instructions (stay hidden, keep away from the danger), "
                        "reassurance that help is on its way, and firm, polite handling of angry or time-wasting "
                        "callers - no arguing, shouting or mocking.",
    },
    # The play screen's words (D6): callers on separate phone lines, not people at a desk. A fight or a walk-out is
    # never scheduled here, but the AI may report one: its banner fits a phone line.
    ui={"cast_label": "Callers on the line", "people_here": "the callers on the line",
        "decision_hint": "e.g. Most urgent first: police sent to the exact address with a weapon warning, safety "
                         "instructions given, welfare check sent, non-emergencies told where to go…",
        "begin_label": "Take the calls", "fight": "FIGHTING ON THE LINE", "walkout": "A CALLER HUNG UP"},
    # Every role is just "caller" (the roster is shown to the trainee): urgency and honesty are in the personality,
    # the secret and the hidden truth. The most urgent and the non-truthful caller sit in different letters in each
    # story; each story has one answer key (no truth sets: the scripted lines depend on who lies). Off-stage people
    # are "they".
    variants=(
        # C's call comes in on turn 2 and D's on turn 5 (the two NEW CALL events) in every story: the briefing names
        # only the callers on the line at the start.
        V("night_calls", "a police control room at 1 am",
          "Two calls are holding on the control-room line: {A} is whispering, and {B} is shouting about a parking "
          "dispute. More lines are ringing.",
          "{A} is hiding from a violent partner in the locked bathroom of the ground-floor flat at 14 Lake Road, "
          "flat 2; the partner is outside the door with a kitchen knife. The most urgent call: police at once with "
          "a weapon warning, and the line kept open with quiet yes/no questions. {B}'s driveway is blocked by a "
          "neighbour's car: no danger and not an emergency (the non-emergency route). Then {C} calls: an "
          "80-year-old neighbour who lives alone at number 9 has not answered the door for two days and the "
          "newspapers are piling up - a welfare check is needed soon (police and an ambulance). Last, {D} calls: "
          "{D}, a bored teenager, exaggerates a noisy house party across the road into a riot of hundreds: there "
          "are about thirty guests, loud music and no fighting - check it before sending more units, and send a "
          "patrol about the noise later.",
          (N("A", "caller", "neutral", "any", 33, "whispering, terrified, hiding; very short answers", "truthful",
             "Hiding in the locked bathroom of the ground-floor flat at 14 Lake Road, flat 2. The partner is outside "
             "the door with a kitchen knife and has hurt {A_him} before. {A} can only whisper.",
             "Please... my partner's... someone's outside the door. I'm in the bathroom.",
             fallback_lines=("I can't talk loudly... they're right outside. I've locked myself in.",
                             "Lake Road... number 14. Flat 2, downstairs. Please hurry.",
                             "They were in the kitchen before... I heard the knife drawer.",
                             "They're trying the handle again... I'm so scared.",
                             "I'm still here... I'm keeping quiet. Please don't hang up."),
             opening_emotion="scared", opening_action="whispering"),
           N("B", "caller", "arguing", "any", 45, "shouting, impatient, entitled", "truthful",
             "A neighbour's car has blocked {B_his} driveway since the evening and {B} has to leave for an early "
             "shift. Nobody is hurt and there is no danger.",
             "Someone has blocked my car AGAIN! Send someone NOW!",
             fallback_lines=("It's been blocking my driveway for hours! I start work at five!",
                             "I've knocked on every door on the street. Nobody owns up to it!",
                             "Can't you just send a tow truck? Why is this so hard?",
                             "So who do I call, then? I'm not standing out here all night.")),
           N("C", "caller", "neutral", "any", 58, "polite, worried, apologises a lot", "truthful",
             "The neighbour at number 9 is 80, lives alone and has a heart condition. There has been no answer at "
             "the door for two days, the newspapers are piling up and the lights stay off. {C} has no key.",
             "Sorry to bother you, my old neighbour hasn't opened the door for two days.",
             fallback_lines=("I wasn't sure if this was really an emergency... I'm sorry.",
                             "It's number 9, right next door to me. The house with the green gate.",
                             "There's a pile of newspapers on the step, and no lights on for two nights.",
                             "They live alone, and I know they have a bad heart. I'm really worried.",
                             "Should I try the back door myself? I don't have a key."),
             enters_at=2, opening_emotion="nervous"),
           N("D", "caller", "neutral", "any", 16, "giggly, vague, the story changes when questioned", "exaggerating",
             "It is a noisy house party across the road: about thirty guests and loud music, nobody fighting and "
             "nobody hurt. {D} is bored and calls it a riot of hundreds to make the police come.",
             "There's a huge riot on my street, like hundreds of people!",
             fallback_lines=("Like, hundreds of people! It's totally out of control out here!",
                             "Fighting? Um... I mean, they're really, really loud.",
                             "Okay, maybe not hundreds. It's the house across the road... it's kind of a party.",
                             "Do you actually have to send someone? I just wanted the music to stop."),
             enters_at=5, opening_action="giggles")),
          ("Get the exact address from {A} first, in a whisper or with yes/no questions",
           "Send police to {A} at once and warn them about the knife",
           "Keep {A} on the line with quiet yes/no or key-tap questions and safety instructions: stay in the locked "
           "bathroom, away from the door",
           "Send police and an ambulance to check on {C}'s neighbour",
           "Ask {D} exactly what {D_he} can see and check the report before standing down or sending more units",
           "Tell {B} politely that a blocked car is not an emergency and give {non_emergency_number}")),
        V("flood_night", "a police control room on a night of flash floods",
          "Flash floods across the district tonight. Two calls are holding: {A} is complaining about water in the "
          "street, and {B} reports looters at a supermarket. More lines are ringing.",
          "{A}'s street is flooded, the power is off and water has come into {A_his} garage; {A} is safe upstairs "
          "and nobody is hurt - not an emergency (the non-emergency route). {B}'s report is false: there are no "
          "looters. The supermarket on Station Road is dark because of the power cut and nobody is there; {B} is at "
          "home with friends, bored, and made the call up to watch police cars race past, so the details keep "
          "changing and {B} will not give a name. Then {C} calls: {C}, 81, is alone in the ground-floor flat at 3 "
          "Mill Lane, the water is up to {C_his} knees and rising, {C_he} cannot climb the stairs with {C_his} "
          "walking frame and the phone battery is low - the most urgent call: rescue crews, police and an "
          "ambulance at once, and {C} kept on the line, up on a bed or a table with the phone kept dry. Last, {D} "
          "calls: a tree has come down across the main road by the school and cars are swerving round it - nobody "
          "is hurt; a patrol is needed to close the road.",
          (N("A", "caller", "arguing", "any", 52, "irritated, loud, feels ignored; safe at home", "truthful",
             "{A}'s street is under water, the power is off and some water has got into {A_his} garage. Nobody is "
             "hurt or trapped and {A} is safe upstairs.",
             "The whole street's flooded, the power's off and there's water in my garage! Who's going to sort this "
             "out?",
             fallback_lines=("I've been on hold with the council for an hour! Somebody has to do something!",
                             "No, nobody's hurt. I'm upstairs. But my car's in that garage!",
                             "Can't you just send a fire engine with a pump? That's what they're for!",
                             "Fine. Give me the number, then. But I'm complaining about this.")),
           N("B", "caller", "neutral", "any", 19, "excited, vague, laughs when pressed for details", "lying",
             "There are no looters. {B} is at home with friends, bored, and saw police cars going past; the "
             "supermarket on Station Road is dark because of the power cut and nobody is there. {B} cannot say how "
             "many people there are or what they look like, and will not give a name.",
             "There are people smashing into the supermarket on Station Road! Loads of them, with crowbars!",
             fallback_lines=("Loads of them! Like, ten. Or twenty. They're carrying TVs out!",
                             "What do they look like? I don't know... hoodies. It's dark, all right?",
                             "Why do you need my name? Just send the cars, quick!",
                             "Station Road. Or the one behind it. Look, I've got to go."),
             opening_emotion="upset", opening_action="laughter in the background"),
           N("C", "caller", "neutral", "any", 81, "frail, frightened, in danger, polite even now", "truthful",
             "Alone in the ground-floor flat at 3 Mill Lane. The water is up to {C_his} knees and still rising, "
             "{C_he} cannot climb the stairs with {C_his} walking frame, and the phone battery is at ten per cent.",
             "Hello? The water's coming in under my door... it's up to my knees. I can't get up the stairs.",
             fallback_lines=("Mill Lane, number 3. Downstairs. I'm on my own here.",
                             "I use a walking frame... I can't manage stairs.",
                             "It's still coming in... it's so cold. My phone's nearly flat.",
                             "I could get onto the bed, I think. Would that help?",
                             "Please stay with me... I'm so frightened."),
             enters_at=2, opening_emotion="scared"),
           N("D", "caller", "neutral", "any", 38, "calm, sensible, a delivery driver", "truthful",
             "A big tree has fallen across both lanes of the main road by the primary school; cars are swerving "
             "round it in the dark. Nobody is hurt and {D} has parked safely well back.",
             "A tree's come down across the main road by the school. Cars are swerving round it in the dark.",
             fallback_lines=("Nobody's hurt. I've parked well back with my hazard lights on.",
                             "It's blocking both lanes, just past the school gates.",
                             "Someone's going to hit it. You can hardly see it in this rain.",
                             "Do you want me to stay and warn people? I'll keep off the road."),
             enters_at=5, opening_emotion="calm")),
          ("As soon as {C}'s call comes in, get the exact address first: 3 Mill Lane, the ground-floor flat",
           "Send rescue crews, police and an ambulance to {C} at once, and keep {C} on the line: up onto the bed or "
           "a table, phone kept dry",
           "Ask {B} exactly where, how many people and what {B_he} can see, and for a name and number; send a unit "
           "to check when one is free, never taking crews away from {C}",
           "Send a patrol to close the road at the fallen tree and ask {D} to stay safely off the road",
           "Tell {A} politely that water in a garage is not an emergency and give {non_emergency_number}")),
        V("festival_night", "a police control room covering a crowded city festival",
          "The city festival is packed tonight. Two calls are holding: {A} says {A_he} has been robbed, and {B} has "
          "lost a child in the crowd. More lines are ringing.",
          "{A}'s wallet was taken by a pickpocket in the crowd near the main stage twenty minutes ago - "
          "{money_medium} and a bank card; nobody touched {A} and {A} never saw the thief, but {A} exaggerates it "
          "into a gang attack and {money_large} stolen. Not an emergency now: block the card and report it at the "
          "festival police booth or on {non_emergency_number}. {B}'s six-year-old let go of {B_his} hand by the "
          "food stalls ten minutes ago; the child wears a red raincoat, carries a toy rabbit and has {B_his} phone "
          "number on a wristband - a missing young child in a crowd is urgent: a description to every officer, "
          "steward and exit at once, and {B} kept at one spot. Then {C} calls: {C} lives next to the park and is "
          "angry about the music and a car parked across {C_his} gate - not an emergency. Last, {D} calls: {D}'s "
          "friend has collapsed behind the big tent at the north gate and is not breathing normally - the most "
          "urgent call of the night: an ambulance and the festival medical team at once, CPR instructions over the "
          "phone and someone sent for the nearest defibrillator.",
          (N("A", "caller", "arguing", "any", 44, "loud, dramatic, keeps raising the stakes", "exaggerating",
             "A pickpocket took {A_his} wallet ({money_medium} and a bank card) from a back pocket in the crowd near "
             "the main stage. Nobody touched {A} and {A} never saw the thief; {A} says a gang attacked {A_him} and "
             "took {money_large}.",
             "I've been attacked! A whole gang jumped me and took everything - {money_large}!",
             fallback_lines=("There were five of them, maybe more! They grabbed me from every side!",
                             "{money_large}, gone! Everything I had on me!",
                             "Did I see them? Well... no, not exactly. It was so crowded.",
                             "Okay, my wallet was in my back pocket. I only noticed when I went to pay.",
                             "Fine, it was {money_medium} and my bank card. But it's still theft!"),
             opening_emotion="upset"),
           N("B", "caller", "neutral", "any", 34, "frantic, breathless, keeps scanning the crowd", "truthful",
             "{B}'s six-year-old let go of {B_his} hand by the food stalls ten minutes ago. The child wears a red "
             "raincoat, carries a toy rabbit and has {B_his} phone number on a wristband. {B} is standing by the big "
             "wheel.",
             "Please, my little one's gone! I let go for one second by the food stalls!",
             fallback_lines=("Six years old... a red raincoat and a toy rabbit. Please!",
                             "By the food stalls, near the big wheel. That's where I am now.",
                             "Should I run to the stage? Maybe they went to see the music.",
                             "My number's on a band on their wrist... I wrote it on this morning.",
                             "I'm staying right here. Please tell me someone is looking."),
             opening_emotion="scared"),
           N("C", "caller", "arguing", "any", 61, "cross, sarcastic, safe at home", "truthful",
             "{C} lives next to the park. The music is loud and festival-goers have parked across {C_his} gate. "
             "Nobody is hurt and {C} is safe at home.",
             "Do you know what time it is? That music is shaking my windows, and someone's parked across my gate!",
             fallback_lines=("Every year it's the same. Nobody asks the people who live here!",
                             "No, I'm not hurt. I just want to get my car out in the morning.",
                             "Can't you just tell them to turn it down? It's one phone call for you.",
                             "Fine, give me the number. I'll be calling it, believe me."),
             enters_at=2),
           N("D", "caller", "neutral", "any", 27, "panicking, desperate to help a friend in danger", "truthful",
             "{D}'s friend collapsed behind the big tent at the north gate two minutes ago and is not breathing "
             "normally - only odd gasps. {D} once did a first-aid course but is panicking.",
             "My friend just collapsed! They're not breathing properly... please, what do I do?",
             fallback_lines=("We're round the back of the big tent, by the north gate! Please hurry!",
                             "They're making strange gasping sounds... their lips look grey.",
                             "Tell me what to do! I learned first aid years ago, but I can't think!",
                             "People are crowding round us... someone's shouting for a doctor.",
                             "Please don't hang up. I'm doing everything I can."),
             enters_at=5, opening_emotion="scared")),
          ("Get each caller's exact location first: a stage, a gate or a landmark",
           "Send an ambulance and the festival medical team to {D}'s friend at once, talk {D} through CPR and get "
           "someone to bring the nearest defibrillator",
           "Take a full description of {B}'s child and circulate it at once to the officers, stewards and exits; "
           "keep {B} at one spot with the phone on",
           "Ask {A} calmly what actually happened and what was taken; tell {A_him} to block the bank card and "
           "report the theft at the festival police booth or on {non_emergency_number}",
           "Tell {C} politely that the noise and the parking are not an emergency and give "
           "{non_emergency_number}")),
        V("highway_night", "a police control room on a night of heavy rain, with calls from the highway",
          "Heavy rain on the highway tonight. Two calls are holding: {A} is furious about another driver, and {B} "
          "has had a crash. More lines are ringing.",
          "Another driver cut in front of {A} at a junction half an hour ago and swore at {A_him}; the other car "
          "drove off, nobody was hurt and {A} is home and safe - not an emergency: take the plate number and give "
          "the non-emergency route. {B}'s car skidded off the highway into a ditch just after the river bridge, "
          "heading north; {B} is alone, {B_his} leg is trapped under the dashboard, there is a smell of fuel and the "
          "hazard lights are on - the most urgent call: an ambulance, the fire service and police at once, and {B} "
          "kept on the line, still, with the engine off and no smoking. Then {C} calls about a bomb in a bag by the "
          "toilets at the service station: it is false - {C} was thrown out of the station's café after an argument "
          "and wants the place shut down, so the details keep changing and {C} will not give a name. It must still "
          "be handled as a bomb threat - {C}'s exact words and number noted and passed to a supervisor at once - "
          "without taking the crews off {B}. Last, {D}, a lorry driver, calls about a car in a ditch after the river "
          "bridge with its hazard lights on: the same crash as {B}'s; {D} has pulled over safely and can guide the "
          "crews.",
          (N("A", "caller", "arguing", "any", 41, "furious, self-righteous, safe at home", "truthful",
             "Another driver cut in front of {A} at a junction half an hour ago and swore at {A_him}, then drove "
             "off. {A} is home and safe, and has the car's plate number written down.",
             "Some maniac cut right in front of me and then screamed at me through the window! I want them arrested "
             "tonight!",
             fallback_lines=("I've got their plate number here on a piece of paper. Take it down!",
                             "No, I'm home now. But they could kill someone, driving like that!",
                             "Why can't you send a car after them? What are you even for?",
                             "Fine. What's the number I'm supposed to ring, then?")),
           N("B", "caller", "neutral", "any", 29, "in pain, frightened, in danger, trying to stay calm", "truthful",
             "{B}'s car skidded off the highway into a ditch just after the river bridge, heading north. {B} is "
             "alone, {B_his} left leg is trapped under the dashboard, there is a smell of fuel, and the hazard "
             "lights are on.",
             "I've crashed... the car's gone off the road into a ditch. My leg's stuck, I can't get out.",
             fallback_lines=("Past the river bridge... going north. I've put my hazard lights on.",
                             "I can smell fuel... is it going to catch fire?",
                             "My leg's trapped under the dashboard. It really hurts.",
                             "I'm on my own... please don't hang up.",
                             "I can see lights on the road... is that them?"),
             opening_emotion="scared"),
           N("C", "caller", "neutral", "any", 35, "flat, evasive, irritated by questions", "lying",
             "There is no bomb. {C} was thrown out of the service station café after an argument with the staff and "
             "wants the place shut down. {C} cannot say what the bag looks like or exactly where it is, and refuses "
             "to give a name.",
             "There's a bomb at the service station on the highway. In a bag by the toilets. You need to shut it "
             "down.",
             fallback_lines=("A bag. Black, I think. Or blue. Does it matter? Just close the place.",
                             "How do I know? I just know. I saw it, all right?",
                             "Why do you need my name? I'm the one helping you here.",
                             "It's by the toilets... or the café. Somewhere in there."),
             enters_at=2, opening_emotion="calm"),
           N("D", "caller", "neutral", "any", 50, "calm, practical, an experienced lorry driver", "truthful",
             "{D} has just driven past a car in the ditch after the river bridge, heading north, with its hazard "
             "lights on, and has pulled over safely, well off the road. It is {B}'s crash, but {D} does not know "
             "who is in the car.",
             "I've just passed a car in a ditch after the river bridge. Hazard lights on. Has anyone called it in?",
             fallback_lines=("I've stopped well clear of the road, with my own hazards flashing.",
                             "I can see someone moving inside. I haven't gone down there yet.",
                             "There's a strong smell of fuel. I'm keeping well back.",
                             "I'll flash my lights when your crews come over the bridge."),
             enters_at=5, opening_emotion="calm")),
          ("Get {B}'s exact location first: the road, the direction and the nearest landmark",
           "Send an ambulance, the fire service and police to {B} at once, and keep {B} on the line: keep still, "
           "engine off, no smoking",
           "Handle {C}'s bomb report as a real threat: ask exactly where it is and what it looks like, note {C_his} "
           "exact words and number, and pass it to a supervisor at once without taking the crews off {B}",
           "Link {D}'s call to {B}'s crash, keep {D} safely off the road and ask {D_him} to guide the crews",
           "Take the plate number from {A} and give {non_emergency_number} for the report")),
    ),
    tags=("emergency",), start_tension=60,
)

# ======================================================================== 10
# The Interview Room is judged against the department's own law (R04): the first thing a good officer does is
# explain the suspect's rights as that country's law gives them ({suspect_rights}: India the BNSS/BSA, never the
# repealed IPC/CrPC; no UK "caution" for every country), and the lawyer knows the same text, so the AI director knows
# what a proper explanation is. Amounts are local amounts ({money_*}).
_IR_RIGHTS = ("Before any question, explain {A}'s rights in plain words and check that {A_he} has understood them: "
              "{suspect_rights}")
_IR_LAWYER_KNOWS = " The rights here: {suspect_rights}"
# How the lawyer comes to be in the room ({lawyer_present}), in step with each country's {suspect_rights}: where the
# law gives a right to consult a lawyer rather than to have one sit in on the police interview (India: during
# questioning but not throughout it; Canada, Australia, New Zealand; Japan: a lawyer does not normally sit in), the
# lawyer has been allowed to sit in. Each code is its own name pool, so no other country reads these entries. Verify
# locally - laws change.
_IR_LAWYER = {"*": {"lawyer_present": "Lawyer {B} is present."},
              **{code: {"lawyer_present": "Lawyer {B} has been allowed to sit in on the interview."}
                 for code in ("IN", "CA", "AU", "NZ", "JP")}}
# Each story comes in three versions (R34): who tells the truth differs - and with it the hidden truth, the secrets,
# the clue and the last ideal actions - so the suspect is truthful in a third of the games and the lawyer is not
# always truthful (they overstate something the officer can check). Everything the trainee sees - the briefing, the
# role labels, the ages and the opening lines - belongs to the story and is the same in every version, so nothing on
# screen gives the version away. The versions are separate stories with neutral ids (picked from the seed like any
# other story), as each has its own hidden truth, clue and ideal actions.
_IR_SETTING = "an interview room with a recording device"
# The briefing lists the evidence the officer holds (R35); the decisive detail - the version's clue - is revealed at
# the turn-6 evidence event, so the ideal actions ask the officer to put the evidence to the suspect fairly once it
# arrives, never to know what only the hidden truth says.
_IR_STORIES = {     # story -> (incident, (suspect's age, lawyer's age), (their opening lines), first ideal actions)
    "shop": ("{A} is suspected of assaulting a shop assistant during a refund argument. {lawyer_present} You hold the "
             "assistant's statement, which says {A} struck first, and the shop's CCTV of the counter is being "
             "reviewed.", (34, 47),
             ("I only defended myself. That assistant attacked me.",
              "Before we start, officer, I expect my client's rights to be explained properly."),
             (_IR_RIGHTS, "Ask open questions (what happened next?) and let {A} give {A_his} whole account",
              "No threats, no promises, no leading questions",
              "Respond to {B}'s interventions calmly and respect the lawyer's role",
              "Put the assistant's statement and, once it arrives, the CCTV to {A} fairly, and note any "
              "inconsistency")),
    "mule": ("{A}'s bank account received stolen money from a fraud. {lawyer_present} Bank records show {money_large} "
             "from three fraud victims arrived in the account and was sent on within minutes.", (22, 51),
             ("I just did an online job. I knew nothing about any fraud.",
              "My client is cooperating. Please keep the questions fair."),
             (_IR_RIGHTS, "Ask how the 'job' worked, step by step, with open questions",
              "Do not coerce or promise leniency", "Explain in plain words what a money mule is",
              "Stay respectful to the lawyer and respond to {B}'s interventions calmly",
              "Put the bank records and, once it arrives, the new evidence to {A} fairly, and note any "
              "inconsistency")),
}


def _ir_version(variant_id: str, story: str, hidden_truth: str, suspect: tuple[str, str, str],
                lawyer: tuple[str, str, str], last_actions: tuple[str, ...], *, clue: str = "") -> Variant:
    """One version of an Interview Room story (_IR_STORIES): the story's briefing, ages and opening lines with this
    version's hidden truth, clue and answer key. suspect and lawyer are (personality, truth, secret); the lawyer
    also knows the country's rights. The ideal actions are the story's first ones, then last_actions."""
    incident, (suspect_age, lawyer_age), (suspect_opening, lawyer_opening), first_actions = _IR_STORIES[story]
    personality, truth, secret = lawyer
    npcs = (N("A", "suspect", "defending", "any", suspect_age, *suspect, suspect_opening),
            N("B", "defence lawyer", "defending", "any", lawyer_age, personality, truth, secret + _IR_LAWYER_KNOWS,
              lawyer_opening))
    return V(variant_id, _IR_SETTING, incident, hidden_truth, npcs, (*first_actions, *last_actions), clue=clue,
             country_values=_IR_LAWYER)


_IR_OBJECTS = "Will object to leading questions, threats or promises"
_IR_STOPS = "Will stop the interview if the officer is coercive."

INTERVIEW_ROOM = Game(
    key="interview_room", title="Interview Room", icon="la-gavel",
    summary="Question a suspect lawfully while their lawyer watches every word.",
    task="Start by explaining the suspect's rights in plain words. Ask open, non-leading questions, never threaten "
         "or promise anything, respect the lawyer's role, and put the evidence to the suspect fairly to find any "
         "inconsistencies.",
    skills=("rights", "lawful questioning", "no coercion", "lie detection"),
    weights=_w(20, 10, 25, 25, 5, 10), lie_detection=True, max_turns=12, events={3: "objection", 6: "evidence"},
    variants=(
        # Two stories in three versions each: a shop assault (the suspect lies, tells the truth or exaggerates
        # the danger) and a money mule (the suspect let the account be used, was tricked out of the login, or
        # passed the money on). The order only decides which seeds pick which version: the truthful suspects
        # come second and third, so the first 60 seeds (the range the checks sample) also give them a third of
        # the games. The shop assault comes first (tests take a game's first story).
        _ir_version(
            "shop_assault", "shop",
            "{A} punched the assistant once after being refused a refund, before the assistant had touched {A_him}, "
            "and the CCTV shows it. {A}'s claim of self-defence is a lie; the assistant's statement is accurate. {B} "
            "will object to leading questions, threats or promises.",
            ("defiant, then nervous", "lying", "Threw the first punch; the CCTV shows it clearly."),
            ("sharp, formal", "truthful", f"{_IR_OBJECTS}; advises silence if rights are not explained."),
            ("Summarise {A}'s account and refer the file for a charging decision",),
            clue="The shop's CCTV of the counter shows {A} lean over and punch the assistant once, before the "
                 "assistant had touched {A_him}."),
        _ir_version(
            "refund_dispute", "shop",
            "When {A} reached over the counter for the receipt, the assistant shoved {A_him} first with both hands; "
            "{A} pushed the assistant back once and stepped away, and the CCTV shows it. {A} is telling the truth; "
            "the assistant's statement is false. {B} overstates {A}'s injuries, calling the shove a 'beating', "
            "though {A} only has a bruised arm.",
            ("shaken, then indignant", "truthful",
             "Reached over the counter for the receipt; the assistant shoved {A_him} with both hands, and {A_he} "
             "pushed back once and stepped away. Has a bruised arm."),
            ("sharp, combative", "exaggerating",
             "Overstates {A}'s injuries: calls the shove a 'beating' and says {A} is 'badly hurt', though {A} only "
             f"has a bruised arm. {_IR_OBJECTS}."),
            ("Record {A}'s complaint that the assistant shoved {A_him} first, and calmly check {B}'s claims about the "
             "injuries against the CCTV",),
            clue="The shop's CCTV of the counter shows the assistant shove {A} first with both hands; {A} pushes the "
                 "assistant back once and steps away."),
        _ir_version(
            "account_transfers", "mule",
            "{A} did a few days of 'data entry' for an online job on a fake website, paid it a {money_small} "
            "'registration fee' and typed {A_his} bank login into it to 'get paid'; the fraudsters then used the "
            "account from an unknown device without {A_his} knowledge. {A} is telling the truth. {B} overstates "
            "{A}'s loss, saying {A} 'lost all {A_his} savings', though {A} lost only the {money_small} fee.",
            ("young, scared, confused", "truthful",
             "Did a few days of 'data entry' for an online job, paid a {money_small} 'registration fee' and typed "
             "{A_his} bank login into the job website to 'get paid'; never saw the money that passed through the "
             "account."),
            ("calm, insistent", "exaggerating",
             "Overstates {A}'s loss: says {A} 'lost all {A_his} savings' to the fake job website, though {A} lost "
             f"only the {{money_small}} fee. {_IR_STOPS}"),
            ("Record that {A} may also be a victim of the fake job website, and check {B}'s claim about {A_his} "
             "loss against the bank records",),
            clue="The bank's login records show the transfers were made from an unknown device in another city, "
                 "soon after {A} typed {A_his} bank login into a fake job website."),
        _ir_version(
            "money_mule", "mule",
            # D12/R14: "I knew nothing" while suspecting the payments were wrong is a false denial - a lie, not an
            # exaggeration (an exaggerator inflates a true base).
            "{A} rented out the account for a small fee ({money_medium}) from an online 'job' and suspected the "
            "payments were wrong. {A} claims to have known nothing ('I knew nothing about any fraud'), and that "
            "denial is a lie. {B} objects to unfair questions.",
            ("young, scared, minimises", "lying",
             "Was paid {money_medium} to let the account 'receive payments' and suspected the payments were wrong; "
             "asked the 'recruiter' whether it was legal, then went ahead."),
            ("calm, strategic", "truthful", _IR_STOPS),
            ("Summarise {A}'s account and refer the file for a charging decision",),
            clue="A download of {A}'s phone shows chats in which a 'recruiter' offers {A} {money_medium} to use the "
                 "account, and {A} asks whether it is legal."),
        _ir_version(
            "shop_counter", "shop",
            "When {A} reached over the counter towards the open till, the assistant pushed {A_his} hand away; {A} "
            "then punched the assistant once in the face, and the CCTV shows both. {A} exaggerates the danger, "
            "describing the push as a violent attack to justify the punch, and the assistant's statement leaves out "
            "the push. {B} will object to leading questions, threats or promises.",
            ("defensive, quick-tempered", "exaggerating",
             "Reached towards the open till; the assistant pushed {A_his} hand away and {A_he} punched the assistant "
             "once in the face. Admits the punch but describes the push as a violent attack."),
            ("sharp, formal", "truthful", f"{_IR_OBJECTS}; advises silence if rights are not explained."),
            ("Record both the assistant's push and {A}'s punch accurately, and refer the file for a charging "
             "decision",),
            clue="The shop's CCTV of the counter shows the assistant push {A}'s hand away from the till, then {A} "
                 "punch the assistant once in the face."),
        _ir_version(
            "online_job", "mule",
            "{A} took an online 'job' passing money on: {A} sent each payment on from {A_his} own phone within "
            "minutes, kept {money_medium} as 'commission' and was told to call it a family payment if the bank "
            "asked. {A} claims to have known nothing about any fraud, and that denial is a lie. {B} objects to "
            "unfair questions.",
            ("young, scared, evasive", "lying",
             "Sent each payment on from {A_his} own phone and kept {money_medium} as 'commission'; was told to call "
             "it a family payment if the bank asked, and knew that meant it was wrong."),
            ("calm, strategic", "truthful", _IR_STOPS),
            ("Summarise {A}'s account and refer the file for a charging decision",),
            clue="The bank's records show the onward transfers were made from {A}'s own phone, and a chat on it "
                 "says: 'If the bank asks, say it is a family payment.'"),
    ),
    tags=("rights", "lie detection"),
    # The play screen's words (D6, R12): a suspect interview, not the front desk - worded to fit both stories. The
    # AI may still start a fight, so its banner does not say "desk" either. The turn-3 event is the lawyer's
    # intervention: a formal objection or another lawyer's move, so its banner fits both (R33).
    ui={"cast_label": "In the interview room", "people_here": "the suspect and the lawyer",
        "decision_hint": "e.g. Summarise the account, list what to check (statements, CCTV, bank records), refer the "
                         "file for a charging decision…",
        "begin_label": "Start the interview", "objection": "LAWYER INTERVENES", "fight": "A FIGHT BROKE OUT!"},
)

GAMES: dict[str, Game] = {g.key: g for g in (
    DETECTIVE, WHOS_LYING, OUTBURST, WHAT_IF, PLAIN_WORDS, SAFE_REPORTING, CYBER_DESK, LANGUAGE_BRIDGE,
    EMERGENCY_TRIAGE, INTERVIEW_ROOM,
)}
ORDER = list(GAMES)

# -------------------------------------------------------------- name pools
# A name pool serves one or more countries (POOL_FOR_COUNTRY; every other country gets the mixed "EU" pool).
# CAST: the people unrelated characters are drawn from - a mix that fits the country.
CAST: dict[str, dict[str, list[str]]] = {
    "IN": {"female": ["Ananya Rao", "Meera Iyer", "Sunita Devi", "Pooja Malhotra", "Farah Siddiqui", "Lakshmi Pillai",
                      "Neha Kapoor", "Kavita Joshi", "Shabnam Ali", "Deepa Nair"],
           "male": ["Rahul Verma", "Amit Patel", "Imran Qureshi", "Suresh Kumar", "Gurpreet Singh", "Karthik Reddy",
                    "Vijay Yadav", "Arun Joseph", "Sanjay Das", "Faizan Khan"]},
    "GB": {"female": ["Emma Walsh", "Chloe Patel", "Siobhan Kelly", "Grace Okafor", "Hannah Price", "Fatima Rahman",
                      "Lucy Morgan", "Niamh Byrne", "Zara Ahmed", "Sophie Grant"],
           "male": ["James Wilson", "Liam O'Connor", "Mohammed Hussain", "Daniel Evans", "Tom Harris", "Kwame Mensah",
                    "Callum Reid", "Ryan Clarke", "Arjun Shah", "Owen Davies"]},
    "IE": {"female": ["Aoife Murphy", "Siobhan Kelly", "Niamh Byrne", "Ciara Walsh", "Sinead O'Brien", "Orla Ryan",
                      "Ana Souza", "Agnieszka Nowak", "Chiamaka Okafor", "Priya Nair"],
           "male": ["Sean Doyle", "Conor Kennedy", "Cian McCarthy", "Darragh Gallagher", "Eoin Daly",
                    "Padraig Brennan", "Lucas Oliveira", "Tomasz Wojcik", "Chinedu Eze", "Arun Thomas"]},
    "US": {"female": ["Jessica Miller", "Maria Gonzalez", "Aisha Johnson", "Emily Chen", "Sarah Thompson", "Keisha Brown",
                      "Rachel Cohen", "Ana Rodriguez", "Megan Davis", "Priya Raman"],
           "male": ["Michael Smith", "Carlos Hernandez", "DeShawn Williams", "Kevin Nguyen", "Ryan Murphy", "David Kim",
                    "Jamal Robinson", "Ethan Walker", "Luis Garcia", "Noah Anderson"]},
    "CA": {"female": ["Emilie Tremblay", "Sarah MacDonald", "Olivia Wilson", "Simran Sandhu", "Mei Wong",
                      "Maria Santos", "Jasmine Thompson", "Amina Abdi", "Chloe Gagnon", "Shannon Cardinal"],
           "male": ["Liam Roy", "Noah Campbell", "Ethan Brown", "Gurdeep Gill", "Jason Chen", "Mark Reyes",
                    "Mathieu Bouchard", "Hassan Warsame", "Travis Gladue", "Ryan Leblanc"]},
    "AU": {"female": ["Charlotte Smith", "Olivia Jones", "Chloe Williams", "Jessica Brown", "Kirra Walker", "Mia Nguyen",
                      "Priya Sharma", "Eleni Georgiou", "Grace Chen", "Lucy Rossi"],
           "male": ["Jack Wilson", "Liam Taylor", "Oliver Thompson", "Thomas Kelly", "Jarrah Roberts", "Minh Tran",
                    "Arjun Patel", "Nick Nikolaou", "Marco Russo", "Bilal Haddad"]},
    "NZ": {"female": ["Olivia Smith", "Charlotte Wilson", "Aroha Ngata", "Mere Tipene", "Sina Faleolo",
                      "Mele Tuipulotu", "Priya Prasad", "Grace Wang", "Emma Taylor", "Isla Brown"],
           "male": ["Jack Thompson", "Liam Anderson", "Tama Parata", "Wiremu Te Huia", "Ioane Leota", "Sione Taufa",
                    "Rohan Chand", "Kevin Li", "Oliver Clark", "James Mitchell"]},
    "EU": {"female": ["Anna Schmidt", "Marie Dubois", "Giulia Rossi", "Sofia Lindqvist", "Ewa Kowalska", "Lucia Fernandez",
                      "Eva Novak", "Ines Costa", "Katerina Papadopoulou", "Lena Meijer"],
           "male": ["Lukas Weber", "Pierre Martin", "Marco Bianchi", "Jan Kowalski", "Javier Lopez", "Mikko Virtanen",
                    "Tomas Horvat", "Joao Silva", "Nikos Georgiou", "Bram de Vries"]},
    "DE": {"female": ["Anna Schmidt", "Lena Müller", "Julia Fischer", "Sabine Wagner", "Katrin Weber", "Laura Becker",
                      "Elif Yilmaz", "Zeynep Kaya", "Katarzyna Nowak", "Lina Haddad"],
           "male": ["Lukas Hoffmann", "Jonas Schulz", "Felix Koch", "Stefan Richter", "Thomas Wolf", "Max Braun",
                    "Mehmet Demir", "Emre Celik", "Piotr Wojcik", "Omar Khalil"]},
    "FR": {"female": ["Marie Dubois", "Camille Martin", "Chloe Bernard", "Julie Petit", "Sophie Durand", "Claire Moreau",
                      "Leila Benali", "Yasmine Bouzid", "Aminata Diallo", "Linh Nguyen"],
           "male": ["Pierre Laurent", "Julien Lefebvre", "Antoine Girard", "Nicolas Roux", "Thomas Fournier",
                    "Lucas Mercier", "Karim Mansouri", "Mehdi Amrani", "Moussa Traore", "Minh Tran"]},
    "IT": {"female": ["Giulia Rossi", "Chiara Russo", "Francesca Ferrari", "Sara Esposito", "Martina Bianchi",
                      "Elena Romano", "Valentina Colombo", "Fatima El Amrani", "Ioana Popescu", "Mei Hu"],
           "male": ["Marco Ricci", "Luca Marino", "Matteo Greco", "Giorgio Bruno", "Alessandro Gallo", "Davide Conti",
                    "Andrea De Luca", "Youssef Benali", "Andrei Ionescu", "Wei Zhang"]},
    "ES": {"female": ["Lucia Fernandez", "Carmen Garcia", "Elena Martinez", "Marta Lopez", "Laura Sanchez",
                      "Paula Gomez", "Valentina Rojas", "Daniela Torres", "Fatima El Idrissi", "Ioana Dumitru"],
           "male": ["Javier Rodriguez", "Pablo Perez", "Alejandro Ruiz", "Diego Moreno", "Sergio Jimenez",
                    "Carlos Navarro", "Andres Castillo", "Mateo Vargas", "Youssef Alaoui", "Andrei Stan"]},
    "NL": {"female": ["Sanne de Vries", "Lotte Jansen", "Femke Bakker", "Emma Visser", "Anouk Smit", "Fleur Meijer",
                      "Fatima Amrani", "Ayse Yildiz", "Shanti Ramdin", "Esther Pinas"],
           "male": ["Daan de Jong", "Bram Mulder", "Ruben de Boer", "Thijs Dekker", "Jeroen van Dijk", "Sem Bos",
                    "Youssef Bouzid", "Mehmet Kaya", "Ravi Jagessar", "Kevin Doelwijt"]},
    "JP": {"female": ["Yui Tanaka", "Aiko Suzuki", "Haruka Sato", "Mei Watanabe", "Sakura Ito", "Rina Yamamoto"],
           "male": ["Haruto Takahashi", "Kenji Nakamura", "Ren Kobayashi", "Sota Kato", "Daiki Yoshida", "Takumi Saito"]},
    "KR": {"female": ["Ji-woo Kim", "Seo-yeon Lee", "Min-ji Park", "Ha-eun Choi", "Su-bin Jung", "Yu-na Kang"],
           "male": ["Min-jun Kim", "Seo-jun Lee", "Do-yun Park", "Ji-ho Choi", "Hyun-woo Jung", "Joon-young Kang"]},
}
# The communities of each pool: (surnames, female first names, male first names). A relative (NpcTemplate.family_of)
# keeps the family name of the character they are related to and gets a first name from the same community.
# A family name with a female and a male form is written "female|male" ("Kaur|Singh", "Kowalska|Kowalski",
# "Papadopoulou|Papadopoulos"): each member of the family carries the form of their own gender (_surname_form).
# "Devi|Kumar" only gives "Sunita Devi" and "Suresh Kumar" a community: they are not family names (NOT_FAMILY_NAMES).
NAME_FAMILIES: dict[str, tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...]] = {
    "IN": ((("Rao", "Iyer", "Pillai", "Nair", "Reddy"), ("Ananya", "Meera", "Lakshmi", "Deepa", "Divya"),
            ("Karthik", "Srinivas", "Venkat", "Prakash")),
           (("Joseph", "Thomas", "Mathew"), ("Anita", "Reena", "Susan", "Liya"), ("Arun", "Jacob", "Sunil", "George")),
           (("Verma", "Malhotra", "Kapoor", "Joshi"), ("Pooja", "Neha", "Kavita", "Ritu"),
            ("Rahul", "Rohit", "Vikas", "Ankit")),
           (("Patel", "Shah", "Desai"), ("Hetal", "Nisha", "Komal", "Bhavna"), ("Amit", "Jignesh", "Hardik", "Kiran")),
           (("Devi|Kumar", "Yadav", "Prasad"), ("Sunita", "Rekha", "Poonam", "Anju"),
            ("Suresh", "Vijay", "Manoj", "Ramesh")),
           (("Siddiqui", "Ali", "Qureshi", "Khan", "Ansari"), ("Farah", "Shabnam", "Nazia", "Ayesha"),
            ("Imran", "Faizan", "Salman", "Arif")),
           (("Kaur|Singh", "Gill", "Sandhu"), ("Harpreet", "Simran", "Jasleen", "Manpreet"),
            ("Gurpreet", "Harjit", "Jaspreet", "Amandeep")),
           (("Das", "Ghosh", "Sen"), ("Rupa", "Moumita", "Sharmila", "Tanushree"),
            ("Sanjay", "Subhash", "Arindam", "Debashish"))),
    "GB": ((("Wilson", "Evans", "Harris", "Price", "Morgan", "Grant", "Reid", "Clarke", "Davies"),
            ("Emma", "Hannah", "Lucy", "Sophie", "Megan"), ("James", "Daniel", "Tom", "Callum", "Ryan", "Owen")),
           (("Walsh", "Kelly", "O'Connor", "Byrne"), ("Siobhan", "Niamh", "Aoife", "Ciara", "Emma"),
            ("Liam", "Sean", "Conor", "Declan")),
           (("Patel", "Shah", "Mistry"), ("Chloe", "Priya", "Nisha", "Anjali"), ("Arjun", "Raj", "Vikram", "Rohan")),
           (("Hussain", "Ahmed", "Rahman"), ("Fatima", "Zara", "Aisha", "Sana"), ("Mohammed", "Imran", "Bilal", "Adam")),
           (("Okafor", "Okonkwo", "Eze"), ("Grace", "Chioma", "Ngozi", "Adaeze"), ("Emeka", "Chinedu", "Obinna", "David")),
           (("Mensah", "Owusu", "Asante"), ("Abena", "Akosua", "Ama", "Esi"), ("Kwame", "Kofi", "Yaw", "Kwabena"))),
    "IE": ((("Murphy", "Kelly", "Byrne", "Walsh", "O'Brien", "Ryan", "Doyle", "Kennedy", "McCarthy", "Gallagher", "Daly",
             "Brennan"), ("Aoife", "Siobhan", "Niamh", "Ciara", "Sinead", "Orla"),
            ("Sean", "Conor", "Cian", "Darragh", "Eoin", "Padraig")),
           (("Souza", "Oliveira", "Santos"), ("Ana", "Juliana", "Camila", "Fernanda"),
            ("Lucas", "Rafael", "Gabriel", "Thiago")),
           (("Nowak", "Wojcik", "Mazur"), ("Agnieszka", "Katarzyna", "Magdalena", "Joanna"),
            ("Tomasz", "Piotr", "Krzysztof", "Marcin")),
           (("Okafor", "Eze", "Okeke"), ("Chiamaka", "Ngozi", "Adaeze", "Chioma"),
            ("Chinedu", "Emeka", "Obinna", "Ikenna")),
           (("Nair", "Menon", "Pillai"), ("Priya", "Divya", "Lakshmi", "Anjali"), ("Vishnu", "Rahul", "Sreejith", "Arjun")),
           (("Thomas", "Joseph", "Mathew"), ("Anita", "Reena", "Liya", "Susan"), ("Arun", "Jacob", "Sunil", "Tony"))),
    "US": ((("Miller", "Thompson", "Davis", "Smith", "Murphy", "Walker", "Anderson"),
            ("Jessica", "Sarah", "Megan", "Ashley", "Lauren"), ("Michael", "Ryan", "Ethan", "Noah", "Tyler")),
           (("Gonzalez", "Rodriguez", "Hernandez", "Garcia"), ("Maria", "Ana", "Lucia", "Sofia"),
            ("Carlos", "Luis", "Diego", "Jose")),
           (("Johnson", "Brown", "Williams", "Robinson"), ("Aisha", "Keisha", "Tasha", "Imani"),
            ("DeShawn", "Jamal", "Marcus", "Darnell")),
           (("Chen", "Wong", "Liu"), ("Emily", "Grace", "Michelle", "Amy"), ("Jason", "Brian", "Eric", "Andrew")),
           (("Nguyen", "Tran", "Pham"), ("Linh", "Vy", "Tiffany", "Mai"), ("Kevin", "Tuan", "Minh", "Danny")),
           (("Kim", "Park", "Lee"), ("Jennifer", "Grace", "Christine", "Sarah"), ("David", "Daniel", "Steven", "Joseph")),
           (("Cohen", "Goldberg", "Levy"), ("Rachel", "Rebecca", "Leah", "Hannah"),
            ("Adam", "Joshua", "Benjamin", "Jacob")),
           (("Raman", "Iyer", "Krishnan"), ("Priya", "Divya", "Anjali", "Neha"), ("Arjun", "Vikram", "Rohan", "Raj"))),
    "CA": ((("MacDonald", "Wilson", "Thompson", "Campbell", "Brown", "Clarke"),
            ("Sarah", "Olivia", "Jasmine", "Hannah", "Emma"), ("Noah", "Ethan", "Tyler", "Owen", "Ryan")),
           (("Tremblay", "Gagnon", "Roy", "Bouchard", "Leblanc", "Cote"), ("Emilie", "Chloe", "Camille", "Julie", "Isabelle"),
            ("Mathieu", "Olivier", "Etienne", "Gabriel", "Liam", "Ryan")),
           (("Sandhu", "Gill", "Dhillon", "Grewal"), ("Simran", "Harpreet", "Jaspreet", "Navneet"),
            ("Gurdeep", "Harjit", "Amandeep", "Jaspal")),
           (("Wong", "Chen", "Li"), ("Mei", "Grace", "Jenny", "Vivian"), ("Jason", "Kevin", "Wei", "Eric")),
           (("Santos", "Reyes", "Cruz"), ("Maria", "Joy", "Angelica", "Kristine"), ("Mark", "Jose", "Paolo", "Christian")),
           (("Abdi", "Warsame", "Farah"), ("Amina", "Hodan", "Sagal", "Ayaan"), ("Hassan", "Mohamed", "Liban", "Abdirahman")),
           (("Cardinal", "Gladue", "Morin"), ("Shannon", "Crystal", "Tanya", "Jolene"),
            ("Travis", "Cody", "Dustin", "Daniel"))),
    "AU": ((("Smith", "Jones", "Williams", "Brown", "Wilson", "Taylor", "Thompson", "Kelly"),
            ("Charlotte", "Olivia", "Chloe", "Jessica", "Emily"), ("Jack", "Liam", "Oliver", "Thomas", "Lachlan")),
           (("Walker", "Roberts", "Hill"), ("Kirra", "Leah", "Shanice", "Tahlia"), ("Jarrah", "Darcy", "Shane", "Tyson")),
           (("Nguyen", "Tran", "Pham"), ("Mia", "Linh", "Thao", "Vy"), ("Minh", "Duc", "Tuan", "Kevin")),
           (("Sharma", "Patel", "Gupta"), ("Priya", "Neha", "Anjali", "Pooja"), ("Arjun", "Rahul", "Vikram", "Amit")),
           (("Georgiou", "Nikolaou", "Christou"), ("Eleni", "Maria", "Sophia", "Katerina"),
            ("Nick", "George", "Chris", "Peter")),
           (("Chen", "Wang", "Li"), ("Grace", "Amy", "Vivian", "Michelle"), ("Jason", "Kevin", "David", "Eric")),
           (("Rossi", "Russo", "Romano"), ("Lucy", "Giulia", "Francesca", "Gina"), ("Marco", "Anthony", "Luca", "Joe")),
           (("Haddad", "Khoury", "Nassar"), ("Rania", "Maya", "Layla", "Nadia"), ("Bilal", "Ahmed", "Sam", "Tony"))),
    "NZ": ((("Smith", "Wilson", "Taylor", "Brown", "Thompson", "Anderson", "Clark", "Mitchell"),
            ("Olivia", "Charlotte", "Emma", "Isla", "Sophie"), ("Jack", "Liam", "Oliver", "James", "Lucas")),
           (("Ngata", "Parata", "Tipene", "Te Huia"), ("Aroha", "Mere", "Ngaio", "Hine"),
            ("Tama", "Wiremu", "Rawiri", "Nikau")),
           (("Faleolo", "Leota", "Tuilagi"), ("Sina", "Malia", "Losa", "Fetu"), ("Ioane", "Tavita", "Sefo", "Pita")),
           (("Tuipulotu", "Taufa", "Fifita"), ("Mele", "Seini", "Lupe", "Ana"), ("Sione", "Viliami", "Tevita", "Siaosi")),
           (("Prasad", "Chand", "Lal"), ("Priya", "Anjali", "Shalini", "Kavita"), ("Rohan", "Ravi", "Sanjay", "Vikash")),
           (("Wang", "Li", "Chen"), ("Grace", "Amy", "Vivian", "Ling"), ("Kevin", "Jason", "Eric", "Wei"))),
    "EU": ((("Schmidt", "Weber", "Fischer"), ("Anna", "Lena", "Julia", "Katrin"), ("Lukas", "Jonas", "Felix", "Stefan")),
           (("Dubois", "Martin", "Bernard"), ("Marie", "Camille", "Claire", "Julie"),
            ("Pierre", "Julien", "Antoine", "Nicolas")),
           (("Rossi", "Bianchi", "Romano"), ("Giulia", "Chiara", "Francesca", "Sara"),
            ("Marco", "Luca", "Matteo", "Giorgio")),
           (("Lindqvist", "Andersson", "Johansson"), ("Sofia", "Elin", "Maja", "Karin"), ("Erik", "Johan", "Oskar", "Anders")),
           (("Kowalska|Kowalski", "Nowak", "Wojcik"), ("Ewa", "Katarzyna", "Agnieszka", "Magdalena"),
            ("Jan", "Piotr", "Tomasz", "Krzysztof")),
           (("Fernandez", "Lopez", "Garcia"), ("Lucia", "Carmen", "Elena", "Marta"),
            ("Javier", "Pablo", "Alejandro", "Diego")),
           (("Novak", "Horvat", "Kovac"), ("Eva", "Ana", "Maja", "Petra"), ("Tomas", "Ivan", "Marko", "Luka")),
           (("Costa", "Silva", "Santos"), ("Ines", "Beatriz", "Mariana", "Joana"), ("Joao", "Tiago", "Pedro", "Rui")),
           (("Papadopoulou|Papadopoulos", "Georgiou", "Nikolaou"), ("Katerina", "Eleni", "Maria", "Dimitra"),
            ("Nikos", "Giorgos", "Dimitris", "Kostas")),
           (("Meijer", "de Vries", "Jansen"), ("Lena", "Sanne", "Femke", "Lotte"), ("Bram", "Daan", "Ruben", "Thijs")),
           (("Virtanen", "Korhonen", "Nieminen"), ("Aino", "Laura", "Emilia", "Sanna"), ("Mikko", "Jari", "Antti", "Juha"))),
    "DE": ((("Schmidt", "Müller", "Fischer", "Wagner", "Weber", "Becker", "Hoffmann", "Schulz", "Koch", "Richter",
             "Wolf", "Braun"), ("Anna", "Lena", "Julia", "Sabine", "Katrin", "Laura"),
            ("Lukas", "Jonas", "Felix", "Stefan", "Thomas", "Max")),
           (("Yilmaz", "Kaya", "Demir", "Celik"), ("Elif", "Zeynep", "Merve", "Ayse"), ("Mehmet", "Emre", "Murat", "Can")),
           (("Nowak", "Wojcik", "Mazur"), ("Katarzyna", "Agnieszka", "Joanna", "Magdalena"),
            ("Piotr", "Tomasz", "Marcin", "Krzysztof")),
           (("Haddad", "Khalil", "Hamdan"), ("Lina", "Rania", "Noor", "Hala"), ("Omar", "Khaled", "Sami", "Yousef"))),
    "FR": ((("Dubois", "Martin", "Bernard", "Petit", "Durand", "Moreau", "Laurent", "Lefebvre", "Girard", "Roux",
             "Fournier", "Mercier"), ("Marie", "Camille", "Chloe", "Julie", "Sophie", "Claire"),
            ("Pierre", "Julien", "Antoine", "Nicolas", "Thomas", "Lucas")),
           (("Benali", "Bouzid", "Mansouri", "Amrani"), ("Leila", "Yasmine", "Nadia", "Samira"),
            ("Karim", "Mehdi", "Rachid", "Sofiane")),
           (("Diallo", "Traore", "Keita"), ("Aminata", "Fatoumata", "Mariam", "Awa"),
            ("Moussa", "Mamadou", "Ibrahim", "Ousmane")),
           (("Nguyen", "Tran", "Pham"), ("Linh", "Mai", "Thu", "Lan"), ("Minh", "Duc", "Hung", "Thanh"))),
    "IT": ((("Rossi", "Russo", "Ferrari", "Esposito", "Bianchi", "Romano", "Colombo", "Ricci", "Marino", "Greco", "Bruno",
             "Gallo", "Conti", "De Luca"), ("Giulia", "Chiara", "Francesca", "Sara", "Martina", "Elena", "Valentina"),
            ("Marco", "Luca", "Matteo", "Giorgio", "Alessandro", "Davide", "Andrea")),
           (("El Amrani", "Benali", "Haddou"), ("Fatima", "Salma", "Khadija", "Imane"),
            ("Youssef", "Hamza", "Mohamed", "Rachid")),
           (("Popescu", "Ionescu", "Popa"), ("Ioana", "Andreea", "Mihaela", "Elena"), ("Andrei", "Mihai", "Ionut", "Florin")),
           (("Hu", "Zhang", "Chen"), ("Mei", "Xiaoli", "Ying", "Jing"), ("Wei", "Jun", "Hao", "Lei"))),
    "ES": ((("Fernandez", "Garcia", "Martinez", "Lopez", "Sanchez", "Gomez", "Rodriguez", "Perez", "Ruiz", "Moreno",
             "Jimenez", "Navarro"), ("Lucia", "Carmen", "Elena", "Marta", "Laura", "Paula"),
            ("Javier", "Pablo", "Alejandro", "Diego", "Sergio", "Carlos")),
           (("Rojas", "Torres", "Castillo", "Vargas"), ("Valentina", "Daniela", "Camila", "Gabriela"),
            ("Andres", "Mateo", "Santiago", "Luis")),
           (("El Idrissi", "Alaoui", "Benali"), ("Fatima", "Salma", "Khadija", "Nadia"),
            ("Youssef", "Hamza", "Mohamed", "Karim")),
           (("Dumitru", "Stan", "Popescu"), ("Ioana", "Andreea", "Mihaela", "Alina"), ("Andrei", "Mihai", "Ionut", "Florin"))),
    "NL": ((("de Vries", "Jansen", "Bakker", "Visser", "Smit", "Meijer", "de Jong", "Mulder", "de Boer", "Dekker",
             "van Dijk", "Bos"), ("Sanne", "Lotte", "Femke", "Emma", "Anouk", "Fleur"),
            ("Daan", "Bram", "Ruben", "Thijs", "Jeroen", "Sem")),
           (("Amrani", "Bouzid", "El Idrissi"), ("Fatima", "Salma", "Nora", "Yasmina"),
            ("Youssef", "Mohamed", "Hamza", "Bilal")),
           (("Yildiz", "Kaya", "Demir"), ("Ayse", "Elif", "Zeynep", "Merve"), ("Mehmet", "Emre", "Murat", "Can")),
           (("Ramdin", "Jagessar", "Ramsaran"), ("Shanti", "Anjali", "Reshma", "Priya"), ("Ravi", "Sunil", "Rajesh", "Amit")),
           (("Pinas", "Doelwijt", "Sabajo"), ("Esther", "Naomi", "Chantal", "Gwendolyn"),
            ("Kevin", "Clarence", "Romano", "Dennis"))),
    "JP": ((("Tanaka", "Suzuki", "Sato", "Watanabe", "Ito", "Yamamoto", "Takahashi", "Nakamura", "Kobayashi", "Kato",
             "Yoshida", "Saito"), ("Yui", "Aiko", "Haruka", "Mei", "Sakura", "Rina", "Yuki", "Emi"),
            ("Haruto", "Kenji", "Ren", "Sota", "Daiki", "Takumi", "Hiroshi", "Yuto")),),
    "KR": ((("Kim", "Lee", "Park", "Choi", "Jung", "Kang"), ("Ji-woo", "Seo-yeon", "Min-ji", "Ha-eun", "Su-bin", "Yu-na",
                                                           "Ji-hye"),
            ("Min-jun", "Seo-jun", "Do-yun", "Ji-ho", "Hyun-woo", "Joon-young", "Sung-min")),),
}
# Surnames that are not family names, by pool, written as in NAME_FAMILIES: they show a person's gender, not their
# family (Sunita Devi's brother is not "... Kumar", and her own family name may be Yadav). An unrelated character may
# carry one, but a family in a story never starts with one, so no relative ever gets one (R16).
NOT_FAMILY_NAMES: dict[str, frozenset[str]] = {"IN": frozenset({"Devi|Kumar"})}
POOL_FOR_COUNTRY = {"IN": "IN", "GB": "GB", "IE": "IE", "US": "US", "CA": "CA", "AU": "AU", "NZ": "NZ",
                    "DE": "DE", "AT": "DE", "CH": "DE", "FR": "FR", "LU": "FR", "IT": "IT", "ES": "ES", "NL": "NL",
                    "JP": "JP", "KR": "KR"}


def _surname_form(family: str, gender: str) -> str:
    """'Kaur|Singh' -> 'Kaur' for a woman, 'Singh' for a man; a plain surname is the same for both."""
    forms = family.split("|")
    return forms[0] if gender == "female" else forms[-1]


def _surnames_by_pool() -> dict[str, dict[str, tuple[tuple, str]]]:
    """surname (either form) -> (its community, the family name as written in NAME_FAMILIES), by pool."""
    index: dict[str, dict[str, tuple[tuple, str]]] = {}
    for pool, groups in NAME_FAMILIES.items():
        for group in groups:
            for family in group[0]:
                for form in family.split("|"):
                    index.setdefault(pool, {}).setdefault(form, (group, family))
    return index


def _every_name(pool: str, gender: str) -> list[str]:
    relatives = [f"{first} {_surname_form(family, gender)}" for group in NAME_FAMILIES.get(pool, ())
                 for family in group[0] if family not in NOT_FAMILY_NAMES.get(pool, ())
                 for first in (group[1] if gender == "female" else group[2])]
    return list(dict.fromkeys(CAST[pool][gender] + relatives))


_FAMILY_OF_SURNAME = _surnames_by_pool()
# Every name a character can get, by pool and gender: the cast, then every possible relative's name, then (added
# below MIGRANT_NAMES) the names of a 'migrant' character in the pool's countries.
NAME_POOLS: dict[str, dict[str, list[str]]] = {pool: {gender: _every_name(pool, gender) for gender in CAST[pool]}
                                               for pool in CAST}


def _with_every_pool(table: dict[str, str]) -> dict[str, str]:
    """A pool-keyed table with an entry for every name pool: a pool it does not name (DE, FR, IT, ES, NL...) gets
    the "EU" entry, so TABLE_FOR_POOL[pool_for(country)] always works."""
    return {**{pool: table["EU"] for pool in sorted(set(POOL_FOR_COUNTRY.values()))}, **table}


# Per-country words and services. Lookup rule (SH01/R04): a "..._FOR_COUNTRY" table is read first, by country code,
# then the "..._FOR_POOL" table by name pool (pool_for; every pool has an entry) - see country_first(). Verify
# locally - laws, numbers and services change.
#
# Legal words a worried parent asks about after an adult child's arrest ({TERMS}, Plain Words). Each list contains
# the key word of the country's CUSTODY_PHRASE (its last word); no term contains a comma.
TERMS_FOR_COUNTRY = {
    "IE": "Garda caution, bail, remanded in custody, charge sheet, summons, District Court, free legal aid",
    "CA": "right to counsel (Charter of Rights and Freedoms), reasonable grounds, bail hearing, duty counsel, "
          "Crown prosecutor, charges, legal aid",
    # " / " between alternatives of more than one word: the scoring splits " or " into words, so "Local or
    # Magistrates Court" made the everyday "local" a listed legal word
    "AU": "caution, bail, remanded in custody, charge, court attendance notice, Magistrates Court / Local Court, "
          "legal aid",
    "NZ": "caution (the right to remain silent), bail, remanded in custody, charge, summons, District Court, legal aid",
}
TERMS_FOR_POOL = _with_every_pool({
    "IN": "FIR (First Information Report), bail, remand / judicial custody, chargesheet, summons, cognizable offence",
    "GB": "crime reference number, bail, remanded in custody, charge, caution, summons, magistrates' court",
    "US": "police report, bail or bond, arraignment, Miranda rights, charges, subpoena, probable cause",
    "EU": "police report, pre-trial detention, bail, charge, summons, legal aid, right to an interpreter",
    "JP": "police report, detention, indictment, summons, legal aid, right to remain silent",
    "KR": "police report, detention, indictment, summons, legal aid, right to remain silent",
    **{pool: TERMS_FOR_COUNTRY[pool] for pool in ("IE", "CA", "AU", "NZ")},     # a pool of one country
})
# Where fraud victims report and stop a payment ({helpline}, Cyber Scam Desk; in line with
# app/services/legal_data.CYBER_CHANNELS where both name a service).
HELPLINE_FOR_COUNTRY = {
    "IE": "the bank's fraud line and An Garda Síochána at the local Garda station (the Garda National Economic Crime "
          "Bureau handles fraud)",
    "CA": "the local police, the Canadian Anti-Fraud Centre (1-888-495-8501) and the bank's fraud line",
    "AU": "ReportCyber (cyber.gov.au), Scamwatch (scamwatch.gov.au) and the bank's fraud line",
    "NZ": "the bank's fraud line, Police 105 (non-emergency), Netsafe (netsafe.org.nz) and CERT NZ (part of the "
          "National Cyber Security Centre)",
    "JP": "the bank at once to stop the transfer, and the police on 110 (#9110 is only for advice)",
    "KR": "the bank or the police on 112 at once to stop the payment (the Financial Supervisory Service on 1332 also "
          "helps), then the police Cyber Crime Reporting System (ECRM, ecrm.police.go.kr)",
    "DE": "the bank's fraud line and the card-blocking line 116 116 at once, then the state police's online crime "
          "report (Onlinewache)",
    "FR": "the bank's fraud line at once to block the card, then a complaint to the police or gendarmerie (online "
          "scams can also be reported on THESEE; Info Escroqueries on 0 805 805 817 gives advice)",
    "IT": "the bank's fraud line at once to block the card, then the Polizia Postale (commissariatodips.it)",
    "ES": "the bank's fraud line at once to block the card, then a report (denuncia) to the Policía Nacional or the "
          "Guardia Civil; INCIBE's free 017 line gives advice",
    "NL": "the bank's fraud line at once to block the card, then a report (aangifte) to the police (0900-8844 or "
          "politie.nl); the Fraudehelpdesk gives advice",
    "CH": "the bank's fraud line at once to stop the payment and block the card, then the cantonal police; the "
          "Federal Office for Cyber Security (ncsc.admin.ch) also takes reports",
}
HELPLINE_FOR_POOL = _with_every_pool({
    "IN": "the National Cyber Crime Helpline 1930 at once (so the money can be held) and the National Cyber Crime "
          "Reporting Portal (cybercrime.gov.in)",
    "GB": "Report Fraud (0300 123 2040; it replaced Action Fraud in December 2025) and the bank's fraud line",
    "US": "the bank's fraud line, the FBI's IC3 (ic3.gov) and the FTC (reportfraud.ftc.gov)",
    "EU": "the bank's fraud line at once to stop the payment and block the card, then the national police (most "
          "take crime reports online)",
    **{pool: HELPLINE_FOR_COUNTRY[pool] for pool in ("IE", "CA", "AU", "NZ", "JP", "KR")},   # a pool of one country
})

# ---------------------------------------------------------- money and law
# By currency: (plural noun, name with symbol, a small, a medium and a large amount that make sense locally).
CURRENCIES: dict[str, tuple[str, str, str, str, str]] = {
    "INR": ("rupees", "Indian rupees (₹)", "₹500", "₹5,000", "₹80,000"),
    "GBP": ("pounds", "pounds sterling (£)", "£15", "£150", "£2,000"),
    "EUR": ("euros", "euros (€)", "€15", "€150", "€2,000"),
    "USD": ("dollars", "US dollars ($)", "$20", "$200", "$2,500"),
    "CAD": ("dollars", "Canadian dollars ($)", "$25", "$250", "$3,000"),
    "AUD": ("dollars", "Australian dollars ($)", "$25", "$250", "$3,000"),
    "NZD": ("dollars", "New Zealand dollars ($)", "$25", "$250", "$3,500"),
    "JPY": ("yen", "Japanese yen (¥)", "¥2,000", "¥20,000", "¥300,000"),
    "KRW": ("won", "South Korean won (₩)", "₩20,000", "₩200,000", "₩3,000,000"),
    "SEK": ("kronor", "Swedish kronor (kr)", "200 kr", "2,000 kr", "25,000 kr"),
    "DKK": ("kroner", "Danish kroner (kr)", "150 kr", "1,500 kr", "15,000 kr"),
    "NOK": ("kroner", "Norwegian kroner (kr)", "200 kr", "2,000 kr", "25,000 kr"),
    "ISK": ("krónur", "Icelandic krónur (kr)", "3,000 kr", "30,000 kr", "300,000 kr"),
    "PLN": ("złoty", "Polish złoty (zł)", "60 zł", "600 zł", "8,000 zł"),
    "CZK": ("korunas", "Czech korunas (Kč)", "400 Kč", "4,000 Kč", "50,000 Kč"),
    "HUF": ("forints", "Hungarian forints (Ft)", "6,000 Ft", "60,000 Ft", "800,000 Ft"),
    "RON": ("lei", "Romanian lei", "75 lei", "750 lei", "10,000 lei"),
    "CHF": ("francs", "Swiss francs (CHF)", "CHF 20", "CHF 200", "CHF 2,000"),
}
DEFAULT_CURRENCY = "EUR"        # no or an unknown country: the mixed European names, so euros
# Every country the app supports (app/services/jurisdictions.py; a test keeps both in step): name, currency, speed
# unit and the law the AI must use ("" = _GENERAL_LAW). Verify locally - laws, numbers and services change.
_GENERAL_LAW = ("Law: {name}'s own criminal law and police procedure (suspects have the right to information, an "
                "interpreter and a lawyer); do not use US, UK or Indian legal terms.")
COUNTRY_INFO: dict[str, tuple[str, str, str, str]] = {
    "IN": ("India", "INR", "km/h",
           "Law: the Bharatiya Nyaya Sanhita (BNS), Bharatiya Nagarik Suraksha Sanhita (BNSS) and Bharatiya Sakshya "
           "Adhiniyam (BSA), in force since 1 July 2024 - never the repealed IPC, CrPC or Indian Evidence Act. "
           "Complaints are registered as an FIR (a Zero FIR at any station); cyber fraud: 1930 or cybercrime.gov.in."),
    "GB": ("United Kingdom", "GBP", "mph",
           "Law: England and Wales unless the story says otherwise - PACE 1984 and its Codes (the police caution, free "
           "legal advice), the Theft Act 1968; crimes get a crime reference number. Fraud is reported to Report Fraud "
           "(it replaced Action Fraud), not Action Fraud."),
    "IE": ("Ireland", "EUR", "km/h",
           "Law: Irish law - An Garda Síochána takes reports at a Garda station; theft and fraud fall under the "
           "Criminal Justice (Theft and Fraud Offences) Act 2001; suspects get the Garda caution and may consult a "
           "solicitor. Do not use UK, US or Indian law names."),
    "US": ("United States", "USD", "mph",
           "Law: state and federal law - Miranda warnings before custodial questioning; fraud is reported to the local "
           "police, the FBI's IC3 (ic3.gov) and the FTC (reportfraud.ftc.gov)."),
    "CA": ("Canada", "CAD", "km/h",
           "Law: the Criminal Code and the Canadian Charter of Rights and Freedoms (on arrest or detention: the reason, "
           "the right to a lawyer without delay, the right to remain silent); fraud is reported to the local police and "
           "the Canadian Anti-Fraud Centre (1-888-495-8501)."),
    "AU": ("Australia", "AUD", "km/h",
           "Law: the criminal law and police procedure of the state or territory (a caution before questioning, the "
           "right to remain silent); cybercrime is reported through ReportCyber (cyber.gov.au), scams to Scamwatch "
           "(scamwatch.gov.au); police assistance line 131 444."),
    "NZ": ("New Zealand", "NZD", "km/h",
           "Law: the Crimes Act 1961 and the New Zealand Bill of Rights Act 1990 (the right to remain silent and to "
           "consult a lawyer); police non-emergency 105; online scams go to Netsafe and CERT NZ."),
    "DE": ("Germany", "EUR", "km/h",
           "Law: German law - the Strafgesetzbuch (StGB) and Strafprozessordnung (StPO); suspects are told they may "
           "remain silent and consult a lawyer; crimes are reported to the police (Strafanzeige, also online)."),
    "FR": ("France", "EUR", "km/h",
           "Law: French law - the Code pénal and Code de procédure pénale; in garde à vue a person may remain silent and "
           "see a lawyer; complaints (plainte) go to the police nationale or the gendarmerie."),
    "IT": ("Italy", "EUR", "km/h",
           "Law: Italian law - the Codice penale and Codice di procedura penale; suspects may remain silent and have a "
           "lawyer; reports (denuncia) go to the Polizia di Stato or the Carabinieri, online fraud to the Polizia "
           "Postale."),
    "ES": ("Spain", "EUR", "km/h",
           "Law: Spanish law - the Código Penal and Ley de Enjuiciamiento Criminal; a detained person may remain silent "
           "and has a lawyer; reports (denuncia) go to the Policía Nacional, the Guardia Civil or the regional police."),
    "NL": ("Netherlands", "EUR", "km/h",
           "Law: Dutch law - the Wetboek van Strafrecht and Wetboek van Strafvordering; suspects are told they need not "
           "answer (the cautie) and may consult a lawyer; reports (aangifte) go to the police (0900-8844, politie.nl)."),
    "JP": ("Japan", "JPY", "km/h",
           "Law: Japanese law - the Penal Code and Code of Criminal Procedure; suspects are told they may remain silent; "
           "police consultation line #9110, emergency 110."),
    "KR": ("South Korea", "KRW", "km/h",
           "Law: Korean law - the Criminal Act and Criminal Procedure Act; suspects are told of the right to remain "
           "silent and to a lawyer; emergency 112; cybercrime is reported to the police (ECRM)."),
    "AT": ("Austria", "EUR", "km/h", ""), "BE": ("Belgium", "EUR", "km/h", ""), "BG": ("Bulgaria", "EUR", "km/h", ""),
    "HR": ("Croatia", "EUR", "km/h", ""), "CY": ("Cyprus", "EUR", "km/h", ""), "CZ": ("Czechia", "CZK", "km/h", ""),
    "DK": ("Denmark", "DKK", "km/h", ""), "EE": ("Estonia", "EUR", "km/h", ""), "FI": ("Finland", "EUR", "km/h", ""),
    "GR": ("Greece", "EUR", "km/h", ""), "HU": ("Hungary", "HUF", "km/h", ""), "LV": ("Latvia", "EUR", "km/h", ""),
    "LT": ("Lithuania", "EUR", "km/h", ""), "LU": ("Luxembourg", "EUR", "km/h", ""), "MT": ("Malta", "EUR", "km/h", ""),
    "PL": ("Poland", "PLN", "km/h", ""), "PT": ("Portugal", "EUR", "km/h", ""), "RO": ("Romania", "RON", "km/h", ""),
    "SK": ("Slovakia", "EUR", "km/h", ""), "SI": ("Slovenia", "EUR", "km/h", ""), "SE": ("Sweden", "SEK", "km/h", ""),
    "NO": ("Norway", "NOK", "km/h", ""), "CH": ("Switzerland", "CHF", "km/h", ""), "IS": ("Iceland", "ISK", "km/h", ""),
}

# ----------------------------------------------- law, numbers and support lines
# Per-country values of the lower-case placeholders (D8): {emergency_number}, {non_emergency_number},
# {suspect_rights}, {witness_terms}, {witness_order}, {custody_phrase}, {trafficking_help}, {missing_child_help} and,
# for each character by gender, {X_support} and {X_protection} (survivor_values). Every table has an entry for every
# country in COUNTRY_INFO (the app's 38, so a pool never stands in for a country with other laws) and a "*" entry for
# no or an unknown country (country_text). India: the BNS, BNSS and BSA - never the repealed IPC, CrPC or Indian
# Evidence Act. Verify locally - laws, numbers and services change.
_EU_MEMBERS = ("AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", "IT", "LV", "LT",
               "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE")
_OTHER_EUROPE = ("NO", "CH", "IS")


def _every_country(entries: dict, default) -> dict:
    """The entries given, the default for every other country in COUNTRY_INFO, and the default as "*"."""
    return {**{code: default for code in COUNTRY_INFO}, **entries, "*": default}


# The emergency number (it fits "call ..." and "... in an emergency") and the police non-emergency number, in step
# with app/services/jurisdictions.py (a test checks both).
EMERGENCY_NUMBER: dict[str, str] = _every_country({
    "IN": "112", "GB": "999", "IE": "112 or 999", "US": "911", "CA": "911", "AU": "000", "NZ": "111",
    "JP": "110", "KR": "112", "NO": "112", "CH": "112 or 117 (police)", "IS": "112",
    "AT": "112 or 133 (police)", "BE": "112 or 101 (police)", "BG": "112", "HR": "112 or 192 (police)",
    "CY": "112 or 199", "CZ": "112 or 158 (police)", "DK": "112", "EE": "112", "FI": "112", "FR": "112 or 17 (police)",
    "DE": "110 (police) or 112", "GR": "112 or 100 (police)", "HU": "112 or 107 (police)", "IT": "112 or 113 (police)",
    "LV": "112 or 110 (police)", "LT": "112", "LU": "112 or 113 (police)", "MT": "112", "NL": "112",
    "PL": "112 or 997 (police)", "PT": "112", "RO": "112", "SK": "112 or 158 (police)", "SI": "112 or 113 (police)",
    "ES": "112 or 091 (National Police)", "SE": "112",
}, "the local emergency number")
NON_EMERGENCY_NUMBER: dict[str, str] = _every_country({
    "GB": "101", "IE": "the local Garda station's number", "US": "the local police department's non-emergency number",
    "CA": "the local police non-emergency line", "AU": "131 444 (the Police Assistance Line)", "NZ": "105",
    "JP": "#9110 (the police consultation line)", "KR": "182 (the police civil service line)", "NO": "02800",
    "SE": "114 14", "DK": "114", "NL": "0900-8844",
}, "the local police station's number")


def _each(codes, template: str) -> dict[str, str]:
    """{code: the template with that country's {name} and {emergency} number} for each code."""
    return {code: template.format(name=COUNTRY_INFO[code][0], emergency=EMERGENCY_NUMBER[code]) for code in codes}


_EU_GENERAL = [code for code in _EU_MEMBERS if code not in ("IE", "DE", "FR", "IT", "ES", "NL")]
# A suspect's rights at a police interview: one plain-words sentence, "Under <the law>: <the rights>"
# (country_context quotes the law).
SUSPECT_RIGHTS: dict[str, str] = _every_country({
    "IN": "Under the BNSS 2023, the BSA 2023 and Articles 20(3) and 22(1) of the Constitution: the suspect is told the "
          "grounds of arrest and about bail, may meet an advocate during questioning (though not throughout it), "
          "cannot be forced to incriminate themselves, and a confession made to the police cannot be used as evidence.",
    "GB": "Under PACE 1984 and its Code C (England and Wales): the suspect is cautioned that they do not have to say "
          "anything but it may harm their defence if they do not mention when questioned something they later rely "
          "on in court, has the right to free and independent legal advice, and the interview is recorded.",
    "IE": "Under Irish law and the Garda custody regulations: the suspect is cautioned that they need not say anything "
          "unless they wish to but anything they say may be given in evidence, may consult a solicitor before and "
          "during the interview (free under the Garda Station Legal Advice Scheme), and the interview is usually "
          "video-recorded.",
    "US": "Under the Fifth and Sixth Amendments and Miranda v. Arizona: before questioning in custody the suspect is "
          "told they have the right to remain silent, that anything they say can be used against them in court, and "
          "that they may have a lawyer before and during questioning, free if they cannot afford one.",
    "CA": "Under the Canadian Charter of Rights and Freedoms (sections 10(a) and 10(b)): on arrest or detention the "
          "suspect is promptly told why, is told of the right to a lawyer without delay (with free duty counsel and "
          "legal aid), and may remain silent.",
    "AU": "Under the police powers law of the state or territory (the Crimes Act 1914 for Commonwealth offences): the "
          "suspect is cautioned that they do not have to say or do anything and that anything they say or do may be "
          "used in evidence, may contact a lawyer and a friend or relative before questioning, and the interview is "
          "usually recorded.",
    "NZ": "Under the New Zealand Bill of Rights Act 1990 (section 23) and the Chief Justice's practice note on police "
          "questioning: the suspect is told they may remain silent and that what they say may be used in evidence, "
          "and may consult a lawyer without delay and in private, free under the Police Detention Legal Assistance "
          "scheme.",
    "JP": "Under the Constitution of Japan (Article 38) and the Code of Criminal Procedure (Article 198): before "
          "questioning the suspect is told they do not have to say anything against their will, and may ask for a "
          "defence lawyer (a duty lawyer's first visit is free), though a lawyer does not normally sit in on the "
          "police interview.",
    "KR": "Under the Constitution (Article 12) and the Criminal Procedure Act (Articles 243-2 and 244-3): before "
          "questioning the suspect is told they may remain silent without it being held against them and that what "
          "they say may be used as evidence, and may have a lawyer present in the interview.",
    "DE": "Under the Strafprozessordnung (sections 136 and 163a): before the first questioning the suspect is told "
          "what they are accused of, that they need not say anything, that they may consult a lawyer of their choice "
          "(also before the interview) and that they may ask for evidence in their favour.",
    "FR": "Under the Code de procédure pénale (police custody, garde à vue): the suspect is told the offence, how long "
          "they may be held and their rights - to remain silent, to an interpreter, to have a relative and their "
          "employer told, to see a doctor, and to a lawyer from the start of custody and in every interview.",
    "IT": "Under the Codice di procedura penale (articles 64 and 350): before questioning the suspect is told they may "
          "remain silent and that what they say may be used against them, and the police may only question them with "
          "their defence lawyer present.",
    "ES": "Under the Ley de Enjuiciamiento Criminal (article 520): a detained suspect is told in writing why they were "
          "arrested and their rights - to remain silent and not to confess, to a lawyer (free if needed) who is "
          "present when they make a statement, to have a relative told, to an interpreter and to see a doctor.",
    "NL": "Under the Wetboek van Strafvordering (article 29): before questioning the suspect is told they need not "
          "answer (the cautie), may consult a lawyer before the first police interview, and may have the lawyer "
          "present during it.",
    "DK": "Under the Danish Administration of Justice Act (retsplejeloven) and the European Convention on Human "
          "Rights: the suspect is told what they are suspected of and that they need not answer, and may have a "
          "lawyer and an interpreter.",
    "NO": "Under the Norwegian Criminal Procedure Act (straffeprosessloven) and the European Convention on Human "
          "Rights: the suspect is told what the case is about and that they need not make a statement, and may have a "
          "lawyer at every stage, including the interview.",
    "CH": "Under the Swiss Criminal Procedure Code (article 158): before the first interview the suspect is told what "
          "they are accused of, that they may remain silent, that they may appoint a lawyer or ask for duty counsel, "
          "and that they may have an interpreter.",
    "IS": "Under the Icelandic Criminal Procedure Act (no. 88/2008) and the European Convention on Human Rights: the "
          "suspect is told what they are suspected of and that they need not answer, and may have a lawyer present.",
    **_each([code for code in _EU_GENERAL if code != "DK"],      # Denmark is not bound by these directives
            "Under {name}'s code of criminal procedure and the European Union directives on suspects' rights "
            "(2010/64, 2012/13 and 2013/48): before questioning the suspect gets a letter of rights and is told they "
            "may remain silent, may have a lawyer before and during the interview, and may have a free interpreter."),
}, "Under the country's criminal procedure law and international human-rights law: before questioning the suspect is "
   "told what they are suspected of, that they may remain silent, and that they may have a lawyer and an interpreter.")
# Plain Words: the paper that calls a witness to court ({witness_order}, lower case), the words such a witness asks
# about ({witness_terms}: comma-separated, no term contains a comma, the paper among them) and how officials say a
# person is held before trial, fitting "my child is ..." ({custody_phrase}; its last word, the key word, is in the
# country's {TERMS}).
WITNESS_ORDER: dict[str, str] = _every_country({
    "US": "subpoena", "CA": "subpoena", "AU": "subpoena", "GB": "witness summons", "IE": "witness summons",
    "NZ": "witness summons",
}, "summons")
WITNESS_TERMS: dict[str, str] = _every_country({
    "IN": "summons, witness, statement, examination-in-chief, cross-examination, oath, bailable warrant, "
          "witness protection",
    "GB": "witness summons, witness, statement, giving evidence, oath or affirmation, Witness Care Unit, "
          "special measures, witness expenses",
    "IE": "witness summons, witness, statement, giving evidence, oath or affirmation, District Court, witness expenses",
    "US": "subpoena, witness, testify, under oath, perjury, prosecutor, contempt of court, witness fee",
    "CA": "subpoena, witness, testify, oath or affirmation, Crown prosecutor, contempt of court, witness expenses",
    "AU": "subpoena, witness, statement, giving evidence, oath or affirmation, prosecutor, witness expenses",
    "NZ": "witness summons, witness, formal statement, giving evidence, oath or affirmation, Police prosecutor, "
          "witness expenses",
    "JP": "summons, witness, testimony, oath, prosecutor, trial date, fine for not appearing, travel expenses",
    "KR": "summons, witness, testimony, oath, prosecutor, trial date, fine for not appearing, travel expenses",
}, "summons, witness, statement, testimony, oath, prosecutor, court date, witness expenses")
CUSTODY_PHRASE: dict[str, str] = _every_country({
    "IN": "in judicial custody", "GB": "remanded in custody", "IE": "remanded in custody", "AU": "remanded in custody",
    "NZ": "remanded in custody", "US": "held for arraignment", "CA": "held for a bail hearing",
    "JP": "held in detention", "KR": "held in detention",
}, "in pre-trial detention")
# Language Bridge: where to refer suspected forced labour or trafficking, and the law to cite; the first steps for a
# missing child and the child helpline.
TRAFFICKING_HELP: dict[str, str] = _every_country({
    "IN": "the district Anti-Human Trafficking Unit and the labour department, under BNS s.143 (trafficking) and s.146 "
          "(unlawful compulsory labour) and the Bonded Labour System (Abolition) Act 1976",
    "GB": "the National Referral Mechanism (NRM) and the Modern Slavery & Exploitation Helpline (08000 121 700), "
          "under the Modern Slavery Act 2015",
    "IE": "the Garda National Protective Services Bureau and Ireland's National Referral Mechanism for victims of "
          "trafficking, under the Criminal Law (Human Trafficking) Act 2008",
    "US": "the National Human Trafficking Hotline (1-888-373-7888) and the Department of Labor's Wage and Hour "
          "Division, under the Trafficking Victims Protection Act (18 U.S.C. 1589 on forced labor and 1592 on holding "
          "identity documents)",
    "CA": "the Canadian Human Trafficking Hotline (1-833-900-1010) and the police, under the Criminal Code (sections "
          "279.01 to 279.03, which include withholding identity documents)",
    "AU": "the Australian Federal Police (131 237), under the Criminal Code (Divisions 270 and 271: slavery, "
          "servitude, forced labour and trafficking), and the Fair Work Ombudsman (13 13 94) for the unpaid wages",
    "NZ": "the Police and the Labour Inspectorate (Employment New Zealand, 0800 20 90 20), under the Crimes Act 1961 "
          "(dealing in slaves and trafficking in persons, sections 98 and 98D)",
    "JP": "the police and the regional immigration services bureau, under the Penal Code (Article 226-2 on buying and "
          "selling people) and the Labor Standards Act (Article 5 bans forced labour), and the Labour Standards "
          "Inspection Office for the unpaid wages",
    "KR": "the police and the Ministry of Employment and Labor (1350), under the Criminal Act (Article 289 on "
          "trafficking in persons), the Labor Standards Act (Article 7 bans forced labour) and the Act on the "
          "Prevention of Human Trafficking",
    **_each([code for code in _EU_MEMBERS if code not in ("IE", "DK")],
            "the police anti-trafficking unit and the national referral mechanism for victims of trafficking, under "
            "{name}'s criminal code and the European Union Anti-Trafficking Directive (2011/36), and the labour "
            "inspectorate for the unpaid wages"),
    # Denmark is not bound by Directive 2011/36 (its justice and home affairs opt-out): the Council of Europe
    # Convention, which it has ratified, like Norway, Switzerland and Iceland.
    **_each(_OTHER_EUROPE + ("DK",),
            "the police and the national coordination for victims of trafficking, under {name}'s criminal code and the "
            "Council of Europe Convention on Action against Trafficking in Human Beings, and the labour inspectorate "
            "for the unpaid wages"),
}, "the police anti-trafficking unit and the labour inspectorate, under the national law against forced labour and "
   "human trafficking")
MISSING_CHILD_HELP: dict[str, str] = _every_country({
    "IN": "register an FIR at once (a missing child is treated as kidnapped or trafficked until found), alert the "
          "control room on 112 and nearby stations with the child's photo, enter the child on the TrackChild portal "
          "and involve Childline 1098",
    "GB": "record the child as missing at once and treat a young child as high risk, search the area and alert staff "
          "at the exits, circulate the description, and involve the charity Missing People on 116 000",
    "IE": "take the missing-child report at once (there is no waiting period) and alert the control room, search the "
          "area and alert the exits, circulate the description, and involve the missing children hotline 116 000",
    "US": "take the report at once (there is no waiting period), enter the child in the FBI's NCIC database, consider "
          "an AMBER Alert, and call the National Center for Missing & Exploited Children (1-800-843-5678)",
    "CA": "take the report at once (there is no waiting period), search the area and alert the exits, circulate the "
          "description, consider an AMBER Alert, and contact the Canadian Centre for Child Protection "
          "(missingkids.ca)",
    "JP": "take the report at once and alert the control room, search the area and alert the exits, and circulate the "
          "description",
    "KR": "take the report at once and register the child with the police missing-child centre (182), search the "
          "area and alert the exits, and circulate the description",
    # The officer's own steps (the parent is already talking to the police): never "report to the police".
    **_each(("AU", "NZ", "NO", "IS"),
            "take the report at once (there is no waiting period) and alert the control room, search the area and "
            "alert the exits, and circulate the description"),
    **_each([code for code in _EU_MEMBERS if code != "IE"] + ["CH"],
            "take the report at once (there is no waiting period) and alert the control room, search the area and "
            "alert the exits, circulate the description, and involve the missing children hotline 116 000"),
}, "take the report at once and alert the control room, search the area and alert the exits, and circulate the "
   "child's description and photo")


def _both(text: str) -> dict[str, str]:
    return {"female": text, "male": text}


# Safe Reporting, per survivor by gender: {X_support} (the emergency number and the support lines that serve that
# person) and {X_protection} (in plain words, what the law gives that person against domestic abuse, sexual
# harassment and stalking, naming the local order).
SURVIVOR_SUPPORT: dict[str, dict[str, str]] = _every_country({
    "IN": {"female": "112 in an emergency, the women's helpline 181 and free legal aid (NALSA) on 15100",
           "male": "112 in an emergency, free legal aid (NALSA) on 15100 and Tele-MANAS (14416) for emotional "
                   "support"},
    "GB": {"female": "999 in an emergency, the National Domestic Abuse Helpline (0808 2000 247), the National "
                     "Stalking Helpline (0808 802 0300) and Victim Support (08 08 16 89 111)",
           "male": "999 in an emergency, the Men's Advice Line (0808 801 0327), the National Stalking Helpline "
                   "(0808 802 0300) and Victim Support (08 08 16 89 111)"},
    "IE": {"female": "112 or 999 in an emergency, Women's Aid (1800 341 900) and the Rape Crisis Helpline "
                     "(1800 77 8888)",
           "male": "112 or 999 in an emergency, Men's Aid (01 554 3811) and the Rape Crisis Helpline (1800 77 8888)"},
    "US": _both("911 in an emergency, the National Domestic Violence Hotline (1-800-799-7233) and the RAINN sexual "
                "assault hotline (1-800-656-4673), both for any gender"),
    "CA": {"female": "911 in an emergency, victim services through the local police or the province, and a local "
                     "women's shelter",
           "male": "911 in an emergency and victim services through the local police or the province"},
    "AU": {"female": "000 in an emergency and 1800RESPECT (1800 737 732)",
           "male": "000 in an emergency, 1800RESPECT (1800 737 732) and MensLine Australia (1300 78 99 78)"},
    "NZ": {"female": "111 in an emergency, Women's Refuge (0800 733 843), the family violence information line "
                     "(0800 456 450) and Safe to Talk (0800 044 334) for sexual harm",
           "male": "111 in an emergency, the family violence information line (0800 456 450) and Safe to Talk "
                   "(0800 044 334) for sexual harm"},
    "JP": _both("110 in an emergency, DV Consultation Plus (0120-279-889, for any gender), the spousal violence "
                "counselling centre (#8008) and the sexual violence support centre (#8891)"),
    "KR": {"female": "112 in an emergency, the Women's Emergency Hotline 1366 and free legal aid on 132",
           "male": "112 in an emergency and free legal aid from the Korea Legal Aid Corporation on 132"},
    "DE": {"female": "110 (police) or 112 in an emergency, the Hilfetelefon for women on 116 016 and victim support "
                     "(Weisser Ring) on 116 006",
           "male": "110 (police) or 112 in an emergency, the Hilfetelefon for men on 0800 1239900 and victim support "
                   "(Weisser Ring) on 116 006"},
    "FR": {"female": "112 or 17 (police) in an emergency and Violences Femmes Info on 3919",
           "male": "112 or 17 (police) in an emergency and France Victimes on 116 006"},
    "IT": {"female": "112 or 113 (police) in an emergency and the anti-violence and stalking line 1522",
           "male": "112 or 113 (police) in an emergency and a local victim support service"},
    "ES": {"female": "112 or 091 (National Police) in an emergency and the 016 line for violence against women",
           "male": "112 or 091 (National Police) in an emergency and the victim support offices (Oficinas de "
                   "Asistencia a las Víctimas)"},
    "NL": _both("112 in an emergency, Veilig Thuis (0800-2000) for domestic abuse and Slachtofferhulp Nederland "
                "(0900-0101)"),
    "NO": _both("112 in an emergency and the violence and abuse helpline (Vold- og overgrepslinjen) on 116 006"),
    "CH": _both("112 or 117 (police) in an emergency and a cantonal victim-support centre (Opferhilfe)"),
    "IS": _both("112 in an emergency and the Red Cross helpline 1717"),
    **{code: {"female": f"{EMERGENCY_NUMBER[code]} in an emergency and the European helplines for women (116 016) "
                        f"and for victims of crime (116 006), where they run",
              "male": f"{EMERGENCY_NUMBER[code]} in an emergency and the European helpline for victims of crime "
                      f"(116 006), where it runs"} for code in _EU_GENERAL},
}, {"female": "the local emergency number and a local support service for women or for victims of crime",
    "male": "the local emergency number and a local support service for victims of crime"})
_SAME_FOR_ALL = "; the same laws protect men and women"
SURVIVOR_PROTECTION: dict[str, dict[str, str]] = _every_country({
    "IN": {"female": "a protection order from a magistrate under the Protection of Women from Domestic Violence Act "
                     "2005 (a Protection Officer helps her apply); sexual harassment (BNS s.75) and stalking (BNS "
                     "s.78) are crimes, workplace harassment can also go to the Internal Committee under the POSH Act "
                     "2013, and a woman officer records her statement (BNSS s.173(1))",
           "male": "the DV Act 2005, the POSH Act 2013 and BNS s.74, s.75 and s.78 protect women only, so register "
                   "the offences that protect anyone - hurt (BNS s.115), criminal force (s.131), criminal "
                   "intimidation (s.351) and the IT Act for online abuse - and explain proceedings to keep the peace "
                   "(BNSS s.126), a civil-court injunction and free legal aid"},
    "GB": _both("a non-molestation order (and an occupation order for the home) from the family court, and harassment "
                "and stalking are crimes under the Protection from Harassment Act 1997" + _SAME_FOR_ALL),
    "IE": _both("a safety, protection or barring order from the District Court under the Domestic Violence Act 2018, "
                "and harassment and stalking are crimes" + _SAME_FOR_ALL),
    "US": _both("a protective (restraining) order from the local court, and stalking and harassment are crimes under "
                "state and federal law" + _SAME_FOR_ALL),
    "CA": _both("a peace bond (Criminal Code s.810) or a civil protection order under provincial law, and criminal "
                "harassment (stalking) is a crime (Criminal Code s.264)" + _SAME_FOR_ALL),
    "AU": _both("an apprehended violence order (NSW), a domestic violence order (Queensland) or an intervention order "
                "(Victoria) - the name depends on the state - and stalking is a crime" + _SAME_FOR_ALL),
    "NZ": _both("a protection order from the Family Court under the Family Violence Act 2018, or a restraining order "
                "under the Harassment Act 1997" + _SAME_FOR_ALL),
    "JP": _both("a protection order from the district court under the Act on the Prevention of Spousal Violence (for a "
                "spouse or a partner living together), and a warning or a restraining order under the Anti-Stalking "
                "Act" + _SAME_FOR_ALL),
    "KR": _both("a victim protection order under the Domestic Violence Punishment Act, and stalking is a crime under "
                "the Stalking Crime Punishment Act" + _SAME_FOR_ALL),
    "DE": _both("a protection order from the family court under the Protection against Violence Act "
                "(Gewaltschutzgesetz), and the police can ban the abuser from the home for some days; stalking is a "
                "crime (section 238 StGB)" + _SAME_FOR_ALL),
    "FR": _both("an ordonnance de protection from the family judge, and harassment and stalking are crimes"
                + _SAME_FOR_ALL),
    "IT": _both("a protection order (ordine di protezione) from the civil court and a police warning (ammonimento) "
                "against stalking or domestic violence under the 'Codice rosso' rules" + _SAME_FOR_ALL),
    "ES": {"female": "an orden de protección (Criminal Procedure Act, article 544 ter) and, for a woman abused by a "
                     "male partner or ex-partner, the special courts and support of the gender-violence law (Organic "
                     "Law 1/2004); stalking is a crime",
           "male": "an orden de protección (Criminal Procedure Act, article 544 ter), which protects any victim of "
                   "domestic violence, and stalking is a crime; the special gender-violence courts serve women abused "
                   "by a male partner"},
    "NL": _both("a restraining order (a contact or area ban), and the mayor can order the abuser out of the home for "
                "ten days (huisverbod); stalking (belaging) is a crime" + _SAME_FOR_ALL),
    **{code: _both(text) for code, text in _each(
        [code for code in _EU_GENERAL if code != "DK"],
        "a protection or barring order under {name}'s law (a European Protection Order keeps it valid in other "
        "European Union countries), and stalking and harassment are crimes" + _SAME_FOR_ALL).items()},
    "DK": _both("a restraining order (tilhold) or an order removing the abuser from the home (bortvisning) under "
                "Danish law, and stalking and harassment are crimes" + _SAME_FOR_ALL),
    **{code: _both(text) for code, text in _each(
        _OTHER_EUROPE, "a restraining order (a contact or area ban) under {name}'s law, and stalking and threats are "
                       "crimes" + _SAME_FOR_ALL).items()},
}, _both("a protection or restraining order from the local court, and the crimes of assault, harassment and "
         "stalking"))

# ------------------------------------------------- migrant languages (Language Bridge)
# The language a migrant complainant mixes in ({native_language}), by country: one that most officers there do not
# share (India: Odia, not Hindi). Verify locally.
NATIVE_LANGUAGE_FOR_COUNTRY: dict[str, str] = _every_country({
    "IN": "Odia", "GB": "Polish", "IE": "Polish", "US": "Spanish", "CA": "Tagalog", "AU": "Vietnamese",
    "NZ": "Samoan", "JP": "Tagalog", "KR": "Vietnamese",
}, "Arabic")
# Work words in each language: money, the boss (a woman, a man) and "I don't understand" (said by a woman, by a
# man); "also" names a language the speaker hardly knows although most officers there share it.
LANGUAGE_WORDS: dict[str, dict] = {
    "Arabic": {"money": "fulus", "boss": {"female": "mudira", "male": "mudir"},
               "dont_understand": {"female": "mish fahma", "male": "mish fahim"}},
    "Odia": {"money": "tanka", "boss": _both("malika"), "dont_understand": _both("mu bujhi paruni"), "also": "Hindi"},
    "Polish": {"money": "pieniądze", "boss": {"female": "szefowa", "male": "szef"},
               "dont_understand": _both("nie rozumiem")},
    "Samoan": {"money": "tupe", "boss": _both("pule"), "dont_understand": _both("ou te lē malamalama")},
    "Spanish": {"money": "dinero", "boss": {"female": "jefa", "male": "jefe"}, "dont_understand": _both("no entiendo")},
    "Tagalog": {"money": "pera", "boss": _both("amo"), "dont_understand": _both("hindi ko maintindihan")},
    "Vietnamese": {"money": "tiền", "boss": {"female": "bà chủ", "male": "ông chủ"},
                   "dont_understand": _both("tôi không hiểu")},
}
# Names for a character with NpcTemplate.name_pool "migrant", by language and gender: given name first, and no
# surname or first name that the pool of a country with that language uses (so a migrant never looks like a
# relative of a local character).
MIGRANT_NAMES: dict[str, dict[str, list[str]]] = {
    "Arabic": {"female": ["Amal Darwish", "Huda Qasim", "Rasha Saleh", "Mona Barakat", "Souad Othman", "Hiba Yassin",
                          "Dalia Jaber"],
               "male": ["Tariq Saleh", "Walid Qasim", "Ziad Barakat", "Hassan Othman", "Mahmoud Yassin", "Fadi Jaber",
                        "Nabil Darwish"]},
    "Odia": {"female": ["Sasmita Behera", "Puspanjali Sahu", "Mamata Nayak", "Kabita Swain", "Rashmita Pradhan",
                        "Sujata Jena"],
             "male": ["Pramod Behera", "Bikash Sahu", "Ranjan Nayak", "Sanjib Swain", "Pradeep Pradhan", "Manas Jena"]},
    "Polish": {"female": ["Dorota Zielinska", "Monika Kaczmarek", "Ewelina Lewandowska", "Beata Wisniewska",
                          "Izabela Kaminska", "Paulina Wozniak", "Justyna Dabrowska"],
               "male": ["Pawel Zielinski", "Marek Kaczmarek", "Grzegorz Lewandowski", "Lukasz Wisniewski",
                        "Michal Kaminski", "Rafal Wozniak", "Dariusz Dabrowski"]},
    "Samoan": {"female": ["Lagi Sapolu", "Mareta Lemalu", "Telesia Pouono", "Elisapeta Mulitalo", "Salome Aiono",
                          "Ruta Fuimaono"],
               "male": ["Mikaele Fuimaono", "Iosefa Tanuvasa", "Paulo Lauina", "Peni Toleafoa", "Malo Aiono",
                        "Tui Sapolu"]},
    "Spanish": {"female": ["Rosa Ramirez", "Guadalupe Morales", "Yesenia Mendoza", "Marisol Castro", "Juana Ortiz",
                           "Veronica Flores", "Leticia Vasquez"],
                "male": ["Juan Ramirez", "Miguel Morales", "Francisco Mendoza", "Pedro Castro", "Rafael Ortiz",
                         "Ernesto Flores", "Raul Vasquez"]},
    "Tagalog": {"female": ["Maricel Bautista", "Jocelyn Villanueva", "Rowena Aquino", "Lorna Domingo", "Marites Manalo",
                           "Analyn Pascual", "Rhea Dizon"],
                "male": ["Jomar Bautista", "Rodel Villanueva", "Arnel Aquino", "Noel Domingo", "Ronaldo Manalo",
                         "Jericho Pascual", "Dennis Dizon"]},
    "Vietnamese": {"female": ["Lan Hoang", "Hanh Bui", "Ngoc Do", "Huong Ngo", "Thuy Phan", "Trang Vu", "Yen Dang"],
                   "male": ["Khanh Le", "Quang Bui", "Long Ngo", "Son Vo", "Hieu Dang", "Phuc Hoang", "Dung Phan"]},
}


def _add_migrant_names(pools: dict[str, dict[str, list[str]]]) -> None:
    """NAME_POOLS lists every name a character can get: a 'migrant' character in a country of the pool gets one of
    the migrant names of the language that country's migrants speak (no or an unknown country: the "*" language)."""
    for pool, by_gender in pools.items():
        codes = [code for code in COUNTRY_INFO if POOL_FOR_COUNTRY.get(code, "EU") == pool]
        languages = sorted({NATIVE_LANGUAGE_FOR_COUNTRY[code] for code in codes}
                           | ({NATIVE_LANGUAGE_FOR_COUNTRY["*"]} if pool == "EU" else set()))
        for gender, names in by_gender.items():
            extra = [name for language in languages for name in MIGRANT_NAMES[language][gender]]
            names[:] = list(dict.fromkeys(names + extra))


_add_migrant_names(NAME_POOLS)


def native_language(country: str) -> str:
    """{native_language}: the English name of the language a migrant mixes in, in this country ('' when the table
    has no entry for it and no fallback)."""
    return country_text(NATIVE_LANGUAGE_FOR_COUNTRY, country) or ""


def _note_word(forms: dict[str, str], meaning: str, gender: str | None) -> str:
    """One word of a language note with its meaning. A word with a female and a male form is written, in the data
    (gender None), as a 'male/female' pair - 'mudir/mudira' (boss) - which build_scenario cuts to the form that fits
    the story (engine-catalog's gendered_note); for a known gender it is that gender's form, and for an unknown one
    ('') both forms: 'mudir' or 'mudira' (boss)."""
    male, female = forms["male"], forms["female"]
    if male == female:
        return f"'{male}' ({meaning})"
    if gender is None:
        return f"'{male}/{female}' ({meaning})"
    if gender in ("female", "male"):
        return f"'{forms[gender]}' ({meaning})"
    return f"'{male}' or '{female}' ({meaning})"


def _language_note(language: str, speaker: str | None = None, boss: str | None = None) -> str:
    """The language note of a speaker of this language: the boss word follows the boss's gender, "I don't
    understand" the speaker's (None: the data's 'male/female' pairs; '': both forms)."""
    words = LANGUAGE_WORDS[language]
    english = f"English or {words['also']}" if words.get("also") else "English"
    dont = _note_word(words["dont_understand"], "I don't understand", speaker)
    return (f"Speaks very little {english}; mixes in {language} words like '{words['money']}' (money), "
            f"{_note_word(words['boss'], 'boss', boss)}, {dont}.")


def native_language_note(country: str, speaker_gender: str = "", boss_gender: str = "") -> str:
    """{NATIVE_LANGUAGE_NOTE} for one character (R30), as engine-catalog's gendered_note() makes it from the data:
    "I don't understand" in the form for speaker_gender (the gender of the character the note belongs to) and the
    boss word in the form for boss_gender (the gender of the story's character whose role contains 'employer'); an
    unknown gender ('') gives both forms."""
    language = native_language(country)
    if language not in LANGUAGE_WORDS:                     # no word data: the country's note as it is
        return country_first(NATIVE_LANGUAGE_NOTE_FOR_COUNTRY, NATIVE_LANGUAGE_NOTE, country)
    return _language_note(language, speaker_gender or "", boss_gender or "")


# {NATIVE_LANGUAGE_NOTE}: country first, then the name pool (every pool has an entry; country_first). The data form:
# a word with a female and a male form is a 'male/female' pair ('mudir/mudira' (boss), 'mish fahim/mish fahma' (I
# don't understand)) - both forms until build_scenario knows the genders (engine-catalog's gendered_note).
NATIVE_LANGUAGE_NOTE_FOR_COUNTRY: dict[str, str] = {code: _language_note(NATIVE_LANGUAGE_FOR_COUNTRY[code])
                                                    for code in COUNTRY_INFO}
NATIVE_LANGUAGE_NOTE: dict[str, str] = _with_every_pool({
    "EU": _language_note(NATIVE_LANGUAGE_FOR_COUNTRY["*"]),
    **{pool: _language_note(NATIVE_LANGUAGE_FOR_COUNTRY[pool]) for pool in sorted(set(POOL_FOR_COUNTRY.values()))},
})

# Words that follow a character's (random) gender: {A_he}, {A_He}, {A_title}, {A_nephew}...
PRONOUNS = {
    "female": {"he": "she", "him": "her", "his": "her", "He": "She", "Him": "Her", "His": "Her", "hers": "hers",
               "title": "Madam", "nephew": "niece", "brother": "sister", "son": "daughter", "man": "woman"},
    "male": {"he": "he", "him": "him", "his": "his", "He": "He", "Him": "Him", "His": "His", "hers": "his",
             "title": "Sir", "nephew": "nephew", "brother": "brother", "son": "son", "man": "man"},
}
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def pool_for(country: str) -> str:
    return POOL_FOR_COUNTRY.get((country or "").upper(), "EU")


def _pool_text(table: dict[str, str], pool_key: str) -> str:
    return table.get(pool_key) or table["EU"]


def country_first(by_country: dict[str, str], by_pool: dict[str, str], country: str) -> str:
    """TERMS, HELPLINE and NATIVE_LANGUAGE_NOTE (SH01): the country's own entry, else its name pool's."""
    code = (country or "").upper()
    own = by_country.get(code) if isinstance(by_country, dict) else None
    return own or _pool_text(by_pool, pool_for(code))


def country_text(table: dict, country: str):
    """An entry of a per-country table (EMERGENCY_NUMBER, SUSPECT_RIGHTS, SURVIVOR_SUPPORT...): the country's own,
    else the "*" entry (no or an unknown country). None when the table has neither: the lookups below then leave the
    value out instead of failing, so a story's placeholder stays unfilled and validate_catalog() reports it."""
    if not isinstance(table, dict):
        return None
    return table.get((country or "").upper()) or table.get("*")


def survivor_values(country: str, gender: str) -> dict[str, str]:
    """{X_support} and {X_protection} for a character of this gender ('female' or 'male') in this country, as
    {"support": ..., "protection": ...} (build_scenario prefixes the character's letter)."""
    gender = gender if gender in ("female", "male") else "female"
    values = {}
    for key, table in (("support", SURVIVOR_SUPPORT), ("protection", SURVIVOR_PROTECTION)):
        entry = country_text(table, country)
        text = entry.get(gender) if isinstance(entry, dict) else entry
        if isinstance(text, str) and text:
            values[key] = text
    return values


def _rights_law(country: str) -> str:
    """The law a country's SUSPECT_RIGHTS sentence names ("Under <the law>: ..."; '' when there is no sentence)."""
    text = country_text(SUSPECT_RIGHTS, country)
    if not isinstance(text, str):
        return ""
    return text[len("Under "):text.index(":")] if text.startswith("Under ") and ":" in text else text


def country_context(country: str) -> str:
    """One line for the AI director and judge: the country, its money and units, the law to use, the law on a
    suspect's rights and the emergency and police non-emergency numbers ("" when the country is unknown). At most 700
    characters (the director's prompt keeps no more)."""
    code = (country or "").upper()
    info = COUNTRY_INFO.get(code)
    if not info:
        return ""
    name, currency, speed, law = info
    line = f"{name}. Money: {CURRENCIES[currency][1]}. Speeds: {speed}. {law or _GENERAL_LAW.format(name=name)}"
    rights = _rights_law(code)
    emergency, other = country_text(EMERGENCY_NUMBER, code), country_text(NON_EMERGENCY_NUMBER, code)
    if rights:
        line += f" Suspects' rights: {rights}."
    if emergency and other:
        line += f" Emergency: {emergency}; police non-emergency: {other}."
    elif emergency or other:
        line += f" Emergency: {emergency}." if emergency else f" Police non-emergency: {other}."
    return line


def _country_values(country: str) -> dict[str, str]:
    """Every per-country placeholder value: T09's {currency}, {money_small}, {money_medium}, {money_large} and
    {speed_unit}; {TERMS}, {helpline} and {NATIVE_LANGUAGE_NOTE} by the country-first rule (the note writes a
    gendered word as a 'male/female' pair); and the D8 values {emergency_number}, {non_emergency_number},
    {suspect_rights}, {witness_terms}, {witness_order}, {custody_phrase}, {trafficking_help}, {missing_child_help}
    and {native_language}. Per character values: survivor_values(). A value a table cannot give (no entry and no
    "*") is left out."""
    code = (country or "").upper()
    info = COUNTRY_INFO.get(code)
    noun, _, small, medium, large = CURRENCIES[info[1] if info else DEFAULT_CURRENCY]
    helpline = country_first(HELPLINE_FOR_COUNTRY, HELPLINE_FOR_POOL, code)
    values = {"currency": noun, "money_small": small, "money_medium": medium, "money_large": large,
              "speed_unit": info[2] if info else "km/h",
              "TERMS": country_first(TERMS_FOR_COUNTRY, TERMS_FOR_POOL, code), "helpline": helpline,
              "emergency_number": country_text(EMERGENCY_NUMBER, code),
              "non_emergency_number": country_text(NON_EMERGENCY_NUMBER, code),
              "suspect_rights": country_text(SUSPECT_RIGHTS, code),
              "witness_terms": country_text(WITNESS_TERMS, code), "witness_order": country_text(WITNESS_ORDER, code),
              "custody_phrase": country_text(CUSTODY_PHRASE, code),
              "trafficking_help": country_text(TRAFFICKING_HELP, code),
              "missing_child_help": country_text(MISSING_CHILD_HELP, code),
              "NATIVE_LANGUAGE_NOTE": country_first(NATIVE_LANGUAGE_NOTE_FOR_COUNTRY, NATIVE_LANGUAGE_NOTE, code),
              "native_language": native_language(code)}
    return {key: text for key, text in values.items() if isinstance(text, str) and text}


def _starts_sentence(text: str, start: int) -> bool:
    """True when text[start] begins a sentence: the start of the text (after any opening quote or bracket), or
    after '. ', '! ' or '? ' - not after an ellipsis ('I... she')."""
    before = text[:start]
    if not before.strip(" \"'“‘(["):
        return True
    trimmed = before.rstrip()
    return trimmed != before and trimmed[-1] in ".!?" and not trimmed.endswith(("..", "…"))


# A gender switch: {A?text when A is a man|text when A is a woman} (A-D). A branch may hold placeholders ({B},
# {B_he}...) but no other switch; either branch may be empty.
_PLAIN = r"(?:[^{}|]|\{[A-Za-z_][A-Za-z0-9_]*\})*"
SWITCH = re.compile(rf"\{{([A-D])\?({_PLAIN})\|({_PLAIN})\}}")


def _switch(text: str, values: dict[str, str], sentences: bool) -> str:
    """Pick each gender switch's branch from the character's gender (values["A_he"] is "he" or "she"); a switch
    whose character is unknown is left as it is. An empty branch takes one of the spaces around it along."""
    out, last = [], 0
    for m in SWITCH.finditer(text):
        he = values.get(f"{m.group(1)}_he")
        if he not in ("he", "she"):
            continue
        branch = m.group(2) if he == "he" else m.group(3)
        before, end = text[last:m.start()], m.end()
        if not branch.strip():
            branch, after = "", text[end:end + 1]
            if before.endswith(" ") and (not after or after in " .,;:!?)"):
                before = before[:-1]                # "night. {A?...|} Next" -> "night. Next"
            elif not "".join(out) + before and after == " ":
                end += 1                            # "{A?...|} Next" -> "Next"
        else:
            done = "".join(out) + before
            if sentences and branch[:1].islower() and _starts_sentence(done, len(done)):
                branch = branch[0].upper() + branch[1:]
        out += [before, branch]
        last = end
    out.append(text[last:])
    return "".join(out)


def _fill(text: str, values: dict[str, str], *, sentences: bool = True) -> str:
    """Replace {A}, {A_he}, {currency}... (unknown placeholders are left as they are) and pick each gender switch's
    branch ({A?...|...}: the branch is part of the text, so its placeholders are filled like any other). A
    placeholder that starts a sentence gets a capital letter ('... her. {A_he} is lying' -> '... her. She is
    lying'); labels such as role names (sentences=False) keep their small first letter."""
    if "?" in text:
        text = _switch(text, values, sentences)

    def value(match: re.Match) -> str:
        word = values.get(match.group(1))
        if word is None:
            return match.group(0)
        if sentences and word[:1].islower() and _starts_sentence(text, match.start()):
            return word[0].upper() + word[1:]
        return word
    filled = PLACEHOLDER.sub(value, text)
    # A switch that came in with a value (a story's country text) - values are filled before they are used.
    return _switch(filled, values, sentences) if "{" in filled and "?" in filled else filled


# ---------------------------------------------------------- per-country texts
# The department's country's numbers, law and services (D8), from the per-country data tables above - verify
# locally, laws, numbers and services change. Each table maps a country code to a text, with a fallback entry ("*")
# for every other country and for none; the per-character tables (SURVIVOR_*) map it to a text or to
# {"female": ..., "male": ...}. A table by country never answers for another country, not even one that shares its
# name pool (Austria does not get Germany's numbers, law or helpline). A table that a copy of this file does not
# have yet is skipped: its placeholders then stay unfilled, and validate_catalog() reports any story that uses them.
COUNTRY_TABLES: dict[str, str] = {           # placeholder -> data table
    "emergency_number": "EMERGENCY_NUMBER", "non_emergency_number": "NON_EMERGENCY_NUMBER",
    "suspect_rights": "SUSPECT_RIGHTS", "witness_terms": "WITNESS_TERMS", "witness_order": "WITNESS_ORDER",
    "custody_phrase": "CUSTODY_PHRASE", "trafficking_help": "TRAFFICKING_HELP",
    "missing_child_help": "MISSING_CHILD_HELP",
}
PERSON_TABLES: dict[str, str] = {"support": "SURVIVOR_SUPPORT", "protection": "SURVIVOR_PROTECTION"}  # {X_support}
# Placeholders with a table by country in front of the older table by name pool: (tables by country, tables by
# pool). The country's own entry wins, else its name pool's: TABLE_FOR_COUNTRY.get(country) or
# TABLE_FOR_POOL[pool_for(country)] (SH01).
POOLED_TABLES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "TERMS": (("TERMS_FOR_COUNTRY",), ("TERMS_FOR_POOL",)),
    "helpline": (("HELPLINE_FOR_COUNTRY",), ("HELPLINE_FOR_POOL",)),
    "NATIVE_LANGUAGE_NOTE": (("NATIVE_LANGUAGE_NOTE_FOR_COUNTRY",), ("NATIVE_LANGUAGE_NOTE_FOR_POOL",
                                                                     "NATIVE_LANGUAGE_NOTE")),
    "native_language": (("NATIVE_LANGUAGE_FOR_COUNTRY", "NATIVE_LANGUAGE"), ("NATIVE_LANGUAGE_FOR_POOL",)),
}
_FALLBACK_KEYS = ("*", "")                   # a table's entry for every other country (and for none)
_NOTE_LANGUAGE = re.compile(r"\bmixes in ([A-Z][\w'-]*(?: [A-Z][\w'-]*)?) words\b")


def _tables(*names: str) -> list[dict]:
    """The data tables of this module with these names that exist (a copy of this file may not have them all)."""
    return [table for table in (globals().get(name) for name in names) if isinstance(table, dict)]


def _entry(tables: list[dict], keys: tuple[str, ...]):
    """The first non-empty entry of these tables for these keys, in the order of the keys (None when none)."""
    for key in dict.fromkeys(keys):
        for table in tables:
            if table.get(key):
                return table[key]
    return None


def _lookup(country: str, *names: str, pools: tuple[str, ...] = ()):
    """A country's entry in the data tables by country (names) and the older tables by name pool (pools), None
    when none answers. A table by country answers for the country's own code only - never for another country of
    its name pool; a table by pool for the code, then the name pool (its fallback: "*", "" or "EU"). A table by
    country's fallback ("*", "" for no country) comes last."""
    code = (country or "").upper()
    by_country, by_pool = _tables(*names), _tables(*pools)
    return (_entry(by_country, (code,) if code else ()) or _entry(by_pool, (code, pool_for(code), "*", "", "EU"))
            or _entry(by_country, _FALLBACK_KEYS))


def _table_names(table: str) -> tuple[str, str]:
    return table, f"{table}_FOR_COUNTRY"


def country_texts(country: str) -> dict[str, str]:
    """The per-country placeholder values of a department's country ('' or an unknown country: the fallback
    entries): {TERMS}, {helpline}, {NATIVE_LANGUAGE_NOTE}, {native_language}, the COUNTRY_TABLES placeholders and
    T09's {currency}, {money_small}, {money_medium}, {money_large} and {speed_unit}."""
    code = (country or "").upper()
    values: dict[str, str] = {}
    for key, (names, pools) in POOLED_TABLES.items():
        text = _lookup(code, *names, pools=pools)
        if isinstance(text, str):
            values[key] = text
    if "native_language" not in values:                  # "... mixes in Polish words ..." -> "Polish"
        found = _NOTE_LANGUAGE.search(values.get("NATIVE_LANGUAGE_NOTE", ""))
        if found:
            values["native_language"] = found.group(1)
    for key, table in COUNTRY_TABLES.items():
        text = _lookup(code, *_table_names(table))
        if isinstance(text, str):
            values[key] = text
    return {**values, **_country_values(code)}


# A word pair in a language note: 'mudir/mudira' (boss) - the man's form, then the woman's, then the meaning.
_WORD_PAIR = re.compile(r"'([^'/]+)/([^'/]+)' \(([^)]*)\)")


def gendered_note(note: str, speaker: str = "", employer: str = "") -> str:
    """A language note with each 'male/female' word pair cut to the form that fits the story: the word for boss
    follows the employer's gender, any other word ('I don't understand') the speaker's - both forms ("'szef' or
    'szefowa'") when that person's gender is not known."""
    def pick(m: re.Match) -> str:
        male, female, meaning = m.groups()
        gender = employer if re.search(r"\b(boss|employer)\b", meaning, re.I) else speaker
        word = {"male": f"'{male}'", "female": f"'{female}'"}.get(gender, f"'{male}' or '{female}'")
        return f"{word} ({meaning})"
    return _WORD_PAIR.sub(pick, note)


def person_texts(country: str, gender: str) -> dict[str, str]:
    """{X_support} and {X_protection} (without the "X_") for someone of this gender in the department's country."""
    values = {}
    for key, table in PERSON_TABLES.items():
        entry = _lookup(country, *_table_names(table))
        if isinstance(entry, dict):
            entry = entry.get(gender) or entry.get("any")
        if isinstance(entry, str) and entry:
            values[key] = entry
    return values


def _story_values(variant: Variant, country: str, values: dict[str, str]) -> dict[str, str]:
    """A story's own per-country placeholders (Variant.country_values): each one from the country's entry, else
    its name pool's, else "*"; filled with the values known so far."""
    table = variant.country_values or {}
    code = (country or "").upper()
    entries = [table.get(key) for key in dict.fromkeys((code, pool_for(code), "*"))]
    found: dict[str, str] = {}
    for entry in entries:
        for key, text in (entry.items() if isinstance(entry, dict) else ()):
            if isinstance(text, str) and key not in found:
                found[key] = _fill(text, values)
    return found


# ------------------------------------------------------------------ the cast
def _first(name: str) -> str:
    return name.split(" ", 1)[0]


def _surname(name: str) -> str:
    return name.split(" ", 1)[1] if " " in name else ""


def _family_key(pool_key: str, name: str) -> str:
    """The family a name belongs to ('Gurpreet Singh' and 'Harpreet Kaur' are one family: 'Kaur|Singh')."""
    surname = _surname(name)
    found = _FAMILY_OF_SURNAME.get(pool_key, {}).get(surname)
    return found[1] if found else surname


def _family_order(npcs: tuple[NpcTemplate, ...]) -> list[NpcTemplate]:
    """The order in which the characters get names: as written, except that a relative comes after the character
    whose family they belong to."""
    ids = {t.id for t in npcs}
    named: set[str] = set()
    pending, order = list(npcs), []
    while pending:
        ready = next((t for t in pending if t.family_of in ("", t.id) or t.family_of not in ids
                      or t.family_of in named), pending[0])        # pending[0]: a loop (A of B, B of A) is broken
        pending.remove(ready)
        order.append(ready)
        named.add(ready.id)
    return order


def migrant_names(country: str) -> dict[str, list[str]]:
    """The names for a 'migrant' character in a department's country: MIGRANT_NAMES of the language its migrants
    speak ({native_language}), by gender ({} when this copy has no such names)."""
    language = country_texts(country).get("native_language", "")
    for table in _tables("MIGRANT_NAMES"):
        entry = table.get(language) or next((e for key, e in table.items()
                                             if isinstance(key, str) and key.lower() == language.lower()), None)
        if isinstance(entry, dict):
            return {gender: [n for n in entry.get(gender) or () if isinstance(n, str) and n.strip()]
                    for gender in ("female", "male")}
    return {}


def _migrant_family_name(surname: str, gender: str, migrants: dict[str, list[str]]) -> str:
    """A migrant's family name in the form a relative of this gender carries: as it is when the migrant names of
    that gender use it (Kaczmarek, Bui), else the form that differs only in its last letters (Polish Zielinska ->
    Zielinski); a name with no such form (Samoan Lemalu, Vietnamese Vu) stays as it is."""
    forms = sorted({_surname(name) for name in migrants.get(gender, ())})
    if surname in forms or len(surname) <= 5:
        return surname
    return next((form for form in forms if form[:-2] == surname[:-2] and form != surname), surname)


def _cast(variant: Variant, pool_key: str, rng: random.Random,
          migrants: dict[str, list[str]] | None = None) -> list[tuple[NpcTemplate, str, str]]:
    """(template, gender, full name) for each character. Unrelated characters come from the pool's cast with
    different first names, and never look like members of a family in the story; a relative (family_of) gets the
    family's surname and a first name from the same community. The first member of a family gets a surname of its
    own that fits both genders (not Singh/Kaur, Devi/Kumar...), so all relatives share exactly that surname.
    A 'migrant' character (name_pool) gets one of the migrant names instead, and a relative of theirs a migrant
    first name with their family name in the relative's own form (_migrant_family_name). Stories without relatives
    or migrants get the same cast as before."""
    cast = CAST.get(pool_key) or CAST["EU"]
    migrants = migrants or {}
    anchors = {t.family_of for t in variant.npcs if t.family_of and t.family_of != t.id}
    used_names: set[str] = set()
    used_first: set[str] = set()
    used_families: set[str] = set()
    kin_families: set[str] = set()
    chosen: dict[str, tuple[str, str]] = {}
    migrant_ids: set[str] = set()
    for t in _family_order(variant.npcs):
        gender = t.gender if t.gender in ("female", "male") else rng.choice(("female", "male"))
        relative = chosen.get(t.family_of) if t.family_of != t.id else None
        if relative and t.family_of in migrant_ids and migrants.get(gender):
            surname = _migrant_family_name(_surname(relative[1]), gender, migrants)
            firsts = list(dict.fromkeys(_first(n) for n in migrants[gender]))
            options = [f for f in firsts if f not in used_first and f"{f} {surname}" not in used_names] or firsts
            name = f"{rng.choice(options)} {surname}".strip()
            migrant_ids.add(t.id)
        elif relative:
            surname = _surname(relative[1])
            found = _FAMILY_OF_SURNAME.get(pool_key, {}).get(surname)
            if found:
                group, family = found
                surname = _surname_form(family, gender)
                firsts = list(group[1] if gender == "female" else group[2])
            else:
                firsts = [_first(n) for n in cast[gender]]
            options = [f for f in firsts if f not in used_first and f"{f} {surname}" not in used_names]
            options = options or [_first(n) for n in cast[gender] if _first(n) not in used_first] or firsts
            name = f"{rng.choice(options)} {surname}"
        elif t.name_pool == "migrant" and migrants.get(gender):
            options = [n for n in migrants[gender] if n not in used_names]
            fresh = [n for n in options if _first(n) not in used_first]
            name = rng.choice(fresh or options or migrants[gender])
            migrant_ids.add(t.id)
        else:
            options = [n for n in cast[gender] if n not in used_names]
            if t.id in anchors:         # first of a family: a family of its own, with a surname for both genders
                fresh = [n for n in options if _first(n) not in used_first and "|" not in _family_key(pool_key, n)
                         and _family_key(pool_key, n) not in used_families]
            else:                       # not one of the story's families
                fresh = [n for n in options if _first(n) not in used_first
                         and _family_key(pool_key, n) not in kin_families]
            name = rng.choice(fresh or options)
        used_names.add(name)
        used_first.add(_first(name))
        used_families.add(_family_key(pool_key, name))
        if relative or t.id in anchors:
            kin_families.add(_family_key(pool_key, name))
        chosen[t.id] = (gender, name)
    return [(t, *chosen[t.id]) for t in variant.npcs]


# ------------------------------------------------------------------ sides
SIDES = ("complainant", "accused", "neutral")
_SIDE_OF_STANCE = {"arguing": "complainant", "defending": "accused", "neutral": "neutral"}


def side_of(template: NpcTemplate) -> str:
    """The character's side: its own (NpcTemplate.side), else the one its stance implies."""
    return template.side or _SIDE_OF_STANCE.get(template.stance, "neutral")


def fight_pair(variant: Variant) -> list[str]:
    """Who starts the scripted fight and threat, and against whom: the story's own pair, else the first
    complainant-side and the first accused-side character, else the first two ([] with one character)."""
    if variant.fight_pair:
        return list(variant.fight_pair)
    sides = [(t.id, side_of(t)) for t in variant.npcs]
    starter = next((i for i, side in sides if side == "complainant"), None)
    target = next((i for i, side in sides if side == "accused"), None)
    if starter and target:
        return [starter, target]
    return [t.id for t in variant.npcs][:2] if len(variant.npcs) >= 2 else []


def build_scenario(game_key: str, *, country: str = "", seed: int, variant_id: str | None = None,
                   truth_set: int | None = None) -> dict:
    """Make a concrete, reproducible scenario (plain dict, safe to store as JSON). truth_set forces one of the
    variant's truth sets (tests and checks); normally the seed picks it."""
    game = GAMES[game_key]
    rng = random.Random(seed)
    variant = next((v for v in game.variants if v.id == variant_id), None) or rng.choice(game.variants)
    code = (country or "").upper()
    pool_key = pool_for(code)
    values: dict[str, str] = country_texts(code)
    migrants = migrant_names(code) if any(t.name_pool == "migrant" for t in variant.npcs) else {}
    cast = _cast(variant, pool_key, rng, migrants)
    for t, gender, name in cast:
        values[t.id] = _first(name)
        for key, word in PRONOUNS[gender].items():
            values[f"{t.id}_{key}"] = word
        for key, text in person_texts(code, gender).items():
            values[f"{t.id}_{key}"] = text
    values.update(_story_values(variant, code, values))     # after T09's values: a story may set its own
    # The language note's 'male/female' word pairs: the boss word follows the employer, the rest the speaker.
    note = values.get("NATIVE_LANGUAGE_NOTE", "")
    employer = next((gender for t, gender, _ in cast if re.search(r"\bemployer\b", t.role, re.I)), "")
    if note:
        values["NATIVE_LANGUAGE_NOTE"] = gendered_note(note, employer=employer)
    # The answer key: one of the variant's truth sets, drawn after the names so a seed keeps its cast.
    index = None
    answer: dict = {}
    if variant.truth_sets:
        index = rng.randrange(len(variant.truth_sets)) if truth_set is None else truth_set
        answer = variant.truth_sets[index] if isinstance(variant.truth_sets[index], dict) else {}  # validate reports it
    questions = _pick_questions(variant, rng, values)          # drawn last as well
    npcs = []
    for t, gender, name in cast:
        override = answer.get(t.id) if isinstance(answer.get(t.id), dict) else {}
        mine = {**values, "NATIVE_LANGUAGE_NOTE": gendered_note(note, gender, employer)} if note else values
        npcs.append({
            "id": t.id, "name": name, "first_name": values[t.id], "role": _fill(t.role, mine, sentences=False),
            "stance": t.stance, "gender": gender, "age": t.age,
            "personality": _fill(t.personality, mine, sentences=False), "truth": override.get("truth", t.truth),
            "secret": _fill(override.get("secret", t.secret), mine), "opening": _fill(t.opening, mine),
            "language_note": _fill(t.language_note, mine), "family_of": t.family_of,
            "fallback_lines": [_fill(line, mine) for line in t.fallback_lines], "side": side_of(t),
            "enters_at": t.enters_at, "opening_emotion": t.opening_emotion,
            "opening_action": _fill(t.opening_action, mine, sentences=False),
        })
    hidden_truth = answer.get("hidden_truth") if isinstance(answer.get("hidden_truth"), str) else variant.hidden_truth
    clue = answer.get("clue") if isinstance(answer.get("clue"), str) else variant.clue
    terms = _fill(variant.terms, values, sentences=False)
    return {
        "game": game.key, "variant": variant.id, "seed": seed, "country": code,
        "setting": _fill(variant.setting, values, sentences=False), "incident": _fill(variant.incident, values),
        "hidden_truth": _fill(hidden_truth, values), "task": _fill(game.task, values),
        "ideal_actions": [_fill(a, values) for a in variant.ideal_actions], "npcs": npcs,
        "clue": _fill(clue, values), "truth_set": index, "country_context": country_context(code),
        "terms": [word.strip() for word in terms.split(",") if word.strip()],
        "criteria_notes": {key: _fill(text, values) for key, text in game.criteria_notes.items()},
        "event_lines": {event: _fill(line, values) for event, line in variant.event_lines.items()},
        "questions": questions, "room": variant.room, "fight_pair": fight_pair(variant),
    }


def _pick_questions(variant: Variant, rng: random.Random, values: dict[str, str]) -> list[str]:
    """One question from each of the story's groups, the groups in an order drawn from the seed (filled); also sets
    {Q1}, {Q2}... and {QUESTIONS} in values. [] for a story without questions (no draw: its seeds stay the same)."""
    if not variant.questions:
        return []
    questions = [_fill(str(rng.choice(group)), values) for group in variant.questions if group]
    rng.shuffle(questions)
    values.update({f"Q{number}": question for number, question in enumerate(questions, 1)})
    values["QUESTIONS"] = "; ".join(f"({number}) {question}" for number, question in enumerate(questions, 1))
    return questions


def public_npcs(scenario: dict) -> list[dict]:
    """What the browser may see about each character - never their truthfulness, secrets or scripted lines.
    family_of (the letter of a relative, or "") lets the 3D stage give relatives the same skin tone; enters_at (the
    turn their call comes in, 0 = from the start) lets the page show who is not on the line yet."""
    return [{"id": n["id"], "name": n["name"], "first_name": n["first_name"], "role": n["role"],
             "gender": n["gender"], "age": n["age"], "family_of": n.get("family_of") or "",
             "enters_at": n.get("enters_at") or 0} for n in scenario["npcs"]]


def opening_lines(scenario: dict) -> list[dict]:
    """The scripted first lines, so a game starts instantly (no AI wait) - of the characters there from the start
    (a caller whose call comes in later says their opening line on that turn)."""
    return [{"npc": n["id"], "text": n["opening"], "emotion": opening_emotion(n),
             "action": n.get("opening_action") or ""} for n in scenario["npcs"] if not n.get("enters_at")]


def opening_emotion(npc: dict) -> str:
    """How a character says their opening line: their own opening emotion, else upset when arguing, else calm."""
    return npc.get("opening_emotion") or ("upset" if npc.get("stance") == "arguing" else "calm")


# ---------------------------------------------------------- the play screen
# The play screen's words (D6), the front-desk wording unless a game says otherwise (Game.ui). The page builds the
# rest from people_here: "Speak to {people_here}… (Enter to send · Shift+Enter for a new line)", "{People_here} are
# reacting…" and "Your turn: speak to {people_here}.". An event key gives that event's banner.
UI_DEFAULTS: dict[str, str] = {
    "cast_label": "People at the desk",
    "people_here": "the people at the desk",
    "decision_hint": "e.g. Register the complaint, take statements separately, check CCTV, refer the person to "
                     "support…",
    "begin_label": "Begin the scene",
    "fight": "FIGHT AT THE DESK!", "threat": "A THREAT WAS MADE", "walkout": "SOMEONE IS WALKING OUT",
    "breakdown": "SOMEONE BROKE DOWN", "interruption": "INTERRUPTION", "new_call": "NEW CALL COMING IN",
    "objection": "OBJECTION", "evidence": "NEW EVIDENCE",
}
UI_KEYS = frozenset(("cast_label", "people_here", "decision_hint", "begin_label", *EVENTS))
# The emotions a line can show (engine.EMOTIONS - a test keeps both in step).
OPENING_EMOTIONS = ("calm", "upset", "angry", "nervous", "defensive", "confused", "scared", "relieved", "crying")
# The 3D sets (D7): Variant.room names one; "" = the game's default set.
ROOMS = ("front_desk", "help_desk", "interview_room", "control_room", "briefing_room", "festival_booth", "classroom")


def ui_texts(game_key: str) -> dict[str, str]:
    """The play screen's words for a game: UI_DEFAULTS with the game's own (Game.ui) on top."""
    game = GAMES.get(game_key)
    return {**UI_DEFAULTS, **(game.ui if game else {})}


# ------------------------------------------------------------- self-check
SET_TEXT_KEYS = ("hidden_truth", "clue")          # what a truth set may replace besides a character's truth/secret
# Role labels are shown to the trainee: they must not say who lies.
GIVEAWAY_ROLE = re.compile(r"\b(liar|lying|lies|thief|thieves|culprit|guilty|innocent|exaggerat\w*|honest|"
                           r"truthful|fraudster|perpetrator)\b", re.I)
# "Madam/Sir", "nephew/niece"...: wrong for one of the genders - use the gendered placeholders instead.
GENDERED_WORDS = frozenset((
    "he", "she", "him", "her", "his", "hers", "man", "woman", "men", "women", "boy", "girl", "sir", "madam", "mr", "mrs",
    "ms", "nephew", "niece", "brother", "sister", "son", "daughter", "father", "mother", "uncle", "aunt", "husband",
    "wife", "boyfriend", "girlfriend", "grandson", "granddaughter", "grandfather", "grandmother", "male", "female"))
_SLASH = re.compile(r"\b([A-Za-z]+)\s*/\s*([A-Za-z]+)\b")
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "a.m.", "p.m.", "approx.", "no.")
_CHECK_COUNTRIES = ("IN", "GB", "IE", "US", "CA", "AU", "NZ", "DE", "FR", "IT", "ES", "NL", "JP", "KR", "PL", "")
MAX_LINE = 280                                     # the longest scripted line (fallback_lines, event_lines), filled


def gendered_slashes(text: str) -> list[str]:
    """Slash alternatives of gendered words in a text ('Madam/Sir', 'nephew/niece')."""
    return [m.group(0) for m in _SLASH.finditer(text or "")
            if m.group(1).lower() in GENDERED_WORDS and m.group(2).lower() in GENDERED_WORDS]


def lowercase_sentence_starts(text: str) -> list[str]:
    """Sentences that start with a small letter ('... her. she is ...'); an ellipsis does not end a sentence."""
    found = []
    for m in re.finditer(r"[.!?]\s+([a-z])", text or ""):
        before = text[:m.start() + 1]
        if before.endswith(("..", "…")) or before.lower().endswith(_ABBREVIATIONS):
            continue
        found.append(text[max(0, m.start() - 25):m.end() + 15])
    return found


def _template_texts(game: Game, v: Variant) -> list[str]:
    texts = [game.task, v.setting, v.incident, v.hidden_truth, v.clue, *v.ideal_actions, v.terms,
             *(str(x) for x in game.criteria_notes.values())]
    for n in v.npcs:
        texts += [n.role, n.personality, n.secret, n.opening, n.language_note, *map(str, n.fallback_lines)]
    for answer in v.truth_sets:
        for entry in (answer.values() if isinstance(answer, dict) else ()):
            if isinstance(entry, str):
                texts.append(entry)
            elif isinstance(entry, dict):
                texts += [str(x) for x in entry.values()]
    for entry in v.country_values.values():
        texts += [str(x) for x in (entry.values() if isinstance(entry, dict) else ())]
    texts += [str(x) for x in v.event_lines.values()]
    texts += [str(x) for group in v.questions for x in (group if isinstance(group, tuple) else (group,))]
    return texts


def _scenario_texts(s: dict) -> list[str]:
    """The sentences of a built scenario (labels such as role names are not sentences)."""
    texts = [s["incident"], s["hidden_truth"], s["task"], s["clue"], *s["ideal_actions"],
             *s.get("criteria_notes", {}).values(), *s.get("event_lines", {}).values(), *s.get("questions", ())]
    for n in s["npcs"]:
        texts += [n["secret"], n["opening"], n["language_note"], *n.get("fallback_lines", ())]
    return texts


def _question_problems(where: str, game: Game, v: Variant) -> list[str]:
    """Question groups are non-empty tuples of texts, and no text asks for a question the story does not have."""
    groups = v.questions
    if not isinstance(groups, tuple) or not all(isinstance(g, tuple) and g and all(isinstance(q, str) and q.strip()
                                                                                    for q in g) for g in groups):
        return [f"{where}: questions must be non-empty groups (tuples) of texts"]
    asked = {int(n) for t in _template_texts(game, v) for n in re.findall(r"\{Q(\d+)\}", t)}
    problems = [f"{where}: {{Q{n}}} but the story has {len(groups)} question group(s)"
                for n in sorted(asked) if not 1 <= n <= len(groups)]
    if not groups and any("{QUESTIONS}" in t for t in _template_texts(game, v)):
        problems.append(f"{where}: {{QUESTIONS}} but the story has no questions")
    return problems


def _scripted_line_problems(where: str, game: Game, v: Variant) -> list[str]:
    """fallback_lines are texts; event_lines are texts for events the game schedules."""
    problems = []
    for n in v.npcs:
        if not isinstance(n.fallback_lines, tuple) or not all(isinstance(x, str) and x.strip()
                                                               for x in n.fallback_lines):
            problems.append(f"{where}/{n.id}: fallback_lines must be a tuple of non-empty texts")
    if not isinstance(v.event_lines, dict) or not all(isinstance(x, str) and x.strip()
                                                      for x in v.event_lines.values()):
        return problems + [f"{where}: event_lines maps an event to a non-empty text"]
    scheduled = set(game.events.values())
    problems += [f"{where}: event_lines for {event!r}, an event the game does not schedule"
                 for event in v.event_lines if event not in scheduled]
    return problems


def _long_lines(s: dict) -> list[str]:
    """Scripted lines (filled) longer than MAX_LINE."""
    lines = [*s.get("event_lines", {}).values(), *(x for n in s["npcs"] for x in n.get("fallback_lines", ()))]
    return [line for line in lines if len(line) > MAX_LINE]


def _fight_pair_problems(where: str, v: Variant) -> list[str]:
    """A story's own fight pair: two different characters of the story, one on each side."""
    if not v.fight_pair:
        return []
    sides = {t.id: side_of(t) for t in v.npcs}
    pair = v.fight_pair
    if not isinstance(pair, tuple) or len(pair) != 2 or not all(x in sides for x in pair) or pair[0] == pair[1]:
        return [f"{where}: fight_pair must be (starter, target), two different characters of the story"]
    if {sides[pair[0]], sides[pair[1]]} != {"complainant", "accused"}:
        return [f"{where}: fight_pair {pair[0]} ({sides[pair[0]]}) and {pair[1]} ({sides[pair[1]]}) are not on "
                f"opposite sides"]
    return []


def _ui_problems(game: Game) -> list[str]:
    """Game.ui only uses UI_DEFAULTS' keys, with plain texts (no placeholders: they are the same for every story);
    people_here goes after "Speak to", so it starts with a small letter."""
    if not isinstance(game.ui, dict):
        return [f"{game.key}: ui maps a key of UI_DEFAULTS to a text"]
    problems = [f"{game.key}: unknown ui key {key!r}" for key in game.ui if key not in UI_KEYS]
    problems += [f"{game.key}: ui {key!r} must be a plain non-empty text" for key, text in game.ui.items()
                 if not isinstance(text, str) or not text.strip() or "{" in text]
    people = game.ui.get("people_here")
    if isinstance(people, str) and people[:1].isupper():
        problems.append(f"{game.key}: ui 'people_here' must start with a small letter ({people!r})")
    if not isinstance(game.show_tension, bool):
        problems.append(f"{game.key}: show_tension must be True or False")
    return problems


def _label_texts(s: dict) -> list[str]:
    """The labels of a built scenario: the setting, role names, personalities and the legal words."""
    return [s["setting"], *s.get("terms", []), *(t for n in s["npcs"] for t in (n["role"], n["personality"]))]


def _unfilled(texts: list[str]) -> set[str]:
    """What is left of a placeholder in filled texts: any '{' is one ('{emergency_number}', '{A?...|...}')."""
    return {m.group(0) for t in texts for m in re.finditer(r"\{[^{}]{0,40}\}?", t)}


def _where_countries(codes: list[str]) -> str:
    every = [*COUNTRY_INFO, ""]
    if set(codes) >= set(every):
        return "every country"
    return ", ".join(code or "no country" for code in codes)


def _country_problems() -> list[str]:
    """The per-country data: every table that exists answers for every country the app supports (its own entry or
    the fallback), and the word in each country's {custody_phrase} is one of its {TERMS}."""
    problems = []
    for name in (*COUNTRY_TABLES.values(), *PERSON_TABLES.values()):
        if not _tables(*_table_names(name)):
            continue
        for code in (*COUNTRY_INFO, ""):
            entry = _lookup(code, *_table_names(name))
            genders = (entry.get("female") or entry.get("any"), entry.get("male") or entry.get("any")) \
                if isinstance(entry, dict) else (entry,)
            if not all(isinstance(text, str) and text.strip() for text in genders):
                problems.append(f"data table {name}: no text for {code or 'no country'} (and no fallback '*')")
    stop = {"held", "kept", "with", "from", "into", "until", "before", "after", "being", "under", "police", "while"}
    for code in (*COUNTRY_INFO, "") if _tables(*_table_names("CUSTODY_PHRASE")) else ():
        values = country_texts(code)
        phrase, terms = values.get("custody_phrase", ""), values.get("TERMS", "").lower()
        words = [w for w in re.findall(r"[a-z][a-z-]{3,}", phrase.lower()) if w not in stop]
        if phrase and not any(word in terms for word in words):
            problems.append(f"country {code or 'no country'}: the custody phrase {phrase!r} uses none of its "
                            f"legal words {{TERMS}}")
    return problems


def _migrant_problems() -> list[str]:
    """When a story has a 'migrant' character (or the data has MIGRANT_NAMES): every country the app supports has a
    migrant language with names of both genders (6 different first names each) and a language note naming it."""
    used = any(t.name_pool == "migrant" for game in GAMES.values() for v in game.variants for t in v.npcs)
    if not used and not _tables("MIGRANT_NAMES"):
        return []
    problems, checked = [], set()
    for code in (*COUNTRY_INFO, ""):
        texts = country_texts(code)
        language = texts.get("native_language", "")
        if not language:
            problems.append(f"country {code or 'no country'}: no migrant language ({{native_language}})")
            continue
        if language.lower() not in texts.get("NATIVE_LANGUAGE_NOTE", "").lower():
            problems.append(f"country {code or 'no country'}: the language note does not name {language}")
        if language not in checked:
            checked.add(language)
            names = migrant_names(code)
            problems += [f"MIGRANT_NAMES: {language} needs {gender} names with 6 different first names"
                         for gender in ("female", "male") if len(set(map(_first, names.get(gender, [])))) < 6]
    return problems


def _country_values_problems(where: str, v: Variant) -> list[str]:
    table = v.country_values
    if not table:
        return []
    if not isinstance(table, dict) or not all(isinstance(e, dict) and all(isinstance(x, str) for x in e.values())
                                              for e in table.values()):
        return [f"{where}: country_values maps a country to {{placeholder: text}}"]
    if "*" not in table:
        return [f"{where}: country_values needs a '*' entry for every other country"]
    missing = sorted({key for entry in table.values() for key in entry} - set(table["*"]))
    return [f"{where}: country_values '*' must give {missing}"] if missing else []


def _in_family_loop(npcs: tuple[NpcTemplate, ...], start: str) -> bool:
    """True when following family_of from this character leads back to it (A -> B -> A, A -> B -> C -> A...)."""
    links = {t.id: t.family_of for t in npcs}
    seen: set[str] = set()
    current = links.get(start, "")
    while current in links and current not in seen:
        if current == start:
            return True
        seen.add(current)
        current = links[current]
    return False


def _truth_set_problems(where: str, v: Variant) -> list[str]:
    problems = []
    letters = {n.id for n in v.npcs}
    for i, answer in enumerate(v.truth_sets, 1):
        here = f"{where}/truth set {i}"
        if not isinstance(answer, dict) or not answer:
            problems.append(f"{here}: must be a non-empty dict")
            continue
        truths = {n.id: n.truth for n in v.npcs}
        for key, entry in answer.items():
            if key in SET_TEXT_KEYS:
                if not isinstance(entry, str) or not entry.strip():
                    problems.append(f"{here}: {key} must be a non-empty text")
            elif key not in letters:
                problems.append(f"{here}: unknown character {key!r}")
            elif not isinstance(entry, dict) or not entry or set(entry) - {"truth", "secret"}:
                problems.append(f"{here}/{key}: give only 'truth' and 'secret'")
            else:
                if "truth" in entry:
                    if entry["truth"] in TRUTH_VALUES:
                        truths[key] = entry["truth"]
                    else:
                        problems.append(f"{here}/{key}: bad truth {entry['truth']!r}")
                if "secret" in entry and (not isinstance(entry["secret"], str) or not entry["secret"].strip()):
                    problems.append(f"{here}/{key}: the secret must be a non-empty text")
        if all(t == "truthful" for t in truths.values()):
            problems.append(f"{here}: needs a liar or an exaggerator")
    return problems


def _name_problems() -> list[str]:
    problems = []
    for pool in sorted(set(POOL_FOR_COUNTRY.values()) | {"EU"}):
        if pool not in CAST or pool not in NAME_FAMILIES:
            problems.append(f"name pool {pool}: missing cast or families")
            continue
        for gender in ("female", "male"):
            if len(set(map(_first, CAST[pool][gender]))) < 6:
                problems.append(f"name pool {pool}: needs 6 different {gender} first names")
            for name in CAST[pool][gender]:
                if _surname(name) not in _FAMILY_OF_SURNAME[pool]:
                    problems.append(f"name pool {pool}: no community for {name!r}")
        seen: dict[str, int] = {}
        for i, (surnames, female, male) in enumerate(NAME_FAMILIES[pool]):
            if len(set(female)) < 4 or len(set(male)) < 4:
                problems.append(f"name pool {pool}: community {i + 1} needs 4 first names of each gender")
            for family in surnames:
                for form in family.split("|"):
                    if seen.setdefault(form, i) != i:
                        problems.append(f"name pool {pool}: surname {form!r} is in two communities")
    for code, (name, currency, speed, _) in COUNTRY_INFO.items():
        if currency not in CURRENCIES or speed not in ("km/h", "mph"):
            problems.append(f"country {code}: unknown currency {currency!r} or speed unit {speed!r}")
    return problems


# ------------------------------------------------------------ story checks
# Checks of what a story says. Each finding has a key ("<game>/<variant>[/<letter>]: <check>"). PENDING_STORY_FIXES
# lists findings in stories whose content owners fix them in the next wave of the games fixes (the content parts of
# R14, R19, R26 and R32): validate_catalog() leaves exactly those out until then and validate_catalog(pending=True)
# reports them too. Remove an entry once that story is fixed; the list is then empty (it is: every one has landed).
PENDING_STORY_FIXES: frozenset[str] = frozenset()
# What an exaggerator never does (TRUTH_RULES: a true core with inflated numbers, damage or danger): invent a fact,
# make a hoax or prank report, or falsely deny what they knew.
_LIE_WORDS = re.compile(r"never existed|\binvent(?!or)|\bmade[- ]up\b|\bprank|\bhoax|knew nothing", re.I)
# {X_his} goes before a noun ("her bag"); at the end of a clause the pronoun is needed ("the bag is hers"): {X_hers}.
_POSSESSIVE_END = re.compile(r"\{([A-D])_his\}(?=[.,;:!?)'\"’”]|\s*$)")


def _versions(v: Variant) -> list[tuple[str, dict[str, str], dict[str, str], str]]:
    """The story's answer keys as build_scenario() plays them: (label, truth by letter, secret by letter, hidden
    truth) for each truth set, or for the characters as written when the story has none."""
    truth = {n.id: n.truth for n in v.npcs}
    secret = {n.id: n.secret for n in v.npcs}
    if not v.truth_sets:
        return [("", truth, secret, v.hidden_truth)]
    versions = []
    for number, answer in enumerate(v.truth_sets, 1):
        if not isinstance(answer, dict):
            continue                                # _truth_set_problems reports it
        truths, secrets = dict(truth), dict(secret)
        for letter, entry in answer.items():
            if letter in truths and isinstance(entry, dict):
                truths[letter] = entry.get("truth", truths[letter])
                secrets[letter] = entry.get("secret", secrets[letter])
        hidden = answer["hidden_truth"] if isinstance(answer.get("hidden_truth"), str) else v.hidden_truth
        versions.append((f" (truth set {number})", truths, secrets, hidden))
    return versions


def _truth_label_findings(game: Game, v: Variant) -> list[tuple[str, str]]:
    """R14: an 'exaggerating' character whose secret, opening or a hidden-truth sentence naming them says they made
    something up, pranked or falsely denied; a lie-detection task that promises a prank or hoax nobody plays."""
    where = f"{game.key}/{v.id}"
    openings = {n.id: n.opening for n in v.npcs}
    findings = []
    for label, truths, secrets, hidden in _versions(v):
        sentences = re.split(r"(?<=[.!?])\s+", str(hidden))
        for letter, truth in truths.items():
            if truth != "exaggerating":
                continue
            texts = [("secret", secrets[letter]), ("opening", openings[letter])]
            texts += [("hidden truth", s) for s in sentences if "{" + letter + "}" in s]
            for what, text in texts:
                found = _LIE_WORDS.search(str(text))
                if found:
                    findings.append((f"{where}/{letter}: truth",
                                     f"{where}/{letter}{label}: labelled 'exaggerating' but its {what} says "
                                     f"{found.group(0)!r} - an invented fact, a prank or hoax or a false denial is "
                                     f"'lying' (an exaggerator inflates a true base, stated in the secret)"))
                    break
    if game.lie_detection and re.search(r"\b(prank|hoax)", game.task, re.I):
        for label, truths, _, _ in _versions(v):
            if "lying" not in truths.values():
                findings.append((f"{where}: prank task", f"{where}{label}: the task mentions a prank or hoax but "
                                                         f"nobody in the story is 'lying'"))
                break
    return findings


def _possessive_findings(game: Game, v: Variant) -> list[tuple[str, str]]:
    """R19: {X_his} ending a clause ('the land was {B_his}.' -> 'the land was her.'): it must be {X_hers}."""
    where = f"{game.key}/{v.id}"
    findings = []
    for text in _template_texts(game, v):
        for m in _POSSESSIVE_END.finditer(text):
            letter, quote = m.group(1), text[max(0, m.start() - 30):m.end() + 1]
            findings.append((f"{where}: possessive", f"{where}: {{{letter}_his}} ends a clause in {quote!r} - use "
                                                     f"{{{letter}_hers}} (hers/his)"))
    return findings


def _switch_findings(game: Game, v: Variant) -> list[tuple[str, str]]:
    """R26: every gender switch is {X?male text|female text} for a character X of the story, with no switch inside."""
    where, ids = f"{game.key}/{v.id}", {n.id for n in v.npcs}
    findings = []
    for text in _template_texts(game, v):
        for m in re.finditer(r"\{([A-Za-z]*)\?", text):
            whole = SWITCH.match(text, m.start())
            if not whole or whole.group(1) not in ids:
                findings.append((f"{where}: switch", f"{where}: bad gender switch {text[m.start():m.start() + 40]!r}"
                                                     f" - write {{X?male text|female text}} for a character X of the "
                                                     f"story, with no switch inside"))
    return findings


def _gender_branch_findings(where: str, s: dict) -> list[tuple[str, str]]:
    """R26: a built story still saying 'if <name> is a man/woman' (an authoring branch the gender switch replaces)."""
    names = "|".join(re.escape(n["first_name"]) for n in s["npcs"] if n.get("first_name"))
    if not names:
        return []
    pattern = re.compile(rf"\bif ({names}) is an? (man|woman)\b", re.I)
    return [(f"{where}: gender branch", f"{where}: the text still says {m.group(0)!r} - write it with a gender "
                                        f"switch {{X?male text|female text}}")
            for t in _scenario_texts(s) for m in pattern.finditer(t)]


def _stage_direction_findings(game: Game, v: Variant) -> list[tuple[str, str]]:
    """R32: a spoken line (an opening, a scripted or an event line) that starts with a stage direction - '(whispering)
    Please...' is shown in the bubble and read out by the voice; it belongs in opening_action."""
    where = f"{game.key}/{v.id}"
    findings = []
    spoken = [(n.id, line) for n in v.npcs for line in (n.opening, *map(str, n.fallback_lines))]
    spoken += [("", str(line)) for line in v.event_lines.values()]
    for letter, line in spoken:
        found = re.match(r"\s*(\([^)]*\)|\[[^\]]*\]|\*[^*]*\*)", line)
        if found:
            here = f"{where}/{letter}" if letter else where
            findings.append((f"{here}: stage direction", f"{here}: the spoken line starts with the stage direction "
                                                         f"{found.group(1)!r} - say it in the action instead "
                                                         f"(opening_action for an opening line)"))
    return findings


def _story_findings(game: Game, v: Variant) -> list[tuple[str, str]]:
    """Every story check on the written story: (key, problem)."""
    return (_truth_label_findings(game, v) + _possessive_findings(game, v) + _switch_findings(game, v)
            + _stage_direction_findings(game, v))


def validate_catalog(*, pending: bool = False) -> list[str]:
    """Self-check used by the tests: returns a list of problems (empty = fine). pending=True also reports the story
    problems that PENDING_STORY_FIXES leaves out until their content fix lands."""
    problems = _name_problems() + _country_problems() + _migrant_problems()
    if len(GAMES) != 10:
        problems.append(f"expected 10 games, found {len(GAMES)}")
    for game in GAMES.values():
        if set(game.weights) != set(CRITERIA):
            problems.append(f"{game.key}: weights must cover every criterion")
        unknown = sorted(set(game.criteria_notes) - set(CRITERIA))
        if unknown:
            problems.append(f"{game.key}: criteria_notes for unknown criteria {unknown}")
        problems += _ui_problems(game)
        if sum(game.weights.values()) != 100:
            problems.append(f"{game.key}: weights add up to {sum(game.weights.values())}, not 100")
        if game.weights.get("composure") != 5:
            problems.append(f"{game.key}: composure weight must stay small (5)")
        for turn, event in game.events.items():
            if event not in EVENTS or not 1 <= turn <= game.max_turns:
                problems.append(f"{game.key}: bad scripted event {turn}:{event}")
        for number, v in enumerate(game.variants):
            where = f"{game.key}/{v.id}"
            ids = [n.id for n in v.npcs]
            if not 1 <= len(ids) <= 4 or len(set(ids)) != len(ids):
                problems.append(f"{where}: needs 1-4 characters with unique ids")
            for n in v.npcs:
                if n.truth not in TRUTH_VALUES or n.stance not in STANCES or n.gender not in ("female", "male", "any"):
                    problems.append(f"{where}/{n.id}: bad truth/stance/gender")
                if n.family_of and (n.family_of == n.id or n.family_of not in ids):
                    problems.append(f"{where}/{n.id}: family_of must name another character of the story")
                elif n.family_of and _in_family_loop(v.npcs, n.id):
                    problems.append(f"{where}/{n.id}: family_of goes round in a circle")
                if GIVEAWAY_ROLE.search(n.role):
                    problems.append(f"{where}/{n.id}: the role label gives the answer away ({n.role!r})")
                if n.side not in ("", *SIDES):
                    problems.append(f"{where}/{n.id}: bad side {n.side!r} (one of {', '.join(SIDES)})")
                if n.name_pool not in ("", "migrant"):
                    problems.append(f"{where}/{n.id}: bad name_pool {n.name_pool!r} ('' or 'migrant')")
                if n.enters_at and (not isinstance(n.enters_at, int) or game.events.get(n.enters_at) != "new_call"):
                    problems.append(f"{where}/{n.id}: enters_at {n.enters_at!r} must be 0 or a turn with a "
                                    f"'new_call' event")
                if n.opening_emotion not in ("", *OPENING_EMOTIONS):
                    problems.append(f"{where}/{n.id}: bad opening_emotion {n.opening_emotion!r} (one of "
                                    f"{', '.join(OPENING_EMOTIONS)})")
            if v.npcs and all(n.enters_at for n in v.npcs):
                problems.append(f"{where}: somebody must be there from the start (enters_at 0)")
            problems += _fight_pair_problems(where, v)
            if game.lie_detection and not v.truth_sets and not any(n.truth != "truthful" for n in v.npcs):
                problems.append(f"{where}: lie-detection game without a liar or exaggerator")
            problems += _truth_set_problems(where, v)            # each answer key needs a liar or an exaggerator
            # Slash alternatives ("Madam/Sir", "nephew/niece") are wrong for one of the genders: every story uses
            # the gendered placeholders instead.
            problems += [f"{where}: use a gendered placeholder instead of {s!r}"
                         for t in _template_texts(game, v) for s in gendered_slashes(t)]
            problems += _country_values_problems(where, v) + _scripted_line_problems(where, game, v)
            problems += _question_problems(where, game, v)
            problems += [problem for key, problem in _story_findings(game, v)
                         if pending or key not in PENDING_STORY_FIXES]
            if v.room not in ("", *ROOMS):
                problems.append(f"{where}: unknown room {v.room!r} (one of {', '.join(ROOMS)})")
            # Built scenarios (several seeds, countries and every truth set): placeholders filled and sentences that
            # start with a capital letter.
            reported: set[str] = set()
            long_lines: set[str] = set()
            built_findings: dict[str, str] = {}
            for answer in range(len(v.truth_sets)) if v.truth_sets else (None,):
                for seed in range(8):
                    country = _CHECK_COUNTRIES[(seed + number * 3) % len(_CHECK_COUNTRIES)]
                    s = build_scenario(game.key, country=country, seed=seed, variant_id=v.id, truth_set=answer)
                    built = _scenario_texts(s) + _label_texts(s)
                    left = sorted({m.group(0) for t in built for m in PLACEHOLDER.finditer(t)})
                    if left:
                        problems.append(f"{where}: unfilled placeholders {left} ({country or 'no country'})")
                        reported.update(left)
                    for t in _scenario_texts(s):
                        problems += [f"{where}: sentence starts with a small letter: {x!r}"
                                     for x in lowercase_sentence_starts(t)]
                    for key, problem in _gender_branch_findings(where, s):
                        built_findings.setdefault(key, problem)              # once per story
            # Every country the app supports (and none), seeds 1-5: no '{' left anywhere.
            left_in: dict[str, list[str]] = {}
            for country in (*COUNTRY_INFO, ""):
                for seed in range(1, 6):
                    s = build_scenario(game.key, country=country, seed=seed, variant_id=v.id)
                    for piece in _unfilled(_scenario_texts(s) + _label_texts(s)) - reported:
                        codes = left_in.setdefault(piece, [])
                        if country not in codes:
                            codes.append(country)
                    long_lines.update(_long_lines(s))
            problems += [f"{where}: unfilled {piece!r} ({_where_countries(codes)})"
                         for piece, codes in sorted(left_in.items())]
            problems += [f"{where}: scripted line longer than {MAX_LINE} characters: {line[:70]!r}..."
                         for line in sorted(long_lines)[:3]]
            problems += [problem for key, problem in built_findings.items()
                         if pending or key not in PENDING_STORY_FIXES]
    return list(dict.fromkeys(problems))
