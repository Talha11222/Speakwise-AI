"""
Deterministic, zero-training PersonalizedExerciseGenerator for SpeakWise AI (Milestone 4A).

Generates 4–5 targeted practice exercises from a completed `AssessmentReportResponse`
by ranking scored dimensions from lowest to highest and matching sub-skill cues in
`areas_to_improve` and `evidence_summary`.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Optional

from app.schemas.assessment import AssessmentReportResponse, DimensionResultSchema
from app.schemas.exercises import (
    ExerciseType,
    PersonalizedExercisePlanResponseSchema,
    PersonalizedExerciseSchema,
)

_SCORED_STATUSES = frozenset({"SCORED", "LOW_CONFIDENCE"})
_SECONDARY_THRESHOLD = 75.0
_ALL_STRONG_THRESHOLD = 85.0

_DIMENSION_LABELS: dict[str, str] = {
    "grammar": "Grammar",
    "vocabulary": "Vocabulary",
    "coherence": "Coherence",
    "pronunciation": "Pronunciation",
    "fluency": "Fluency",
}


@dataclass(frozen=True)
class _DrillTemplate:
    key: str
    sub_skill: str
    exercise_type: ExerciseType
    title: str
    instruction: str
    prompt: str
    options: tuple[str, ...]
    correct_option_index: Optional[int]
    explanation: str
    practice_targets: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Curated Drill Banks
# ---------------------------------------------------------------------------

_GRAMMAR_DRILLS: list[_DrillTemplate] = [
    _DrillTemplate(
        key="gram_art_1",
        sub_skill="articles",
        exercise_type="MULTIPLE_CHOICE",
        title="Article Precision (a / an / the)",
        instruction="Choose the sentence that uses articles accurately.",
        prompt="Which sentence correctly describes a specific campus facility?",
        options=(
            "I studied at library near the student center yesterday.",
            "I studied at the library near the student center yesterday.",
            "I studied at a library near student center yesterday.",
            "I studied at an library near the student center yesterday.",
        ),
        correct_option_index=1,
        explanation="Use 'the' before specific, shared singular countable nouns like 'the library' and 'the student center'.",
        practice_targets=("a", "an", "the"),
    ),
    _DrillTemplate(
        key="gram_art_2",
        sub_skill="articles",
        exercise_type="MULTIPLE_CHOICE",
        title="First-Mention vs. Specific Articles",
        instruction="Select the option with natural article usage.",
        prompt="Complete the sentence: 'She bought ___ umbrella because ___ forecast warned of rain.'",
        options=(
            "a / a",
            "an / the",
            "the / an",
            "an / a",
        ),
        correct_option_index=1,
        explanation="Use 'an' before a vowel sound on first mention ('an umbrella'), and 'the' for the specific weather forecast.",
        practice_targets=("an", "the"),
    ),
    _DrillTemplate(
        key="gram_prep_1",
        sub_skill="prepositions",
        exercise_type="MULTIPLE_CHOICE",
        title="Time & Place Prepositions",
        instruction="Choose the option with the correct preposition.",
        prompt="Complete the sentence: 'Our team meets ___ Monday mornings to discuss the project.'",
        options=(
            "in Monday mornings",
            "at Monday mornings",
            "on Monday mornings",
            "to Monday mornings",
        ),
        correct_option_index=2,
        explanation="Use 'on' for specific days and day-parts like 'on Monday mornings' (use 'in' for months/years and 'at' for clock times).",
        practice_targets=("on", "in", "at"),
    ),
    _DrillTemplate(
        key="gram_prep_2",
        sub_skill="prepositions",
        exercise_type="MULTIPLE_CHOICE",
        title="Verb + Preposition Collocations",
        instruction="Pick the grammatically accurate sentence.",
        prompt="Which sentence uses the correct preposition after 'depend'?",
        options=(
            "Public transit reliability depends of steady funding.",
            "Public transit reliability depends in steady funding.",
            "Public transit reliability depends on steady funding.",
            "Public transit reliability depends to steady funding.",
        ),
        correct_option_index=2,
        explanation="The verb 'depend' pairs with 'on' (or 'upon'), never 'of' or 'in'.",
        practice_targets=("depend on", "focus on"),
    ),
    _DrillTemplate(
        key="gram_tense_1",
        sub_skill="verb_tense",
        exercise_type="MULTIPLE_CHOICE",
        title="Past-Time Narration Consistency",
        instruction="Choose the sentence with consistent past tense.",
        prompt="Which version accurately narrates a completed experience from last week?",
        options=(
            "Last week I forget my notes and have to improvise my presentation.",
            "Last week I forgot my notes and had to improvise my presentation.",
            "Last week I forgotten my notes and had to improvise my presentation.",
            "Last week I forgetting my notes and have to improvise my presentation.",
        ),
        correct_option_index=1,
        explanation="Use simple past ('forgot', 'had') when referring to a finished time marker such as 'Last week'.",
        practice_targets=("forgot", "had"),
    ),
    _DrillTemplate(
        key="gram_sv_1",
        sub_skill="subject_verb",
        exercise_type="MULTIPLE_CHOICE",
        title="Subject–Verb Agreement",
        instruction="Select the sentence where the verb agrees with the subject.",
        prompt="Which sentence is grammatically correct?",
        options=(
            "The quality of online lectures have improved significantly.",
            "The quality of online lectures are improving significantly.",
            "The quality of online lectures has improved significantly.",
            "The quality of online lectures were improved significantly.",
        ),
        correct_option_index=2,
        explanation="The head noun of the subject is singular ('quality'), so it requires the singular auxiliary 'has'.",
        practice_targets=("has improved",),
    ),
    _DrillTemplate(
        key="gram_pl_1",
        sub_skill="singular_plural",
        exercise_type="MULTIPLE_CHOICE",
        title="Countable Plural Nouns",
        instruction="Choose the sentence with correct plural noun agreement.",
        prompt="Which sentence uses plural forms accurately?",
        options=(
            "There are many reason why students prefer flexible schedule.",
            "There are many reasons why students prefer flexible schedules.",
            "There is many reasons why students prefer flexible schedules.",
            "There are much reasons why students prefer flexible schedule.",
        ),
        correct_option_index=1,
        explanation="Quantifiers like 'many' require a plural verb ('are') and plural countable nouns ('reasons', 'schedules').",
        practice_targets=("reasons", "schedules"),
    ),
    _DrillTemplate(
        key="gram_struct_1",
        sub_skill="general_sentence_structure",
        exercise_type="MULTIPLE_CHOICE",
        title="Clause & Word-Order Clarity",
        instruction="Choose the clearest, well-formed sentence.",
        prompt="Which sentence places the adverb and clause in standard English order?",
        options=(
            "Although it was raining, but we decided to walk to campus.",
            "Although it was raining, we decided to walk to campus.",
            "Although raining, we did decided to walk to campus.",
            "It was raining, although we decided to walk to campus.",
        ),
        correct_option_index=1,
        explanation="Do not pair 'although' with 'but' in the same sentence; one subordinating conjunction connects both clauses.",
        practice_targets=("although",),
    ),
]

_VOCABULARY_DRILLS: list[_DrillTemplate] = [
    _DrillTemplate(
        key="voc_good_1",
        sub_skill="good",
        exercise_type="MULTIPLE_CHOICE",
        title="Upgrade Overused 'Good'",
        instruction="Replace 'good' with the most precise adjective for the context.",
        prompt="Choose the strongest replacement: 'The university offers a ___ internship program for engineering students.'",
        options=(
            "good",
            "comprehensive",
            "nice",
            "okay",
        ),
        correct_option_index=1,
        explanation="'Comprehensive' conveys thoroughness and quality far more precisely than generic 'good'.",
        practice_targets=("comprehensive", "rewarding", "effective"),
    ),
    _DrillTemplate(
        key="voc_very_1",
        sub_skill="very",
        exercise_type="MULTIPLE_CHOICE",
        title="Replace 'Very + Adjective'",
        instruction="Select a single vivid word instead of 'very + adjective'.",
        prompt="Which word best replaces 'very important' in: 'Time management is ___ for medical students.'",
        options=(
            "crucial",
            "big",
            "really nice",
            "a lot",
        ),
        correct_option_index=0,
        explanation="'Crucial' expresses high importance concisely without relying on 'very'.",
        practice_targets=("crucial", "essential", "vital"),
    ),
    _DrillTemplate(
        key="voc_nice_1",
        sub_skill="nice",
        exercise_type="MULTIPLE_CHOICE",
        title="Replace Generic 'Nice'",
        instruction="Choose a more descriptive adjective for a neighborhood.",
        prompt="Pick the best upgrade for 'nice': 'Our neighborhood has a ___ atmosphere with tree-lined streets.'",
        options=(
            "welcoming",
            "thing",
            "good",
            "bad",
        ),
        correct_option_index=0,
        explanation="'Welcoming' paints a clear picture of the social atmosphere rather than vague 'nice'.",
        practice_targets=("welcoming", "vibrant", "pleasant"),
    ),
    _DrillTemplate(
        key="voc_bad_1",
        sub_skill="bad",
        exercise_type="MULTIPLE_CHOICE",
        title="Upgrade Overused 'Bad'",
        instruction="Select a precise word for a negative impact.",
        prompt="Replace 'bad': 'Heavy traffic has a ___ effect on morning commuters.'",
        options=(
            "detrimental",
            "big",
            "stuff",
            "very",
        ),
        correct_option_index=0,
        explanation="'Detrimental' accurately describes harmful effects in academic or professional speaking.",
        practice_targets=("detrimental", "adverse", "disruptive"),
    ),
    _DrillTemplate(
        key="voc_thing_1",
        sub_skill="thing",
        exercise_type="MULTIPLE_CHOICE",
        title="Replace Vague 'Thing / Stuff'",
        instruction="Choose a concrete noun instead of 'thing'.",
        prompt="Replace 'thing': 'One ___ that improved my speaking was recording daily summaries.'",
        options=(
            "strategy",
            "stuff",
            "good",
            "lot",
        ),
        correct_option_index=0,
        explanation="Using specific nouns like 'strategy', 'habit', or 'factor' makes your argument immediately clearer.",
        practice_targets=("strategy", "factor", "habit"),
    ),
    _DrillTemplate(
        key="voc_big_1",
        sub_skill="big",
        exercise_type="MULTIPLE_CHOICE",
        title="Upgrade Generic 'Big'",
        instruction="Choose a precise adjective for scale or impact.",
        prompt="Replace 'big': 'Remote work created a ___ shift in how teams collaborate.'",
        options=(
            "significant",
            "nice",
            "really",
            "good",
        ),
        correct_option_index=0,
        explanation="'Significant' (or 'substantial') expresses meaningful change more naturally than 'big'.",
        practice_targets=("significant", "substantial"),
    ),
    _DrillTemplate(
        key="voc_really_1",
        sub_skill="really",
        exercise_type="MULTIPLE_CHOICE",
        title="Replace Filler 'Really'",
        instruction="Pick the most concise, expressive verb.",
        prompt="Replace 'really helped': 'Consistent feedback ___ my confidence during interviews.'",
        options=(
            "boosted",
            "did good",
            "was very",
            "got big",
        ),
        correct_option_index=0,
        explanation="Strong verbs like 'boosted' or 'strengthened' carry emphasis naturally without 'really'.",
        practice_targets=("boosted", "strengthened"),
    ),
    _DrillTemplate(
        key="voc_acad_1",
        sub_skill="precision_academic",
        exercise_type="MULTIPLE_CHOICE",
        title="Precision Verb Upgrade",
        instruction="Choose the verb that best fits cause-and-effect.",
        prompt="Complete the sentence: 'Green spaces help ___ urban heat during summer months.'",
        options=(
            "mitigate",
            "make nice",
            "do less",
            "get good",
        ),
        correct_option_index=0,
        explanation="'Mitigate' means to make something harmful less severe—ideal for environmental or policy topics.",
        practice_targets=("mitigate", "alleviate"),
    ),
]

_COHERENCE_DRILLS: list[_DrillTemplate] = [
    _DrillTemplate(
        key="coh_contrast_1",
        sub_skill="contrast",
        exercise_type="MULTIPLE_CHOICE",
        title="Contrast Transition Precision",
        instruction="Choose the connector that signals an unexpected contrast.",
        prompt="Complete the transition: 'Online courses offer flexible schedules. ___, some students miss face-to-face discussion.'",
        options=(
            "Therefore",
            "However",
            "For example",
            "Furthermore",
        ),
        correct_option_index=1,
        explanation="'However' introduces a contrasting limitation; 'Therefore' signals a result and 'Furthermore' adds a supporting point.",
        practice_targets=("however", "although", "on the other hand"),
    ),
    _DrillTemplate(
        key="coh_causal_1",
        sub_skill="causal",
        exercise_type="MULTIPLE_CHOICE",
        title="Cause-and-Effect Linking",
        instruction="Select the transition that expresses a logical consequence.",
        prompt="Complete the sentence: 'The library extended its evening hours; ___, more students could study after work.'",
        options=(
            "consequently",
            "although",
            "for instance",
            "instead",
        ),
        correct_option_index=0,
        explanation="'Consequently' (or 'therefore') clearly links an action to its result.",
        practice_targets=("because", "therefore", "consequently"),
    ),
    _DrillTemplate(
        key="coh_example_1",
        sub_skill="example_sequence",
        exercise_type="MULTIPLE_CHOICE",
        title="Supporting Points with Examples",
        instruction="Choose the connector that introduces a concrete illustration.",
        prompt="Complete the idea: 'Daily habits shape fluency. ___, summarizing a news article aloud builds spontaneous phrasing.'",
        options=(
            "For instance",
            "Nevertheless",
            "Otherwise",
            "Unless",
        ),
        correct_option_index=0,
        explanation="'For instance' (or 'For example') signals that a specific illustration follows a general claim.",
        practice_targets=("for example", "for instance", "finally"),
    ),
    _DrillTemplate(
        key="coh_topic_1",
        sub_skill="topic_continuity",
        exercise_type="MULTIPLE_CHOICE",
        title="Maintaining Topic Continuity",
        instruction="Pick the follow-up sentence that continues the topic smoothly.",
        prompt="First sentence: 'Walking to campus helps me clear my mind before morning classes.' Best follow-up:",
        options=(
            "My favorite movie was released last summer.",
            "In addition, that twenty-minute routine gives me time to review my speaking notes.",
            "Winter jackets are usually sold in October.",
            "However, coffee shops sell many desserts.",
        ),
        correct_option_index=1,
        explanation="The best follow-up stays on the morning-walk routine and adds a connected benefit with 'In addition'.",
        practice_targets=("in addition", "meanwhile"),
    ),
]

_PRONUNCIATION_DRILLS: list[_DrillTemplate] = [
    _DrillTemplate(
        key="pron_stress_1",
        sub_skill="prosody",
        exercise_type="SPEAKING_DRILL",
        title="Word-Stress & Rhythm Contrast",
        instruction="Read each sentence aloud, stressing the capitalized syllable clearly without rushing.",
        prompt="Practice aloud 3 times: 'We need a PRAC-ti-cal STRAT-e-gy to IM-prove pub-lic TRAN-sit.'",
        options=(),
        correct_option_index=None,
        explanation="Clear primary stress on content words helps listeners follow your meaning even at a natural speaking pace.",
        practice_targets=("practical", "strategy", "improve", "transit"),
    ),
    _DrillTemplate(
        key="pron_endings_1",
        sub_skill="word_endings",
        exercise_type="SPEAKING_DRILL",
        title="Final Consonant & Cluster Clarity",
        instruction="Speak slowly and release the final /t/, /d/, /s/, and /z/ sounds cleanly.",
        prompt="Read aloud 3 times: 'The students discussed past projects, difficult tests, and shared results.'",
        options=(),
        correct_option_index=None,
        explanation="Pronouncing final consonant clusters clearly prevents plural and past-tense endings from sounding dropped.",
        practice_targets=("students", "discussed", "projects", "results"),
    ),
    _DrillTemplate(
        key="pron_th_1",
        sub_skill="consonants",
        exercise_type="SPEAKING_DRILL",
        title="Voiced 'th' & Function-Word Flow",
        instruction="Touch your tongue lightly between your teeth for 'th' while keeping the sentence smooth.",
        prompt="Read aloud 3 times: 'This is the route that they take through the neighborhood together.'",
        options=(),
        correct_option_index=None,
        explanation="Keeping voiced 'th' distinct from /d/ or /z/ improves intelligibility in everyday conversation.",
        practice_targets=("this", "the", "that", "they", "together"),
    ),
    _DrillTemplate(
        key="pron_vowels_1",
        sub_skill="vowels",
        exercise_type="SPEAKING_DRILL",
        title="Tense vs. Lax Vowel Distinction",
        instruction="Contrast the long and short vowels deliberately in each pair.",
        prompt="Read each pair aloud twice: 'live / leave', 'ship / sheep', 'full / fool', 'bed / bad'.",
        options=(),
        correct_option_index=None,
        explanation="Holding tense vowels slightly longer and relaxing on lax vowels keeps minimal pairs clearly separated.",
        practice_targets=("live", "leave", "ship", "sheep"),
    ),
]

_FLUENCY_DRILLS: list[_DrillTemplate] = [
    _DrillTemplate(
        key="flu_pauses_1",
        sub_skill="pauses",
        exercise_type="SPEAKING_DRILL",
        title="Breath-Group Chunking (Pause Control)",
        instruction="Pause only at the '/' marks instead of pausing mid-phrase.",
        prompt="Speak smoothly in 3 chunks: 'When I prepare for an exam / I organize my notes by topic / and review difficult examples aloud.'",
        options=(),
        correct_option_index=None,
        explanation="Grouping words into natural thought chunks reduces mid-clause hesitations and sounds more fluent.",
        practice_targets=("thought groups", "smooth phrasing"),
    ),
    _DrillTemplate(
        key="flu_pace_1",
        sub_skill="pace",
        exercise_type="SPEAKING_DRILL",
        title="Steady Pace & Rhythm Consistency",
        instruction="Aim for a calm, even tempo (~130 words/min) without speeding up at the end.",
        prompt="Describe your favorite study spot for 20 seconds, keeping the same steady rhythm from start to finish.",
        options=(),
        correct_option_index=None,
        explanation="Consistent pacing gives you time to plan the next clause without sudden rushes or long silences.",
        practice_targets=("steady tempo",),
    ),
    _DrillTemplate(
        key="flu_fillers_1",
        sub_skill="fillers",
        exercise_type="SPEAKING_DRILL",
        title="Silent-Pause Replacement (Filler Reduction)",
        instruction="Whenever you feel like saying 'um' or 'uh', close your lips for a 0.5s silent breath instead.",
        prompt="Answer aloud: 'What is one skill you want to improve this semester, and why does it matter to you?'",
        options=(),
        correct_option_index=None,
        explanation="Replacing verbal fillers with a brief silent pause sounds composed and confident.",
        practice_targets=("silent pause", "no fillers"),
    ),
    _DrillTemplate(
        key="flu_topic_1",
        sub_skill="topic_building",
        exercise_type="SPEAKING_DRILL",
        title="30-Second Continuous Topic Building",
        instruction="Speak for 30 seconds nonstop using the 3-step frame: Point -> Reason -> Example.",
        prompt="Topic: 'Should university classes include more group projects?' Speak continuously using Point, Reason, Example.",
        options=(),
        correct_option_index=None,
        explanation="Having a simple 3-part mental structure prevents stalling between sentences.",
        practice_targets=("point", "reason", "example"),
    ),
]


_GRAMMAR_SPEAKING_DRILLS: list[_DrillTemplate] = [
    _DrillTemplate(
        key="gram_speak_prep_1",
        sub_skill="prepositions",
        exercise_type="SPEAKING_DRILL",
        title="Speak with Time Prepositions",
        instruction="Speak 2–3 sentences aloud using 'on', 'in', and 'at' accurately.",
        prompt="Say aloud: describe your study schedule using 'on' (a day), 'in' (a month or morning), and 'at' (a clock time).",
        options=(),
        correct_option_index=None,
        explanation="Using 'on' for days, 'in' for periods, and 'at' for exact times in your own speech builds automatic grammar accuracy.",
        practice_targets=("on", "in", "at"),
    ),
    _DrillTemplate(
        key="gram_speak_tense_1",
        sub_skill="verb_tense",
        exercise_type="SPEAKING_DRILL",
        title="Past-Tense Storytelling Drill",
        instruction="Speak 2–3 sentences about yesterday using all three past-tense verbs.",
        prompt="Tell a quick story about a task you finished recently using: 'visited', 'decided', and 'completed'.",
        options=(),
        correct_option_index=None,
        explanation="Practicing regular and irregular past-tense verbs aloud helps keep your narration consistent.",
        practice_targets=("visited", "decided", "completed"),
    ),
]

_VOCABULARY_SPEAKING_DRILLS: list[_DrillTemplate] = [
    _DrillTemplate(
        key="voc_speak_up_1",
        sub_skill="good",
        exercise_type="SPEAKING_DRILL",
        title="Speak Without 'Good' or 'Very'",
        instruction="Speak 2–3 sentences about a helpful habit using the upgraded target words.",
        prompt="Explain a study or work habit you recommend using: 'effective', 'valuable', and 'reliable'.",
        options=(),
        correct_option_index=None,
        explanation="Replacing generic 'good' with precise adjectives like 'effective' and 'valuable' elevates your spoken vocabulary.",
        practice_targets=("effective", "valuable", "reliable"),
    ),
    _DrillTemplate(
        key="voc_speak_up_2",
        sub_skill="precision_academic",
        exercise_type="SPEAKING_DRILL",
        title="Precision Vocabulary in Context",
        instruction="Speak 2–3 sentences describing a real-world challenge using all target words.",
        prompt="Describe a project or goal you worked on using: 'significant', 'challenging', and 'practical'.",
        options=(),
        correct_option_index=None,
        explanation="Using specific descriptors aloud helps transfer higher-level words from passive recognition to active speech.",
        practice_targets=("significant", "challenging", "practical"),
    ),
]

_COHERENCE_SPEAKING_DRILLS: list[_DrillTemplate] = [
    _DrillTemplate(
        key="coh_speak_link_1",
        sub_skill="contrast",
        exercise_type="SPEAKING_DRILL",
        title="3-Sentence Linked Opinion Drill",
        instruction="Give a structured 3-sentence spoken answer using all three transitions.",
        prompt="Topic: 'Is remote learning helpful?' Speak 3 sentences using 'because', 'however', and 'for example'.",
        options=(),
        correct_option_index=None,
        explanation="Combining causal, contrast, and example markers makes your spoken argument easy to follow.",
        practice_targets=("because", "however", "for example"),
    ),
    _DrillTemplate(
        key="coh_speak_seq_1",
        sub_skill="example_sequence",
        exercise_type="SPEAKING_DRILL",
        title="Structured Sequence Speaking Drill",
        instruction="Explain a 3-step routine aloud using clear sequence markers.",
        prompt="Describe how you prepare for a presentation using 'first', 'in addition', and 'finally'.",
        options=(),
        correct_option_index=None,
        explanation="Signposting your steps with 'first', 'in addition', and 'finally' keeps multi-sentence answers organized.",
        practice_targets=("first", "in addition", "finally"),
    ),
]


def _deterministic_offset(session_id: str, dimension: str, pool_size: int) -> int:
    if pool_size <= 1:
        return 0
    digest = hashlib.sha256(f"{session_id}:{dimension}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % pool_size


def _extract_flagged_words(dim: DimensionResultSchema) -> list[str]:
    """Extracts flagged target words from pronunciation `areas_to_improve` or `evidence_summary`."""
    candidates: list[str] = []
    texts = list(dim.areas_to_improve) + [dim.evidence_summary]
    for text in texts:
        # Match text after "such as:" or "such as " or "words:"
        match = re.search(
            r"(?:flagged words(?:\s+such as)?|target words|such as)\s*:?\s*([^.;\n]+)",
            text,
            flags=re.IGNORECASE,
        )
        if not match:
            continue
        raw_chunk = match.group(1)
        for token in raw_chunk.split(","):
            cleaned = token.strip().strip("'\"").strip()
            if cleaned and len(cleaned) <= 32 and cleaned.lower() not in candidates:
                candidates.append(cleaned)
    return candidates[:6]


def _build_focus_reason(dimension: str, dim: DimensionResultSchema) -> str:
    label = _DIMENSION_LABELS.get(dimension, dimension.title())
    score_txt = f"{dim.score:.1f}/100" if dim.score is not None else "unavailable"
    if dim.areas_to_improve:
        note = dim.areas_to_improve[0].strip().rstrip(".")
        return f"Your {label} score was {score_txt}: {note}."
    return f"Your {label} score was {score_txt}; targeted drills will strengthen this skill."


def _select_from_pool(
    pool: list[_DrillTemplate],
    preferred_skills: list[str],
    count: int,
    session_id: str,
    dimension: str,
) -> list[_DrillTemplate]:
    selected: list[_DrillTemplate] = []
    used_keys: set[str] = set()

    # Pass 1: pick 1 drill per preferred sub-skill so multi-skill issues are all covered.
    for skill in preferred_skills:
        for drill in pool:
            if drill.sub_skill == skill and drill.key not in used_keys:
                selected.append(drill)
                used_keys.add(drill.key)
                if len(selected) >= count:
                    return selected
                break

    # Pass 2: fill any remaining slots from preferred sub-skills.
    for skill in preferred_skills:
        for drill in pool:
            if drill.sub_skill == skill and drill.key not in used_keys:
                selected.append(drill)
                used_keys.add(drill.key)
                if len(selected) >= count:
                    return selected

    offset = _deterministic_offset(session_id, dimension, len(pool))
    rotated = pool[offset:] + pool[:offset]
    for drill in rotated:
        if drill.key not in used_keys:
            selected.append(drill)
            used_keys.add(drill.key)
            if len(selected) >= count:
                break
    return selected


def _grammar_preferred_skills(dim: DimensionResultSchema) -> list[str]:
    blob = " ".join(dim.areas_to_improve + [dim.evidence_summary]).lower()
    prefs: list[str] = []
    if "article" in blob:
        prefs.append("articles")
    if "preposition" in blob:
        prefs.append("prepositions")
    if any(k in blob for k in ("tense", "past", "future")):
        prefs.append("verb_tense")
    if any(k in blob for k in ("subject", "agreement")):
        prefs.append("subject_verb")
    if any(k in blob for k in ("singular", "plural")):
        prefs.append("singular_plural")
    return prefs


def _vocabulary_preferred_skills(dim: DimensionResultSchema) -> list[str]:
    blob = " ".join(dim.areas_to_improve + [dim.evidence_summary]).lower()
    prefs: list[str] = []
    for word in ("good", "very", "nice", "bad", "thing", "big", "really"):
        if re.search(rf"\b{word}\b", blob):
            prefs.append(word)
    return prefs


def _coherence_preferred_skills(dim: DimensionResultSchema) -> list[str]:
    blob = " ".join(dim.areas_to_improve + [dim.evidence_summary]).lower()
    prefs: list[str] = []
    if any(k in blob for k in ("contrast", "however", "although")):
        prefs.append("contrast")
    if any(k in blob for k in ("causal", "because", "therefore")):
        prefs.append("causal")
    if any(k in blob for k in ("example", "instance", "sequence")):
        prefs.append("example_sequence")
    if any(k in blob for k in ("shift", "topic", "connect", "repeated")):
        prefs.append("topic_continuity")
    return prefs


def _pronunciation_drills_for_dim(
    dim: DimensionResultSchema,
    count: int,
    session_id: str,
    focus_reason: str,
    start_idx: int,
) -> list[PersonalizedExerciseSchema]:
    exercises: list[PersonalizedExerciseSchema] = []
    flagged = _extract_flagged_words(dim)
    if flagged:
        word_list = ", ".join(flagged)
        exercises.append(
            PersonalizedExerciseSchema(
                exercise_id=f"ex_{start_idx + len(exercises) + 1}_pron_targets",
                target_dimension="pronunciation",
                exercise_type="SPEAKING_DRILL",
                title="Target-Word Articulation Drill",
                focus_reason=focus_reason,
                instruction="Say each flagged word slowly 3 times, then use it in a short sentence.",
                prompt=f"Practice these words from your session aloud: {word_list}.",
                options=[],
                correct_option_index=None,
                explanation="Isolating words flagged by the acoustic model builds clear phoneme articulation before returning to full sentences.",
                practice_targets=flagged,
            )
        )

    needed = count - len(exercises)
    if needed > 0:
        blob = " ".join(dim.areas_to_improve + [dim.evidence_summary]).lower()
        prefs: list[str] = []
        if any(k in blob for k in ("prosody", "stress", "rhythm")):
            prefs.append("prosody")
        if any(k in blob for k in ("ending", "cluster", "deletion", "final")):
            prefs.append("word_endings")
        templates = _select_from_pool(
            _PRONUNCIATION_DRILLS, prefs, needed, session_id, "pronunciation"
        )
        for tmpl in templates:
            exercises.append(
                PersonalizedExerciseSchema(
                    exercise_id=f"ex_{start_idx + len(exercises) + 1}_{tmpl.key}",
                    target_dimension="pronunciation",
                    exercise_type=tmpl.exercise_type,
                    title=tmpl.title,
                    focus_reason=focus_reason,
                    instruction=tmpl.instruction,
                    prompt=tmpl.prompt,
                    options=list(tmpl.options),
                    correct_option_index=tmpl.correct_option_index,
                    explanation=tmpl.explanation,
                    practice_targets=list(tmpl.practice_targets),
                )
            )
    return exercises


def _build_dimension_exercises(
    dimension: str,
    dim: DimensionResultSchema,
    count: int,
    session_id: str,
    start_idx: int,
    *,
    min_speaking_drills: int = 0,
) -> list[PersonalizedExerciseSchema]:
    focus_reason = _build_focus_reason(dimension, dim)

    if dimension == "pronunciation":
        return _pronunciation_drills_for_dim(
            dim, count, session_id, focus_reason, start_idx
        )

    if dimension == "fluency":
        blob = " ".join(dim.areas_to_improve + [dim.evidence_summary]).lower()
        prefs: list[str] = []
        if "pause" in blob:
            prefs.append("pauses")
        if any(k in blob for k in ("pace", "wpm", "speed", "rate")):
            prefs.append("pace")
        if "filler" in blob:
            prefs.append("fillers")
        templates = _select_from_pool(
            _FLUENCY_DRILLS, prefs, count, session_id, "fluency"
        )
    else:
        if dimension == "grammar":
            mcq_pool = _GRAMMAR_DRILLS
            speak_pool = _GRAMMAR_SPEAKING_DRILLS
            prefs = _grammar_preferred_skills(dim)
        elif dimension == "vocabulary":
            mcq_pool = _VOCABULARY_DRILLS
            speak_pool = _VOCABULARY_SPEAKING_DRILLS
            prefs = _vocabulary_preferred_skills(dim)
        else:
            mcq_pool = _COHERENCE_DRILLS
            speak_pool = _COHERENCE_SPEAKING_DRILLS
            prefs = _coherence_preferred_skills(dim)

        speak_count = min(count, min_speaking_drills, len(speak_pool))
        mcq_count = count - speak_count
        mcq_templates = (
            _select_from_pool(mcq_pool, prefs, mcq_count, session_id, dimension)
            if mcq_count > 0
            else []
        )
        speak_templates = (
            _select_from_pool(
                speak_pool, prefs, speak_count, session_id, f"{dimension}_speak"
            )
            if speak_count > 0
            else []
        )
        templates = mcq_templates + speak_templates

    return [
        PersonalizedExerciseSchema(
            exercise_id=f"ex_{start_idx + idx + 1}_{tmpl.key}",
            target_dimension=dimension,
            exercise_type=tmpl.exercise_type,
            title=tmpl.title,
            focus_reason=focus_reason,
            instruction=tmpl.instruction,
            prompt=tmpl.prompt,
            options=list(tmpl.options),
            correct_option_index=tmpl.correct_option_index,
            explanation=tmpl.explanation,
            practice_targets=list(tmpl.practice_targets),
        )
        for idx, tmpl in enumerate(templates)
    ]


class PersonalizedExerciseGenerator:
    """Generates a deterministic, personalized exercise plan from an assessment report."""

    def generate(
        self, report: AssessmentReportResponse
    ) -> PersonalizedExercisePlanResponseSchema:
        scored: list[tuple[str, float, DimensionResultSchema]] = []
        for dim_name, dim_result in report.dimension_results.items():
            if dim_result.status in _SCORED_STATUSES and dim_result.score is not None:
                scored.append((dim_name, float(dim_result.score), dim_result))

        if not scored:
            raise ValueError("No scored dimensions available to generate exercises.")

        scored.sort(key=lambda item: (item[1], item[0]))

        primary_dim, primary_score, primary_result = scored[0]
        secondary_dim: Optional[str] = None
        secondary_result: Optional[DimensionResultSchema] = None
        if len(scored) >= 2 and scored[1][1] < _SECONDARY_THRESHOLD:
            secondary_dim, _, secondary_result = scored[1]

        exercises: list[PersonalizedExerciseSchema] = []
        if secondary_dim is not None and secondary_result is not None:
            # Ensure at least 2 SPEAKING_DRILL items across the 5-exercise plan.
            secondary_is_speaking = secondary_dim in ("pronunciation", "fluency")
            primary_min_speaking = 1 if secondary_is_speaking else 1
            secondary_min_speaking = 2 if secondary_is_speaking else 1
            exercises.extend(
                _build_dimension_exercises(
                    primary_dim,
                    primary_result,
                    3,
                    report.session_id,
                    0,
                    min_speaking_drills=primary_min_speaking,
                )
            )
            exercises.extend(
                _build_dimension_exercises(
                    secondary_dim,
                    secondary_result,
                    2,
                    report.session_id,
                    len(exercises),
                    min_speaking_drills=secondary_min_speaking,
                )
            )
            plan_summary = (
                f"Focused on {_DIMENSION_LABELS.get(primary_dim, primary_dim.title())} "
                f"({primary_score:.1f}/100) and "
                f"{_DIMENSION_LABELS.get(secondary_dim, secondary_dim.title())} "
                f"({scored[1][1]:.1f}/100) with 5 targeted drills."
            )
        else:
            exercises.extend(
                _build_dimension_exercises(
                    primary_dim,
                    primary_result,
                    4,
                    report.session_id,
                    0,
                    min_speaking_drills=2,
                )
            )
            if primary_score >= _ALL_STRONG_THRESHOLD:
                plan_summary = (
                    f"All scored dimensions are strong (85+); 4 advanced polish drills "
                    f"target {_DIMENSION_LABELS.get(primary_dim, primary_dim.title())} "
                    f"({primary_score:.1f}/100)."
                )
            else:
                plan_summary = (
                    f"Focused on {_DIMENSION_LABELS.get(primary_dim, primary_dim.title())} "
                    f"({primary_score:.1f}/100) with 4 targeted drills."
                )

        return PersonalizedExercisePlanResponseSchema(
            session_id=report.session_id,
            overall_score=report.overall_score,
            learning_tier_recommendation=report.learning_tier_recommendation,
            primary_focus_dimension=primary_dim,
            secondary_focus_dimension=secondary_dim,
            plan_summary=plan_summary,
            exercises=exercises,
        )
