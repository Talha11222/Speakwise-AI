"""
"Word of 5 Hours" rotation, Free Dictionary API enrichment, and Firestore
learnt-words persistence for SpeakWise AI (Step 2A).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import httpx

from app.schemas.word_of_five_hours import (
    LearntWordSchema,
    WordOfFiveHoursResponseSchema,
)

logger = logging.getLogger(__name__)

WINDOW_HOURS = 5
WINDOW_SECONDS = WINDOW_HOURS * 3600  # 18,000 seconds
COLLECTION_USERS = "users"
COLLECTION_LEARNT_WORDS = "learnt_words"
DICTIONARY_API_URL = "https://api.dictionaryapi.dev/api/v2/entries/en/{word}"
DICTIONARY_TIMEOUT_SEC = 3.0


@dataclass(frozen=True)
class CuratedWordEntry:
    word: str
    phonetic: str
    part_of_speech: str
    definition: str
    example: str


# 48 practical spoken-English / IELTS B1–C1 words
CURATED_WORDS: tuple[CuratedWordEntry, ...] = (
    CuratedWordEntry("pragmatic", "/præɡˈmætɪk/", "adjective", "Dealing with things sensibly and realistically in a way that is based on practical rather than theoretical considerations.", "We took a pragmatic approach to solving the scheduling conflict."),
    CuratedWordEntry("articulate", "/ɑːrˈtɪkjəleɪt/", "adjective", "Having or showing the ability to speak fluently and coherently.", "She gave an articulate explanation of her research findings."),
    CuratedWordEntry("mitigate", "/ˈmɪtɪɡeɪt/", "verb", "Make something less severe, serious, or painful.", "Planting urban trees helps mitigate summer heat in dense cities."),
    CuratedWordEntry("resilient", "/rɪˈzɪliənt/", "adjective", "Able to withstand or recover quickly from difficult conditions.", "Small businesses proved remarkably resilient during the downturn."),
    CuratedWordEntry("coherent", "/koʊˈhɪrənt/", "adjective", "Logical and consistent; easy to understand as a clear whole.", "Make sure your presentation has a coherent structure from start to finish."),
    CuratedWordEntry("versatile", "/ˈvɜːrsətəl/", "adjective", "Able to adapt or be adapted to many different functions or activities.", "Python is a versatile language used in both web apps and data science."),
    CuratedWordEntry("concise", "/kənˈsaɪs/", "adjective", "Giving a lot of information clearly and in a few words; brief but comprehensive.", "Interviewers appreciate concise answers that stay focused on the question."),
    CuratedWordEntry("plausible", "/ˈplɔːzəbəl/", "adjective", "Seeming reasonable or probable.", "That sounds like a plausible explanation for the delay."),
    CuratedWordEntry("collaborate", "/kəˈlæbəreɪt/", "verb", "Work jointly on an activity, especially to produce or create something.", "Engineering and design students often collaborate on capstone projects."),
    CuratedWordEntry("incentive", "/ɪnˈsentɪv/", "noun", "A thing that motivates or encourages one to do something.", "Lower transit fares give commuters a strong incentive to leave cars at home."),
    CuratedWordEntry("substantial", "/səbˈstænʃəl/", "adjective", "Of considerable importance, size, or worth.", "Regular speaking practice leads to substantial gains in confidence."),
    CuratedWordEntry("subtle", "/ˈsʌtəl/", "adjective", "So delicate or precise as to be difficult to analyze or describe.", "There is a subtle difference between hearing and actively listening."),
    CuratedWordEntry("feasible", "/ˈfiːzəbəl/", "adjective", "Possible to do easily or conveniently.", "Expanding the campus shuttle route is financially feasible next semester."),
    CuratedWordEntry("candid", "/ˈkændɪd/", "adjective", "Truthful and straightforward; frank.", "I appreciated her candid feedback on my rehearsal."),
    CuratedWordEntry("foster", "/ˈfɔːstər/", "verb", "Encourage or promote the development of something.", "Group discussions foster critical thinking and empathy."),
    CuratedWordEntry("ambiguous", "/æmˈbɪɡjuəs/", "adjective", "Open to more than one interpretation; having a double meaning.", "The survey question was ambiguous, so respondents answered differently."),
    CuratedWordEntry("inevitable", "/ɪnˈevɪtəbəl/", "adjective", "Certain to happen; unavoidable.", "Some nervous hesitation is inevitable during your first live speech."),
    CuratedWordEntry("comprehensive", "/ˌkɑːmprɪˈhensɪv/", "adjective", "Complete; including all or nearly all elements or aspects of something.", "The course offers a comprehensive review of academic writing."),
    CuratedWordEntry("detrimental", "/ˌdetrɪˈmentəl/", "adjective", "Tending to cause harm.", "Checking your phone constantly can be detrimental to deep focus."),
    CuratedWordEntry("empathy", "/ˈempəθi/", "noun", "The ability to understand and share the feelings of another.", "Good customer support relies on patience and genuine empathy."),
    CuratedWordEntry("diligent", "/ˈdɪlɪdʒənt/", "adjective", "Having or showing care and conscientiousness in one's work or duties.", "Diligent preparation helped him handle every follow-up question."),
    CuratedWordEntry("eloquent", "/ˈeləkwənt/", "adjective", "Fluent or persuasive in speaking or writing.", "The keynote speaker delivered an eloquent tribute to local teachers."),
    CuratedWordEntry("pivotal", "/ˈpɪvətəl/", "adjective", "Of crucial importance in relation to the development or success of something.", "Consistent feedback played a pivotal role in improving my pronunciation."),
    CuratedWordEntry("sustain", "/səˈsteɪn/", "verb", "Strengthen or support physically or mentally; keep going over time.", "Short daily sessions are easier to sustain than weekly cramming."),
    CuratedWordEntry("relevant", "/ˈreləvənt/", "adjective", "Closely connected or appropriate to what is being done or considered.", "Include two relevant examples to support your main point."),
    CuratedWordEntry("adaptable", "/əˈdæptəbəl/", "adjective", "Able to adjust to new conditions.", "An adaptable speaker adjusts their tone to match the audience."),
    CuratedWordEntry("clarity", "/ˈklærəti/", "noun", "The quality of being coherent and intelligible.", "Slowing down slightly can dramatically improve your vocal clarity."),
    CuratedWordEntry("persistent", "/pərˈsɪstənt/", "adjective", "Continuing firmly or obstinately in a course of action despite difficulty.", "Persistent effort over several weeks pays off in fluency."),
    CuratedWordEntry("insightful", "/ˈɪnsaɪtfəl/", "adjective", "Having or showing an accurate and deep understanding; perceptive.", "She made an insightful comment about urban housing trends."),
    CuratedWordEntry("proficient", "/prəˈfɪʃənt/", "adjective", "Competent or skilled in doing or using something.", "He became proficient in conversational English within a year."),
    CuratedWordEntry("alleviate", "/əˈliːvieɪt/", "verb", "Make suffering, deficiency, or a problem less severe.", "Deep breathing before speaking can alleviate stage fright."),
    CuratedWordEntry("compelling", "/kəmˈpelɪŋ/", "adjective", "Evoking interest, attention, or admiration in a powerfully irresistible way.", "She presented a compelling case for extending library hours."),
    CuratedWordEntry("discrepancy", "/dɪˈskrepənsi/", "noun", "An illogical or surprising lack of compatibility or similarity between two or more facts.", "There was a slight discrepancy between the two budget reports."),
    CuratedWordEntry("nuance", "/ˈnuːɑːns/", "noun", "A subtle difference in or shade of meaning, expression, or sound.", "Reading novels helps learners notice the nuance behind everyday idioms."),
    CuratedWordEntry("vital", "/ˈvaɪtəl/", "adjective", "Absolutely necessary or important; essential.", "Clear transitions are vital when explaining complex ideas aloud."),
    CuratedWordEntry("tangible", "/ˈtændʒəbəl/", "adjective", "Perceptible by touch; clear and definite; real.", "After a month of drills, she noticed tangible progress in her pacing."),
    CuratedWordEntry("meticulous", "/məˈtɪkjələs/", "adjective", "Showing great attention to detail; very careful and precise.", "He kept meticulous notes on every new expression he learned."),
    CuratedWordEntry("spontaneous", "/spɑːnˈteɪniəs/", "adjective", "Performed or occurring as a result of a sudden inner impulse without premeditation.", "Open-ended conversations build skill in spontaneous speaking."),
    CuratedWordEntry("credible", "/ˈkredəbəl/", "adjective", "Able to be believed; convincing.", "Citing real data makes an argument far more credible."),
    CuratedWordEntry("streamline", "/ˈstriːmlaɪn/", "verb", "Make an organization or system more efficient and effective by employing faster or simpler working methods.", "Automating attendance helped streamline the morning check-in."),
    CuratedWordEntry("allocate", "/ˈæləkeɪt/", "verb", "Distribute resources or duties for a particular purpose.", "Try to allocate ten minutes each evening to speaking aloud."),
    CuratedWordEntry("enhance", "/ɪnˈhæns/", "verb", "Intensify, increase, or further improve the quality, value, or extent of.", "Varying your vocabulary will enhance the impact of your story."),
    CuratedWordEntry("innovative", "/ˈɪnəveɪtɪv/", "adjective", "Featuring new methods; advanced and original.", "Students proposed an innovative app to reduce food waste on campus."),
    CuratedWordEntry("skeptical", "/ˈskeptɪkəl/", "adjective", "Not easily convinced; having doubts or reservations.", "Some residents were initially skeptical about the new bike lanes."),
    CuratedWordEntry("convey", "/kənˈveɪ/", "verb", "Make an idea, impression, or feeling known or understandable to someone.", "Tone and stress help convey emotion beyond the literal words."),
    CuratedWordEntry("robust", "/roʊˈbʌst/", "adjective", "Strong and healthy; vigorous and able to withstand adverse conditions.", "The team built a robust backup plan for the live demo."),
    CuratedWordEntry("reconcile", "/ˈrekənsaɪl/", "verb", "Restore friendly relations between; make one account consistent with another.", "We need to reconcile our differing timelines before Friday."),
    CuratedWordEntry("exemplify", "/ɪɡˈzemplɪfaɪ/", "verb", "Be a typical example of; illustrate or clarify by giving an example.", "Her calm delivery exemplifies confident public speaking."),
)

_CURATED_BY_LOWER: dict[str, CuratedWordEntry] = {
    entry.word.lower(): entry for entry in CURATED_WORDS
}

DictionaryFetcher = Callable[[str], Optional[Any]]


def default_dictionary_fetcher(word: str) -> Optional[Any]:
    """Fetches Free Dictionary API JSON for `word` with a 3.0s timeout."""
    url = DICTIONARY_API_URL.format(word=word.lower())
    resp = httpx.get(url, timeout=DICTIONARY_TIMEOUT_SEC)
    if resp.status_code != 200:
        return None
    return resp.json()


def _parse_dictionary_payload(
    payload: Any, fallback: CuratedWordEntry
) -> Optional[tuple[Optional[str], str, str, str]]:
    """
    Extracts `(phonetic, part_of_speech, definition, example)` from Free Dictionary API
    JSON payload, filling any missing field from `fallback`.
    """
    if not isinstance(payload, list) or not payload:
        return None
    entry = payload[0]
    if not isinstance(entry, dict):
        return None

    phonetic: Optional[str] = None
    raw_phonetic = entry.get("phonetic")
    if isinstance(raw_phonetic, str) and raw_phonetic.strip():
        phonetic = raw_phonetic.strip()
    else:
        for ph in entry.get("phonetics") or []:
            if isinstance(ph, dict):
                txt = ph.get("text")
                if isinstance(txt, str) and txt.strip():
                    phonetic = txt.strip()
                    break
    if not phonetic:
        phonetic = fallback.phonetic

    part_of_speech: Optional[str] = None
    definition: Optional[str] = None
    example: Optional[str] = None

    for meaning in entry.get("meanings") or []:
        if not isinstance(meaning, dict):
            continue
        pos = meaning.get("partOfSpeech")
        for def_item in meaning.get("definitions") or []:
            if not isinstance(def_item, dict):
                continue
            raw_def = def_item.get("definition")
            if isinstance(raw_def, str) and raw_def.strip() and definition is None:
                definition = raw_def.strip()
                if isinstance(pos, str) and pos.strip():
                    part_of_speech = pos.strip()
            raw_ex = def_item.get("example")
            if isinstance(raw_ex, str) and raw_ex.strip() and example is None:
                example = raw_ex.strip()
        if definition is not None and example is not None:
            break

    if definition is None:
        return None

    return (
        phonetic,
        part_of_speech or fallback.part_of_speech,
        definition,
        example or fallback.example,
    )


class WordOfFiveHoursService:
    """Manages deterministic 5-hour word rotation, dictionary lookup, and learnt words."""

    def __init__(
        self,
        db: Any,
        *,
        dictionary_fetcher: Optional[DictionaryFetcher] = None,
    ) -> None:
        self._db = db
        self._fetcher = dictionary_fetcher or default_dictionary_fetcher
        self._cache: dict[str, tuple[Optional[str], str, str, str, str]] = {}

    def _learnt_collection(self, uid: str):
        return (
            self._db.collection(COLLECTION_USERS)
            .document(uid)
            .collection(COLLECTION_LEARNT_WORDS)
        )

    def _load_learnt_docs(self, uid: str) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = []
        for snap in self._learnt_collection(uid).stream():
            if not snap.exists:
                continue
            data = snap.to_dict() or {}
            if data.get("word"):
                docs.append(data)
        docs.sort(key=lambda d: int(d.get("learned_at", 0)), reverse=True)
        return docs

    def _resolve_word_details(
        self, curated: CuratedWordEntry
    ) -> tuple[Optional[str], str, str, str, str]:
        key = curated.word.lower()
        if key in self._cache:
            return self._cache[key]

        try:
            payload = self._fetcher(key)
            parsed = _parse_dictionary_payload(payload, curated)
            if parsed is not None:
                phonetic, pos, definition, example = parsed
                result = (phonetic, pos, definition, example, "dictionary_api")
                self._cache[key] = result
                return result
        except Exception as exc:
            logger.warning(
                "Dictionary API lookup failed for word=%s error=%s; using curated fallback.",
                key,
                type(exc).__name__,
            )

        fallback_result = (
            curated.phonetic,
            curated.part_of_speech,
            curated.definition,
            curated.example,
            "curated_fallback",
        )
        self._cache[key] = fallback_result
        return fallback_result

    def _select_slot_entry(
        self, slot_index: int, slot_id: str, learnt_docs: list[dict[str, Any]]
    ) -> tuple[CuratedWordEntry, bool]:
        # If user already acknowledged a word in this exact 5-hour slot, return it.
        for doc in learnt_docs:
            if doc.get("slot_id") == slot_id:
                word_lower = str(doc.get("word", "")).lower()
                if word_lower in _CURATED_BY_LOWER:
                    return _CURATED_BY_LOWER[word_lower], True
                return (
                    CuratedWordEntry(
                        word=str(doc["word"]),
                        phonetic=str(doc.get("phonetic") or ""),
                        part_of_speech=str(doc.get("part_of_speech") or "noun"),
                        definition=str(doc.get("definition") or ""),
                        example=str(doc.get("example") or ""),
                    ),
                    True,
                )

        learnt_words_lower = {str(d.get("word", "")).lower() for d in learnt_docs}
        n = len(CURATED_WORDS)
        start_idx = slot_index % n
        for offset in range(n):
            candidate = CURATED_WORDS[(start_idx + offset) % n]
            if candidate.word.lower() not in learnt_words_lower:
                return candidate, False

        # All 48 curated words learnt -> wrap cleanly
        return CURATED_WORDS[start_idx], False

    def _build_response(
        self,
        *,
        slot_id: str,
        next_word_at: int,
        seconds_until_next: int,
        curated: CuratedWordEntry,
        acknowledged: bool,
        learnt_docs: list[dict[str, Any]],
    ) -> WordOfFiveHoursResponseSchema:
        phonetic, pos, definition, example, source = self._resolve_word_details(curated)
        learnt_schemas = [
            LearntWordSchema(
                word=str(d["word"]),
                phonetic=d.get("phonetic"),
                part_of_speech=str(d.get("part_of_speech") or "noun"),
                definition=str(d.get("definition") or ""),
                example=str(d.get("example") or ""),
                learned_at=int(d.get("learned_at", 0)),
            )
            for d in learnt_docs
        ]
        return WordOfFiveHoursResponseSchema(
            slot_id=slot_id,
            word=curated.word,
            phonetic=phonetic,
            part_of_speech=pos,
            definition=definition,
            example=example,
            window_hours=WINDOW_HOURS,
            next_word_at=next_word_at,
            seconds_until_next=seconds_until_next,
            acknowledged=acknowledged,
            source=source,  # type: ignore[arg-type]
            learnt_words_count=len(learnt_schemas),
            learnt_words=learnt_schemas,
        )

    def get_current_word(
        self, uid: str, *, now_epoch: Optional[int] = None
    ) -> WordOfFiveHoursResponseSchema:
        now = int(time.time()) if now_epoch is None else int(now_epoch)
        slot_index = now // WINDOW_SECONDS
        slot_id = f"slot_{slot_index}"
        next_word_at = (slot_index + 1) * WINDOW_SECONDS
        seconds_until_next = max(0, next_word_at - now)

        learnt_docs = self._load_learnt_docs(uid)
        curated, acknowledged = self._select_slot_entry(slot_index, slot_id, learnt_docs)
        return self._build_response(
            slot_id=slot_id,
            next_word_at=next_word_at,
            seconds_until_next=seconds_until_next,
            curated=curated,
            acknowledged=acknowledged,
            learnt_docs=learnt_docs,
        )

    def acknowledge_current_word(
        self,
        uid: str,
        *,
        slot_id: Optional[str] = None,
        word: Optional[str] = None,
        now_epoch: Optional[int] = None,
    ) -> WordOfFiveHoursResponseSchema:
        _ = (slot_id, word)
        now = int(time.time()) if now_epoch is None else int(now_epoch)
        slot_index = now // WINDOW_SECONDS
        current_slot_id = f"slot_{slot_index}"
        next_word_at = (slot_index + 1) * WINDOW_SECONDS
        seconds_until_next = max(0, next_word_at - now)

        learnt_docs = self._load_learnt_docs(uid)
        curated, already_ack = self._select_slot_entry(
            slot_index, current_slot_id, learnt_docs
        )

        if not already_ack:
            phonetic, pos, definition, example, _ = self._resolve_word_details(curated)
            doc_ref = self._learnt_collection(uid).document(curated.word.lower())
            existing = doc_ref.get()
            if existing.exists:
                existing_data = existing.to_dict() or {}
                learned_at = int(existing_data.get("learned_at", now))
            else:
                learned_at = now
            doc_ref.set(
                {
                    "word": curated.word,
                    "phonetic": phonetic,
                    "part_of_speech": pos,
                    "definition": definition,
                    "example": example,
                    "slot_id": current_slot_id,
                    "learned_at": learned_at,
                }
            )
            learnt_docs = self._load_learnt_docs(uid)

        return self._build_response(
            slot_id=current_slot_id,
            next_word_at=next_word_at,
            seconds_until_next=seconds_until_next,
            curated=curated,
            acknowledged=True,
            learnt_docs=learnt_docs,
        )
