import hashlib
from typing import Optional

from app.schemas.conversation import TopicItem

SURPRISE_TOPIC_ID = "surprise_ai"

CURATED_TOPICS: list[TopicItem] = [
    TopicItem(
        topic_id="daily_routines",
        title="Daily Routines & Habits",
        category="Everyday Life",
        description="Talk about how you organize your day, morning habits, and favorite ways to unwind.",
        recommended_tiers=["FOUNDATION", "DEVELOPING"],
    ),
    TopicItem(
        topic_id="food_and_cooking",
        title="Favorite Foods & Dining Culture",
        category="Everyday Life",
        description="Describe dishes you enjoy, home cooking versus eating out, and memorable meals.",
        recommended_tiers=["FOUNDATION", "DEVELOPING"],
    ),
    TopicItem(
        topic_id="university_study_habits",
        title="University Life & Study Strategies",
        category="Academic & Study",
        description="Discuss effective learning habits, managing deadlines, and collaborating on group projects.",
        recommended_tiers=["DEVELOPING", "COMPETENT"],
    ),
    TopicItem(
        topic_id="tech_in_daily_life",
        title="Technology & AI in Everyday Life",
        category="Technology & Society",
        description="Explore how smartphones and AI tools shape communication, learning, and productivity.",
        recommended_tiers=["DEVELOPING", "COMPETENT", "ADVANCED"],
    ),
    TopicItem(
        topic_id="career_interview_prep",
        title="Career Goals & Job Interviews",
        category="Career & Professional",
        description="Practice introducing your strengths, project experience, and long-term career ambitions.",
        recommended_tiers=["COMPETENT", "ADVANCED"],
    ),
    TopicItem(
        topic_id="travel_and_culture",
        title="Travel Experiences & Cultural Exchange",
        category="Culture & World",
        description="Share places you would love to visit, local traditions, and lessons learned from travel.",
        recommended_tiers=["FOUNDATION", "DEVELOPING", "COMPETENT"],
    ),
    TopicItem(
        topic_id="work_life_balance",
        title="Productivity, Stress & Well-Being",
        category="Lifestyle",
        description="Reflect on balancing academic or professional demands with rest, exercise, and hobbies.",
        recommended_tiers=["DEVELOPING", "COMPETENT", "ADVANCED"],
    ),
    TopicItem(
        topic_id="sustainable_future",
        title="Innovation & Environmental Responsibility",
        category="Global Issues",
        description="Debate practical solutions for cleaner cities, renewable energy, and responsible consumption.",
        recommended_tiers=["COMPETENT", "ADVANCED"],
    ),
]

_TOPIC_BY_ID: dict[str, TopicItem] = {t.topic_id: t for t in CURATED_TOPICS}


def list_curated_topics() -> list[TopicItem]:
    return list(CURATED_TOPICS)


def resolve_topic(
    topic_id: str,
    learning_tier: str,
    seed_hint: str,
    custom_topic: Optional[str] = None,
) -> TopicItem:
    """Resolves a topic ID (or surprise/custom selection) to a concrete TopicItem."""
    normalized_tier = (learning_tier or "FOUNDATION").upper()

    if custom_topic:
        return TopicItem(
            topic_id="custom_topic",
            title=custom_topic,
            category="Custom Practice",
            description=f"Open English speaking conversation focused on: {custom_topic}.",
            recommended_tiers=[normalized_tier],
        )

    if topic_id == SURPRISE_TOPIC_ID:
        tier_matches = [
            t for t in CURATED_TOPICS if normalized_tier in t.recommended_tiers
        ]
        pool = tier_matches if tier_matches else CURATED_TOPICS
        digest = hashlib.sha256(seed_hint.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % len(pool)
        return pool[index]

    topic = _TOPIC_BY_ID.get(topic_id)
    if topic is None:
        raise ValueError(f"Unknown topic_id '{topic_id}'.")
    return topic
