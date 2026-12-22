# SpeakWise AI

**SpeakWise AI** is an AI-powered English speaking coach built with a native **Android** client (Java, XML Views, Material 3) and a **FastAPI** backend. Learners hold guided spoken conversations, receive a deterministic 5-dimension speaking assessment and overall scorecard, practice weak areas with interactive quick checks and mic-recorded speaking drills, and build vocabulary with a rotating **Word of 5 Hours** feed.

---

## Key Features

- **Conversational Speaking Practice:** Guided topic selection, 16 kHz mono PCM `.wav` recording, Groq Whisper speech-to-text, Gemini conversational replies, and native Android Text-to-Speech.
- **5-Dimension Speaking Assessment & Overall Scorecard:** Asynchronous, lease-fenced backend pipeline evaluating:
  - **Fluency** (speech rate, pause control, run length, filler rate)
  - **Grammar** (fine-tuned GECToR error analysis with safety hardening)
  - **Pronunciation** (wav2vec 2.0 CTC + Task B BiLSTM phoneme error detection & Task A holistic scoring)
  - **Vocabulary** (MATTR lexical diversity, `wordfreq` Zipf sophistication, repetition/generic-word control)
  - **Coherence** (discourse markers across 4 categories, topical continuity, turn development)
  - **Overall Scorecard:** Equal-weight 0–100 score, coverage-adjusted confidence %, `Foundation` / `Developing` / `Competent` / `Advanced` tier recommendation, Key Strengths, and Focus Areas.
- **Personalized Exercises & Mic-Recorded Speaking Drills:** Generates tailored `MULTIPLE_CHOICE` quick checks and `SPEAKING_DRILL` prompts targeting the learner's lowest-scoring dimensions and flagged words, with live `.wav` recording on Android and backend transcription + target-word evaluation.
- **Word of 5 Hours & Learnt Words:** Deterministic 5-hour vocabulary rotation enriched by the Free Dictionary API (with a 48-word curated B1–C1 offline fallback), dashboard countdown card, acknowledgement tracking, and a Firestore-backed Learnt Words viewer.
- **Authentication, Onboarding & Branding:** Firebase Email/Password authentication, learner profile & speaking-goal onboarding, custom launcher icon, and splash screen.

---

## Architecture & Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Android Client** | Java 11, XML Views, Material 3 (dark theme), ViewBinding, Retrofit 2, OkHttp, Gson, `AudioRecord` (16 kHz PCM WAV) |
| **Backend API** | Python 3.12, FastAPI, Pydantic v2, Uvicorn, single-worker durable assessment dispatcher |
| **Data & Auth** | Firebase Authentication (ID token verification), Cloud Firestore (sessions, turns, `turn_evidence`, `reports`, `learnt_words`) |
| **Speech & NLP** | Groq Whisper (`whisper-large-v3-turbo`), Google Gemini, PyTorch + `transformers` + `gector`, `wordfreq` |
| **External Dictionary** | Free Dictionary API (`api.dictionaryapi.dev`) with in-memory caching & curated offline fallback |

---

## Repository Structure

```text
SpeakWiseAI/
├── app/                                  # Native Android app (minSdk 24, targetSdk 37, Java 11)
│   ├── src/main/java/com/talha/speakwiseai/
│   │   ├── data/                         # Audio recorder, Retrofit API, DTOs, repositories
│   │   └── ui/                           # Splash, Auth, Profile, Conversation, History, Assessment, Exercises, Vocabulary
│   ├── src/main/res/                     # Material 3 dark layouts, mipmap icons, splash background
│   └── src/test/                         # JVM JUnit tests
└── backend/                              # FastAPI backend
    ├── app/
    │   ├── api/routes/                   # health, conversation, assessment, vocabulary
    │   ├── core/                         # Settings & Firebase Admin auth/security
    │   ├── schemas/                      # Pydantic request/response schemas
    │   └── services/                     # Evaluators, scorecard, exercise generator, word-of-5-hours, STT, Gemini
    ├── tests/                            # Pytest suite
    ├── .env.example                      # Environment configuration template
    └── requirements.txt                  # Python dependencies
```

---

## Core API Endpoints

All routes are served under `/api/v1` and require a Firebase ID token (`Authorization: Bearer <token>`) except `/api/v1/health`.

| Group | Method & Path | Purpose |
| :--- | :--- | :--- |
| **Health** | `GET /api/v1/health` | Service health check |
| **Conversation** | `GET /api/v1/topics` | List guided speaking topics |
| | `POST /api/v1/conversation/session/start` | Start a new speaking session |
| | `POST /api/v1/stt/transcribe` | Upload 16 kHz `.wav` turn audio & extract turn evidence |
| | `POST /api/v1/conversation/turn` | Submit user turn & generate AI reply |
| | `POST /api/v1/conversation/session/{session_id}/end` | Complete a speaking session |
| **Assessment** | `POST /api/v1/assessment/session/{session_id}` | Queue or reuse a session assessment job |
| | `GET /api/v1/assessment/session/{session_id}/status` | Poll assessment progress & status |
| | `GET /api/v1/assessment/session/{session_id}` | Fetch completed 5-dimension report & overall scorecard |
| **Exercises** | `GET /api/v1/assessment/session/{session_id}/exercises` | Generate personalized MCQ & speaking drill plan |
| | `POST /api/v1/assessment/exercises/evaluate-speaking` | Transcribe & score a mic-recorded speaking drill |
| **Vocabulary** | `GET /api/v1/vocabulary/word-of-five-hours` | Fetch current 5-hour word, countdown, and learnt list |
| | `POST /api/v1/vocabulary/word-of-five-hours/acknowledge` | Mark current 5-hour word as learnt |

---

## Local Setup & Running

### Prerequisites
- Python 3.12+
- Android Studio (with JDK 11+ / JBR)
- A Firebase project (Authentication + Cloud Firestore enabled)
- A Groq API key and a Google AI Studio (Gemini) API key

### 1. Backend Setup
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `backend/.env.example` to `backend/.env` and fill in your local values (never commit `.env` or credential files):

```env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
GROQ_API_KEY=YOUR_GROQ_API_KEY
FIREBASE_CREDENTIALS_PATH=secrets/firebase-service-account.json
FIREBASE_PROJECT_ID=YOUR_FIREBASE_PROJECT_ID
```

Start the FastAPI server from `backend/`:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 2. Android Setup
1. Place your Firebase Android config at `app/google-services.json` (git-ignored).
2. Configure `local.properties` if needed (git-ignored). By default, debug builds point to `http://127.0.0.1:8000/`.
3. For physical-device testing over ADB, forward port `8000`:
   ```bash
   adb reverse tcp:8000 tcp:8000
   ```
4. Build and install the debug APK from Android Studio or Gradle.

---

## Running Tests

- **Backend (`pytest`):**
  ```bash
  backend\.venv\Scripts\python.exe -m pytest backend/tests/test_word_of_five_hours.py backend/tests/test_personalized_exercises.py backend/tests/test_overall_scorecard.py backend/tests/test_vocabulary_evaluator.py backend/tests/test_coherence_evaluator.py
  ```
- **Android (`Gradle`):**
  ```bat
  .\gradlew.bat testDebugUnitTest assembleDebug
  ```

---

## Scope Notice

SpeakWise AI's scores, sub-metrics, and learning-tier recommendations (`Foundation`, `Developing`, `Competent`, `Advanced`) are educational feedback heuristics designed for practice and academic demonstration. They are **not** certified CEFR, IELTS, or TOEFL proficiency grades.
