# Nivara: Women's Health AI

AI modules for a women's wellness app, built with Python and Azure OpenAI. Nivara turns mood and menstrual cycle data into personalised insights and includes a chatbot for everyday wellness questions.

> **Disclaimer:** Nivara provides general wellness information. It is not a medical device and does not replace professional medical advice, diagnosis or treatment.

## Modules

| File | Purpose |
|---|---|
| `nivara_mood_analysis.py` | Main analysis module. Combines mood, stress, journal and cycle data into structured insights. |
| `nivara_chatbot.py` | Conversational wellness assistant with short-term memory. |
| `mood_summary_analysis.py` | Simpler version that analyses only the mood summary. |
| `sample_payload.json` | Example input for the main analysis module. |

## Features

**Mood and cycle analysis**
- Calculates statistics and labels in Python before calling the model
- Connects mood patterns to the current cycle phase
- Identifies the best and hardest logged moments
- Flags limited data when fewer than 5 entries are logged
- Returns structured JSON with status, recommendations and highlights

**Wellness chatbot**
- Remembers the last 8 conversation turns
- Limits messages to 1,500 characters
- Makes up to 3 attempts if a request fails
- Adds a reminder to consult a professional when a reply contains certain medical terms

## How the Analysis Works

```mermaid
flowchart LR
    A[Mood and cycle data] --> B[Validate]
    B --> C[Compute statistics and labels]
    C --> D[Azure OpenAI]
    D --> E[Structured JSON insights]
```

## Setup

**Requirements:** Python 3.10+ and an Azure OpenAI chat deployment, such as GPT-4o mini.

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install openai python-dotenv
```

Create a `.env` file in the project root:

```env
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_CHAT_DEPLOYMENT=your-chat-deployment-name
AZURE_OPENAI_API_VERSION=2024-02-15-preview
```

`AZURE_OPENAI_API_VERSION` is optional and used only by the chatbot. Add `.env` to `.gitignore` and never commit it.

## Usage

Run any module with its built-in example:

```bash
python nivara_mood_analysis.py
python nivara_chatbot.py
python mood_summary_analysis.py
```

### Mood and cycle analysis

```python
import json
from nivara_mood_analysis import analyze_user_wellness

with open("sample_payload.json") as f:
    payload = json.load(f)

result = analyze_user_wellness(payload)
print(json.dumps(result, indent=2))
```

The input needs these sections: `mood_summary`, `mood_trend`, `emotion_distribution`, `stress_analysis`, `recent_mood_entries` and `cycle_status`. See `sample_payload.json` for the full structure.

Output structure:

```json
{
  "status": "success",
  "analysis": {
    "current_status": {
      "emotional_overview": "",
      "stability_insight": "",
      "stress_reflection": "",
      "cycle_mood_connection": "",
      "overall_interpretation": ""
    },
    "recommendations": {
      "emotional_support": [],
      "lifestyle_suggestions": [],
      "stress_management": [],
      "cycle_phase_tips": [],
      "gentle_advice": ""
    },
    "highlights": {
      "positive_pattern": "",
      "watch_out_for": "",
      "energy_note": ""
    }
  }
}
```

If something fails, `status` is `"error"` and a `message` explains why.

### Chatbot

```python
from nivara_chatbot import NivaraChat

chat = NivaraChat()
print(chat.send("What helps with cramps?"))
print(chat.send("What about teas?"))   # uses the previous turn as context
chat.reset()                           # clears the conversation
```

## Privacy

Mood, cycle and journal data are sensitive. The analysis module sends computed statistics and selected journal text to Azure OpenAI, and the chatbot sends user messages. Obtain user consent and follow applicable privacy laws before using real data.

## Current Limitations

- Chat history is kept in memory and is lost when the program stops.
- The chatbot has no dedicated detection or escalation for crisis messages.
- Only key input fields are validated, so other missing fields can raise an error.
