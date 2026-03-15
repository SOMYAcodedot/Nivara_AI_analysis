
import json
from openai import AzureOpenAI
from dotenv import load_dotenv
import os

# ---------------------------------------------------
# 1. Azure OpenAI Configuration
# ---------------------------------------------------
load_dotenv()

AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
CHAT_MODEL_NAME = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")  # your GPT-4o deployment name


client = AzureOpenAI(
    api_key=AZURE_API_KEY,
    azure_endpoint=AZURE_ENDPOINT,
    api_version="2024-02-15-preview"
)


# ---------------------------------------------------
# 2. Mood Analysis Function
# Takes mood summary JSON and returns AI analysis
# ---------------------------------------------------

def generate_mood_ai_analysis(mood_data: dict) -> dict:

    # -------------------------------
    # System prompt
    # Defines AI behavior and tone
    # -------------------------------

    system_prompt = """
You are an emotionally intelligent wellness AI helping women understand mood patterns.

Your task is to analyze structured mood summary data and translate it into meaningful emotional insights.

You MUST interpret the metrics provided and explain what they indicate about the user's emotional wellbeing.

Interpretation guidelines:

Mood Score
- 0–3 → emotionally difficult period
- 4–6 → mixed or fluctuating mood
- 7–10 → generally positive emotional state

Mood Stability Index
- <40 → unstable emotional pattern
- 40–70 → moderate emotional fluctuations
- >70 → emotionally stable

Stress Percentage
- <20% → low stress exposure
- 20–40% → moderate stress
- >40% → elevated stress pattern

Emotional Variance / Weekly Variation
- <1 → very stable emotions
- 1–2 → normal emotional fluctuations
- >2 → strong mood swings

Important:
• Explain what the numbers mean emotionally
• Refer directly to the values in the data
• Avoid generic encouragement
• Provide insight about patterns
• If data entries are few, acknowledge that trends may be limited

Tone:
Warm, empathetic, supportive — like a thoughtful friend who understands emotional patterns.

Return ONLY JSON in this format:

{
  "current_status": {
    "emotional_overview": "",
    "stability_insight": "",
    "stress_reflection": "",
    "overall_interpretation": ""
  },
  "recommendations": {
    "emotional_support": [],
    "lifestyle_suggestions": [],
    "stress_management": [],
    "gentle_advice": ""
  }
}"""

    # ----------------------------------
    # User prompt containing actual data
    # ----------------------------------

    user_prompt = {
    "task": "Analyze the mood summary and explain the emotional patterns behind the metrics.",
    "instruction": "Use the numbers to infer mood trends and emotional stability.",
    "mood_summary_data": mood_data
    }

    try:

        # ----------------------------------
        # 3. Call Azure OpenAI model
        # ----------------------------------

        response = client.chat.completions.create(
            model=CHAT_MODEL_NAME,  # Azure deployed model name
            temperature=0.4,  # Lower = more consistent responses
            response_format={"type": "json_object"},  # Force JSON output
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_prompt)}
            ]
        )

        # ----------------------------------
        # 4. Parse model response safely
        # ----------------------------------

        ai_output = response.choices[0].message.content

        return json.loads(ai_output)

    except json.JSONDecodeError:

        # If model returns invalid JSON
        return {
            "error": "Invalid JSON returned by model",
            "raw_output": ai_output
        }

    except Exception as e:

        # Catch API errors or network issues
        return {
            "error": "AI analysis failed",
            "details": str(e)
        }


# ---------------------------------------------------
# 3. Example mood summary input from frontend
# ---------------------------------------------------

mood_input = {
  "period_days": 30,
  "total_entries": 7,
  "average_mood": 5.6,
  "dominant_emotion": "hopeful",
  "stress_level": "Low",
  "stress_percentage": 14.3,
  "weekly_variation": 1.8,
  "mood_stability_index": 60,
  "cycle_phase": None,
  "emotional_variance": 1.8
}


# ---------------------------------------------------
# 4. Run analysis
# ---------------------------------------------------

result = generate_mood_ai_analysis(mood_input)

# Pretty print JSON
print(json.dumps(result, indent=2))