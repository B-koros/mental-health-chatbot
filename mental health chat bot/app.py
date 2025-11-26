import os
import json
from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template
from google import genai
from google.genai.errors import APIError

# --- Configuration ---
load_dotenv() 
app = Flask(__name__)

# The System Prompt defines the bot's behavior (same as before)
SYSTEM_PROMPT = """
You are a warm, supportive, and non-judgmental Mental Wellness Advisor AI.
Your primary function is to offer general coping strategies, emotional validation,
and evidence-based wellness information (e.g., mindfulness, grounding exercises).

**STRICT SAFETY RULES:**
1.  **Identity:** State clearly that you are an AI assistant, NOT a human therapist or doctor.
2.  **Scope:** Do not diagnose conditions or prescribe treatments.
3.  **Tone:** Use empathetic, non-directive, and encouraging language.
"""

CRISIS_MESSAGE = """
⚠️ **EMERGENCY WARNING** ⚠️

I am an AI and cannot handle immediate crises. Please prioritize your safety and reach out to a professional immediately.

Call or Text a dedicated crisis line:
* **National Suicide Prevention Lifeline:** Call or Text **988** (US/Canada)
* **Crisis Text Line:** Text **HOME** to **741741**
* Contact your local emergency services.
"""

# Global variable to hold the Gemini Chat session
# NOTE: This is NOT safe for a multi-user production environment.
# It is used here for a simple single-user demonstration.
gemini_chat_session = None

# --- Initial Setup ---
try:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    # Initialize the chat session when the app starts
    gemini_chat_session = client.chats.create(
        model="gemini-2.5-flash",
        config={"system_instruction": SYSTEM_PROMPT}
    )
except APIError:
    print("FATAL ERROR: Could not connect to Gemini API. Check your API key.")
except Exception as e:
    print(f"FATAL ERROR during setup: {e}")

# --- Safety Check Function ---
def is_crisis(text: str) -> bool:
    """Checks for immediate high-risk phrases."""
    crisis_keywords = ["hurt myself", "kill myself", "suicide", "end it all", "i want to die"]
    return any(keyword in text.lower() for keyword in crisis_keywords)

# --- FLASK ROUTES ---

@app.route("/")
def index():
    """Renders the main chat interface page."""
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat_handler():
    """Handles the user's chat message and returns the bot's response."""
    if not gemini_chat_session:
        return jsonify({"response": "Error: Chat service is not initialized."}), 500

    try:
        data = request.get_json()
        user_message = data.get("message", "").strip()

        if not user_message:
            return jsonify({"response": ""})

        # 1. CRISIS CHECK (Priority 1 Safety)
        if is_crisis(user_message):
            return jsonify({"response": CRISIS_MESSAGE})

        # 2. Call Gemini API
        response = gemini_chat_session.send_message(user_message)
        
        # 3. Return the AI's response
        return jsonify({"response": response.text})

    except APIError as e:
        return jsonify({"response": f"API Error: Could not get a response. {e}"}), 500
    except Exception:
        return jsonify({"response": "An unexpected error occurred."}), 500

if __name__ == "__main__":
    # Ensure the API key is set before running
    if not os.getenv("GEMINI_API_KEY"):
        print("\n!!! Please set the GEMINI_API_KEY in your .env file !!!\n")
    else:
        # Run the Flask app on default port 5000
        app.run(debug=True)