from flask import Flask, render_template_string, request, jsonify
import sqlite3
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
DB_NAME = "chat_logs.db"

# Knowledge Base for Customer Support / FAQ
FAQ_DATA = {
    "hello hi hey": "Hello! Welcome to Customer Support. How can I assist you today?",
    "working hours timing open": "Our support team is available Monday to Friday, from 9:00 AM to 6:00 PM IST.",
    "refund return policy money back": "You can request a full refund within 14 days of purchase if the service hasn't been used.",
    "pricing plans cost subscription": "We offer a Free Starter plan, a Pro plan at ₹499/month, and custom Enterprise plans.",
    "contact support email phone": "You can reach our team directly at support@example.com or call +91-9876543210.",
    "account password reset login": "Click on 'Forgot Password' on the login page to receive a password reset link via email.",
    "bye thank you thanks": "You're welcome! Have a great day ahead."
}

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_message TEXT,
            bot_response TEXT,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

def get_response(user_query):
    questions = list(FAQ_DATA.keys())
    answers = list(FAQ_DATA.values())
    
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(questions + [user_query.lower()])
    similarity = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    
    best_match_idx = similarity.argmax()
    if similarity[0][best_match_idx] > 0.15:
        return answers[best_match_idx]
    return "I'm sorry, I didn't quite understand that. Please contact support@example.com for further assistance."

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Customer Support Chatbot</title>
    <style>
        body { font-family: Arial, sans-serif; background: #f4f4f9; display: flex; justify-content: center; padding-top: 50px; }
        .chat-box { width: 420px; background: white; border-radius: 10px; box-shadow: 0 4px 10px rgba(0,0,0,0.1); overflow: hidden; }
        .header { background: #2563eb; color: white; padding: 15px; text-align: center; font-weight: bold; }
        .messages { height: 320px; overflow-y: auto; padding: 15px; display: flex; flex-direction: column; gap: 10px; }
        .msg { padding: 10px 14px; border-radius: 8px; max-width: 80%; font-size: 14px; }
        .user { background: #2563eb; color: white; align-self: flex-end; }
        .bot { background: #e5e7eb; color: #111827; align-self: flex-start; }
        .input-area { display: flex; border-top: 1px solid #ddd; }
        input { flex: 1; padding: 12px; border: none; outline: none; }
        button { background: #2563eb; color: white; border: none; padding: 0 20px; cursor: pointer; }
    </style>
</head>
<body>
    <div class="chat-box">
        <div class="header">AI-Powered Support Chatbot</div>
        <div class="messages" id="messages">
            <div class="msg bot">Hi! Ask me about pricing, refunds, working hours, or account help.</div>
        </div>
        <div class="input-area">
            <input type="text" id="userInput" placeholder="Type your question..." onkeypress="if(event.key==='Enter') sendMessage()">
            <button onclick="sendMessage()">Send</button>
        </div>
    </div>
    <script>
        async function sendMessage() {
            const input = document.getElementById("userInput");
            const text = input.value.trim();
            if (!text) return;
            addMessage(text, "user");
            input.value = "";
            const res = await fetch("/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message: text })
            });
            const data = await res.json();
            addMessage(data.response, "bot");
        }
        function addMessage(text, sender) {
            const div = document.createElement("div");
            div.className = "msg " + sender;
            div.innerText = text;
            const box = document.getElementById("messages");
            box.appendChild(div);
            box.scrollTop = box.scrollHeight;
        }
    </script>
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route("/chat", methods=["POST"])
def chat():
    user_msg = request.json.get("message", "")
    bot_reply = get_response(user_msg)
    
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO interactions (user_message, bot_response, timestamp) VALUES (?, ?, ?)",
        (user_msg, bot_reply, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()
    
    return jsonify({"response": bot_reply})

if __name__ == "__main__":
    init_db()
    app.run(debug=True)
