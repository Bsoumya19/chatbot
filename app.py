import os
import time
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

# Safe API Key loading (Streamlit Secrets ya Environment Variable se)
api_key = st.secrets.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")

st.set_page_config(page_title="Smart Campus & Study AI", page_icon="🎓", layout="centered")

if not api_key:
    st.error("⚠️ GEMINI_API_KEY missing! Please add it in Streamlit Cloud Secrets.")
    st.stop()

# Initialize Gemini Client
client = genai.Client(api_key=api_key)

# Automatically fetch working Gemini models for this API key
@st.cache_data(ttl=3600)
def get_available_models():
    priority = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]
    discovered = []
    try:
        for m in client.models.list():
            name = m.name.replace("models/", "")
            if "gemini" in name and "embedding" not in name and "imagen" not in name and "veo" not in name:
                discovered.append(name)
    except Exception:
        pass
    
    final_list = []
    for m in priority + discovered:
        if m not in final_list:
            final_list.append(m)
    return final_list

# Sidebar: PDF Upload (RAG) and Clear Chat
with st.sidebar:
    st.header("📚 Knowledge Base (PDF)")
    uploaded_file = st.file_uploader("Upload your Notes, Syllabus, or Brochure", type=["pdf"])
    
    pdf_text = ""
    if uploaded_file is not None:
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            pdf_text += page.extract_text() or ""
        st.success(f"✅ PDF loaded! ({len(reader.pages)} pages)")
        
    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Main Title
st.title("🎓 Smart Campus & Study Assistant")
st.caption("Ask questions from your notes, take quizzes, or use the interactive buttons below!")

# Initialize Chat History Memory
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your Smart Campus & Study Assistant. How can I help you today?"}
    ]

# Display previous messages on screen
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Interactive Quick-Action Buttons
st.write("**⚡ Quick Actions:**")
col1, col2, col3 = st.columns(3)
selected_prompt = None

with col1:
    if st.button("📝 Generate 3 MCQs", use_container_width=True):
        selected_prompt = "Create 3 interactive multiple-choice questions (MCQs) based on my uploaded notes or a general computer science topic, and hide the answers at the very bottom."
with col2:
    if st.button("📖 Summarize Notes", use_container_width=True):
        selected_prompt = "Provide a concise, easy-to-read bullet-point summary of the uploaded document."
with col3:
    if st.button("📅 Create Study Plan", use_container_width=True):
        selected_prompt = "Create a smart 7-day study timetable to help me prepare for my exams."

# Handle user input or button click
user_input = st.chat_input("Type your question here...")
final_prompt = selected_prompt if selected_prompt else user_input

if final_prompt:
    st.session_state.messages.append({"role": "user", "content": final_prompt})
    with st.chat_message("user"):
        st.markdown(final_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            system_instruction = (
                "You are a helpful, professional, and friendly Campus & Education AI Assistant. "
                "Always respond strictly in clear, natural English. "
                "If the user provides PDF context, base your answers accurately on that document."
            )
            
            context_prompt = final_prompt
            if pdf_text:
                context_prompt = f"Document Context:\n{pdf_text[:15000]}\n\nUser Question: {final_prompt}"

            chat_history = [
                types.Content(
                    role="user" if m["role"] == "user" else "model",
                    parts=[types.Part.from_text(text=m["content"])]
                )
                for m in st.session_state.messages[:-1]
            ]
            chat_history.append(
                types.Content(role="user", parts=[types.Part.from_text(text=context_prompt)])
            )

            models_to_try = get_available_models()
            bot_reply = None
            last_error = ""

            for model_name in models_to_try:
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=chat_history,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.7
                        )
                    )
                    bot_reply = response.text
                    break
                except Exception as e:
                    last_error = str(e)
                    if "503" in last_error or "UNAVAILABLE" in last_error:
                        time.sleep(1.5)
                    continue

            if bot_reply:
                st.markdown(bot_reply)
                st.session_state.messages.append({"role": "assistant", "content": bot_reply})
            else:
                st.error(f"Could not get a response right now. Last error: {last_error}")
