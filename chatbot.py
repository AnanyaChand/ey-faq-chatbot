import streamlit as st
from google import genai
from pinecone import Pinecone
from groq import Groq
import os

GEMINI_KEY = os.environ.get("GEMINI_KEY")
PINECONE_KEY = os.environ.get("PINECONE_KEY")
GROQ_KEY = os.environ.get("GROQ_KEY")

gemini_client = genai.Client(api_key=GEMINI_KEY)
pc = Pinecone(api_key=PINECONE_KEY)
index = pc.Index("ey-faq")
groq_client = Groq(api_key=GROQ_KEY)


st.set_page_config(page_title="EY Chatbot", page_icon="💼")

st.title("💼 EY Careers Chatbot")
st.write("Ask me anything about EY careers!")

# initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "suggested" not in st.session_state:
    st.session_state.suggested = None
if "pending_answer" not in st.session_state:
    st.session_state.pending_answer = None

# suggestion buttons at top
st.markdown("**💡 Try asking:**")
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("📋 Interview tips"):
        st.session_state.suggested = "What are some tips for the EY interview process?"
with col2:
    if st.button("🎓 Internships"):
        st.session_state.suggested = "What internships does EY offer?"
with col3:
    if st.button("💰 Benefits"):
        st.session_state.suggested = "What benefits does EY provide?"

def search_pinecone(query):
    result = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=query
    )
    q_vector = result.embeddings[0].values
    results = index.query(
        vector=q_vector,
        top_k=3,
        include_metadata=True
    )
    chunks = [r["metadata"]["text"] for r in results["matches"]]
    return "\n\n".join(chunks)

def get_answer(question):
    context = search_pinecone(question)
    prompt = f"""You are a friendly EY Careers FAQ assistant.

Your behavior rules:
1. If the user sends a greeting like "hi","hello","hey" etc - respond warmly and introduce yourself. Tell them you can answer questions about EY careers, internships, benefits, culture, and recruitment process.
2. If the question is NOT related to EY careers - politely say you can only answer EY career related questions and suggest 2-3 relevant topics they can ask about.
3. If the question IS related to EY careers - answer using ONLY the context below. Be helpful and clear.
4. At the end of EVERY answer, add 2 follow-up questions formatted EXACTLY like this:
**You might also want to know:**
- [follow up question 1]?
- [follow up question 2]?

Context from EY FAQ:
{context}

Question: {question}
Answer:"""
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

def extract_followups(answer):
    followups = []
    lines = answer.split("\n")
    for line in lines:
        line = line.strip()
        if line.startswith("- ") and line.endswith("?"):
            q = line[2:].strip()
            followups.append(q)
    return followups

def display_answer(question):
    with st.chat_message('user'):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer=get_answer(question)
        st.write(answer)
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.pending_answer = answer

# display all previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# process suggested question
if st.session_state.suggested:
    question = st.session_state.suggested
    st.session_state.suggested = None
    display_answer(question)
    st.rerun()

# show follow-up buttons from last answer
if st.session_state.pending_answer:
    followups = extract_followups(st.session_state.pending_answer)
    if followups:
        st.markdown("**🔍 Click to explore:**")
        for i, fq in enumerate(followups):
            if st.button(fq, key=f"fq_{i}_{fq[:20]}"):
                st.session_state.pending_answer = None
                st.session_state.suggested = fq
                st.rerun()

# chat input
if prompt := st.chat_input("Ask about EY careers..."):
    st.session_state.pending_answer = None
    display_answer(prompt)
    st.rerun()