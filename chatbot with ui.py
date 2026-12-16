import streamlit as st
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

st.set_page_config(page_title="TinyLlama Chat", page_icon="🦙", layout="centered")

# ---------- Styling and graphics ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=DM+Sans:wght@400;500&display=swap');

    :root {
        --sky: #E6F0F7;
        --ink: #14304A;
        --ridge: #2F5D7C;
        --snow: #FFFFFF;
        --sun: #F2B33D;
    }

    .stApp { background: var(--sky); }
    html, body, [class*="css"], .stMarkdown, p { font-family: 'DM Sans', sans-serif; color: var(--ink); }

    header[data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }

    .banner {
        background: linear-gradient(180deg, #BFD9EA 0%, #E6F0F7 100%);
        border-radius: 20px;
        overflow: hidden;
        margin-bottom: 1.25rem;
        position: relative;
    }
    .banner svg { display: block; width: 100%; height: auto; }
    .banner-text { position: absolute; left: 28px; top: 26px; }
    .banner-text h1 {
        font-family: 'Bricolage Grotesque', sans-serif;
        font-weight: 800;
        font-size: 2.1rem;
        line-height: 1.1;
        margin: 0;
        padding: 0;
        color: var(--ink);
    }
    .banner-text p { margin: 6px 0 0; font-size: 1rem; color: var(--ridge); }

    [data-testid="stChatMessage"] {
        background: var(--snow);
        border-radius: 16px;
        padding: 14px 16px;
        box-shadow: 0 1px 0 rgba(20, 48, 74, 0.08);
    }
    [data-testid="stChatMessage"] p { color: var(--ink); }

    [data-testid="stChatInput"] textarea { font-family: 'DM Sans', sans-serif; }
    </style>

    <div class="banner">
        <svg viewBox="0 0 800 200" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
            <circle cx="660" cy="62" r="26" fill="#F2B33D"/>
            <path d="M0 200 L0 140 L110 70 L190 130 L290 40 L420 150 L520 90 L640 160 L740 100 L800 140 L800 200 Z" fill="#7FA6C2"/>
            <path d="M0 200 L0 165 L90 120 L180 168 L300 105 L410 170 L540 125 L660 175 L800 130 L800 200 Z" fill="#2F5D7C"/>
            <path d="M290 40 L262 74 L290 68 L312 78 Z" fill="#FFFFFF"/>
            <path d="M110 70 L90 94 L110 90 L128 98 Z" fill="#FFFFFF"/>
        </svg>
        <div class="banner-text">
            <h1>TinyLlama Chat</h1>
            <p>Ask me anything.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------- Model (loaded once, same setup as before) ----------
@st.cache_resource(show_spinner="Loading TinyLlama, this can take a minute the first time...")
def load_model():
    llm = HuggingFacePipeline.from_model_id(
        model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        task="text-generation",
        pipeline_kwargs={"max_new_tokens": 400, "temperature": 0.7 , "return_full_text": False},
    )
    return ChatHuggingFace(llm=llm)


model = load_model()

# ---------- Chat ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    avatar = "🦙" if msg["role"] == "assistant" else "🙂"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

prompt = st.chat_input("Type your message...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🙂"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🦙"):
        with st.spinner("Thinking..."):
            response = model.invoke(prompt)
        reply = response.content.replace("</s>", "").strip()
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})