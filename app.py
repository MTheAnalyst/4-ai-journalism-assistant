
import streamlit as st
import asyncio
from inference_pipeline import NewsPipeline
from utils.slm_manager import load_fine_tuned_model

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="News Angles AI • Assistant Rédaction",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CSS PREMIUM ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp {
        background-color: #0e1117;
        background-image: radial-gradient(circle at 50% 0%, #1c2336 0%, #0e1117 80%);
        color: #e0e0e0;
    }
    .hero-container {
        display: flex; flex-direction: column; align-items: center; justify-content: center;
        text-align: center; padding: 5rem 1rem 3rem; margin-bottom: 2rem; width: 100%;
    }
    .hero-title {
        font-size: 4.5rem; font-weight: 800; margin: 0 0 1rem 0; line-height: 1.1;
        background: linear-gradient(120deg, #3b82f6, #06b6d4, #8b5cf6);
        background-size: 200% auto; -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        animation: gradient 5s ease infinite;
    }
    .hero-subtitle { font-size: 1.4rem; color: #94a3b8; font-weight: 400; width: 100%; max-width: 900px; }
    .stTextInput > div > div > input {
        background-color: rgba(255, 255, 255, 0.03); color: white; border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px; padding: 1.5rem; font-size: 1.2rem; text-align: center;
    }
    .stButton > button {
        width: 100%; background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%); color: white;
        border: none; padding: 1rem 2rem; font-size: 1.2rem; font-weight: 700; border-radius: 16px; margin-top: 1rem;
    }
    .report-card {
        background: rgba(15, 23, 42, 0.6); backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08); border-top: 1px solid rgba(255, 255, 255, 0.15);
        padding: 3rem; border-radius: 24px; color: #e2e8f0; font-size: 1.1rem; line-height: 1.8;
        position: relative; overflow: hidden; margin-top: 4rem;
    }
    .report-card::before {
        content: ''; position: absolute; top: 0; left: 0; width: 6px; height: 100%;
        background: linear-gradient(to bottom, #3b82f6, #06b6d4);
    }
    .report-card strong { color: #38bdf8; font-weight: 800; font-size: 1.3rem; display: block; margin-top: 1.5rem; }
    
    /* Animation du curseur */
    @keyframes blink { 50% { opacity: 0; } }
    .cursor { display: inline-block; width: 10px; height: 1.2em; background-color: #3b82f6; animation: blink 1s step-end infinite; vertical-align: middle; margin-left: 5px; }
    
    #MainMenu, header, footer {visibility: hidden;}
    @keyframes gradient { 0% {background-position: 0% 50%;} 50% {background-position: 100% 50%;} 100% {background-position: 0% 50%;} }
</style>
""", unsafe_allow_html=True)

def initialize():
    with st.spinner("⚡ Initialisation du moteur Neural (V2)..."):
        model, tokenizer = load_fine_tuned_model()
    
    if 'pipeline' not in st.session_state:
        st.session_state.pipeline = NewsPipeline(model, tokenizer)

def main():
    st.markdown("""
        <div class="hero-container">
            <h1 class="hero-title">News Angles AI</h1>
            <p class="hero-subtitle">Transformez l'actualité brute en opportunités éditoriales.<br>Propulsé par Llama 3.1 & RAG.</p>
        </div>
    """, unsafe_allow_html=True)
    
    initialize()

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        topic = st.text_input("", placeholder="Sujet (ex: Intelligence Artificielle, CAN 2025...)", label_visibility="collapsed")
        st.write("")
        
        if st.button("Générer les Angles ✨"):
            if topic:
                result_container = st.container()
                with result_container:
                    # Ouverture de la carte
                    st.markdown('<div class="report-container"><div class="report-card">', unsafe_allow_html=True)
                    placeholder = st.empty()
                    
                    # Lancement du process avec indicateurs de fin
                    asyncio.run(run_async(topic, placeholder))
                    
                    # Fermeture de la carte
                    st.markdown('</div></div>', unsafe_allow_html=True)
                    
                    # Indicateur final explicite sous la carte
                    st.success("✅ Génération terminée avec succès !")
                    st.toast("Analyse terminée !", icon="🎉")
                    
            else:
                st.warning("⚠️ Veuillez entrer un sujet.")

async def run_async(topic, placeholder):
    full_text = ""
    # Spinner pendant le travail
    with st.spinner("🔍 Recherche des faits et génération des angles..."):
        async for chunk in st.session_state.pipeline.run_pipeline(topic):
            full_text += chunk
            # On ajoute un "Curseur" artificiel à la fin du texte pour montrer que ça écrit
            placeholder.markdown(full_text + " **▌**")
            
    # Une fois la boucle finie, on réécrit le texte SANS le curseur
    placeholder.markdown(full_text)

if __name__ == "__main__":
    main()
