# 📰 News Angles AI (Angle Engine)

## 📌 Description

**News Angles AI** est un assistant journalistique intelligent conçu pour aider les journalistes à générer rapidement des **angles éditoriaux pertinents** à partir d’articles d’actualité.

Le projet combine :

- 🧠 **SLM fine-tuné (Llama 3.1 8B avec QLoRA)**
- 🔎 **RAG (Retrieval-Augmented Generation)**
- ⚡ **Pipeline temps réel de récupération et analyse d’actualités**

🎯 Objectif : éliminer le syndrome de la page blanche en proposant des angles prêts à être exploités.

---

## 🧠 Architecture du système

![Architecture](./architecture_rag_pipeline.png)


---

## 🖥️ Interface

Interface Streamlit moderne permettant :
- saisie d’un sujet
- génération automatique d’angles
- affichage en streaming

![Interface](./interface_app.png)



---

## 🔄 Pipeline RAG

1. 🔍 Recherche d’articles récents (Google News)
2. 📥 Scraping du contenu
3. ✂️ Découpage en chunks
4. 🔢 Embedding (Sentence Transformers)
5. 🧠 Indexation (FAISS)
6. 🎯 Recherche de contexte pertinent
7. ✨ Génération d’angles avec Llama 3.1 fine-tuné

---

## 📁 Structure du projet

```
/utils
    news_fetcher.py
    scraper.py
    chunking.py
    embedding.py
    encode_query.py
    extract_document.py
    slm_manager.py

inference_pipeline.py
app.py
README.md
```

---

## ⚙️ Technologies utilisées

- 🐍 Python
- 🤖 Transformers (Llama 3.1)
- 🔗 PEFT (QLoRA)
- 🔍 FAISS (vector search)
- 🧠 Sentence Transformers
- 🌐 Streamlit
- 📰 GoogleNews API
- 🧾 BeautifulSoup (scraping)

---

## 🚀 Installation

```bash
git clone https://github.com/MTheAnalyst/4-ai-journalism-assistant.git
cd 4-ai-journalism-assistant
```



---

## ▶️ Exécution

```bash
streamlit run app.py
```

---

## ✨ Fonctionnalités

- Génération d’angles journalistiques variés
- Pipeline RAG complet
- Modèle fine-tuné spécialisé
- Interface moderne avec streaming
- Nettoyage automatique des outputs

---

## ⚠️ Limites

- Dépendance au scraping (sites protégés)
- Pas de mémoire conversationnelle
- Latence liée au modèle

---

## 🔮 Perspectives

- Ajout conversation multi-turn
- Fine-tuning plus avancé
- Support multilingue
- Déploiement cloud

---

## 👨‍🎓 Auteur

**Elmahdi MAHROUK**  
Master Science des Données et Analytique

---

## 📜 Licence

Projet académique
