
import logging
from typing import AsyncGenerator
import asyncio
from utils.news_fetcher import get_google_news
from utils.scraper import download_latest_news
from utils.chunking import chunk_doc
from utils.embedding import embed_documents
from utils.encode_query import encode_query
from utils.extract_document import extract_documents
from utils.slm_manager import generate_angles

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NewsPipeline:
    def __init__(self, model, tokenizer):
        self.chunks = []
        self.index = None
        self.embed_model = None
        self.model = model
        self.tokenizer = tokenizer

    async def run_pipeline(self, user_request: str) -> AsyncGenerator[str, None]:
        yield "🔍 **Recherche des articles récents...** "
        # On essaie d'être plus large si google news est capricieux (optionnel)
        data = get_google_news(user_request)

        # SÉCURITÉ 1 : A-t-on trouvé des liens ?
        if data is None or data.empty:
            yield "❌ **Aucun lien trouvé sur ce sujet.** Essayez un terme plus général."
            return

        yield "📥 **Téléchargement du contenu...** "
        data = download_latest_news(data)

        yield "🧠 **Vectorisation et analyse...** "
        self.chunks = chunk_doc(data)

        # SÉCURITÉ 2 : A-t-on réussi à extraire du texte ?
        if not self.chunks:
            yield "❌ **Impossible de lire le contenu des articles.** (Protection anti-robot ou articles vides). Essayez un autre sujet."
            return

        # Si on est ici, c'est qu'on a du texte, on peut vectoriser sans planter
        self.index, self.embed_model = embed_documents(self.chunks)

        query_embed = encode_query(query=user_request, embedding_model=self.embed_model)

        # On récupère 5 morceaux
        extracted_context = extract_documents(
            index=self.index, query_embedding=query_embed, all_chunks=self.chunks, k=5
        )

        # SÉCURITÉ 3 : Le contexte est-il vide ?
        if not extracted_context.strip():
             yield "⚠️ **J'ai lu les articles mais je n'ai trouvé aucune info pertinente.**"
             return

        yield "\n\n✨ **Génération des angles avec Llama-3.1 (Fine-Tuné)...** \n\n"

        # Génération
        angles_output = generate_angles(self.model, self.tokenizer, extracted_context)

        # Streaming simulé
        for word in angles_output.split(" "):
            yield word + " "
            await asyncio.sleep(0.02)

    async def run_follow_up(self, user_request: str, task: str = ""):
        yield "Mode conversation non disponible."
