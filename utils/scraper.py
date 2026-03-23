
import requests
from bs4 import BeautifulSoup
import re
import time
import random
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_latest_news(data):
    # Sécurité : Si data est vide, on renvoie vide
    if data is None or (isinstance(data, pd.DataFrame) and data.empty):
        return data

    # Liste pour stocker le contenu final (Full text OU Résumé de secours)
    final_contents = []

    # Headers pour imiter un vrai navigateur
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }

    # On itère sur les lignes du DataFrame
    # GoogleNews renvoie souvent : title, media, date, datetime, desc, link, img
    for index, row in data.iterrows():
        link = row['link']
        title = row.get('title', '')
        # Le résumé fourni par Google (souvent court mais utile)
        fallback_desc = row.get('desc', '')

        # Nettoyage du lien
        try:
            clean_link = re.split("&ved", link)[0]
        except:
            clean_link = link

        article_text = ""

        # TENTATIVE 1 : Téléchargement complet
        try:
            response = requests.get(clean_link, headers=headers, timeout=5, allow_redirects=True)
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, "html.parser")
                paragraphs = soup.find_all("p")
                # On concatène les paragraphes de plus de 30 caractères
                text_list = [p.get_text().strip() for p in paragraphs if len(p.get_text().strip()) > 30]
                article_text = " ".join(text_list)
        except Exception as e:
            # On ignore l'erreur silencieusement pour passer au plan B
            pass

        # TENTATIVE 2 : Vérification et Fallback
        # Si le texte téléchargé est trop court (< 200 caractères), on considère que le scraping a échoué.
        # On utilise alors le titre + le résumé Google comme contenu.
        if len(article_text) < 200:
            logger.warning(f"⚠️ Contenu vide ou bloqué pour : {title[:30]}... -> Utilisation du résumé Google.")
            # On construit un 'mini-article' avec ce qu'on a
            article_text = f"{title}. {fallback_desc}"
        else:
            logger.info(f"✅ Article téléchargé avec succès : {title[:30]}...")

        final_contents.append(article_text)

        # Petite pause respectueuse
        time.sleep(0.5)

    # On écrase la colonne 'description' (ou on la crée) avec nos contenus consolidés
    data['description'] = final_contents
    return data
