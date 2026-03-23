
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pandas as pd

def chunk_doc(data):
    # On réduit la taille des chunks car on a peut-être des résumés courts
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    all_chunks = []

    # Gestion DataFrame ou Dict
    descriptions = []
    if isinstance(data, pd.DataFrame):
        if 'description' in data.columns:
            descriptions = data['description'].tolist()
    elif isinstance(data, dict) and 'description' in data:
        descriptions = data['description']

    for text in descriptions:
        # On accepte tout texte qui n'est pas vide
        if text and isinstance(text, str) and len(text.strip()) > 10:
            chunks = text_splitter.split_text(text)
            all_chunks.extend(chunks)

    return all_chunks
