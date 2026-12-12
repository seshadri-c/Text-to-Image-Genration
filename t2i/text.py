"""Sentence encoder: sentence-transformers all-MiniLM-L6-v2 (384-d, L2-normalised output).
The original report only says "BERT ... 384 dimensional embedding"; the exact encoder is not recorded anywhere in the
repo, so this specific model is a documented choice (BERT-base would be 768-d)."""
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


def load_encoder(device="cpu"):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(ENCODER, device=device)


def embed(texts, model=None, device="cpu", bs=256):
    import torch
    model = model or load_encoder(device)
    e = model.encode(list(texts), batch_size=bs, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
    return e.float().cpu()
