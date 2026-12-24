"""Memória do agente (R4): o nome de abertura vira o thread_id da conversa."""

import re
import unicodedata


def thread_id_do_nome(nome: str) -> str:
    """Gera o thread_id a partir do nome: sem acento, minúsculo, espaços viram «-».

    Sobra apenas `[a-z0-9-]`, com um hífen por espaço e sem hífen nas pontas.
    Nome vazio (ou só espaços) levanta `ValueError`.
    """
    if not isinstance(nome, str) or not nome.strip():
        raise ValueError("nome vazio")
    decomposto = unicodedata.normalize("NFD", nome.strip().casefold())
    sem_acento = "".join(c for c in decomposto if not unicodedata.combining(c))
    com_hifen = re.sub(r"\s+", "-", sem_acento)
    limpo = re.sub(r"[^a-z0-9-]", "", com_hifen)
    limpo = re.sub(r"-{2,}", "-", limpo).strip("-")
    if not limpo:
        raise ValueError("nome vazio")
    return limpo
