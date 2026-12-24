"""Memória do agente (R4): o nome de abertura vira o thread_id da conversa."""

import pytest

from agente.memoria import thread_id_do_nome


@pytest.mark.parametrize(
    "nome, esperado",
    [
        ("Lucas", "lucas"),
        ("Ana Beatriz da Silva", "ana-beatriz-da-silva"),
        ("José", "jose"),
        ("Ãngela", "angela"),
        ("Marina Müller", "marina-muller"),
        ("  João Pereira ", "joao-pereira"),
        ("Ana  Clara", "ana-clara"),
        ("Jean d'Arc Ferreira", "jean-darc-ferreira"),
        ("Turma 2026", "turma-2026"),
    ],
)
def test_thread_id_sem_acento_e_minusculo(nome, esperado):
    assert thread_id_do_nome(nome) == esperado


@pytest.mark.parametrize("nome", ["", "   ", "---", "!!!"])
def test_nome_vazio_levanta(nome):
    with pytest.raises(ValueError):
        thread_id_do_nome(nome)
