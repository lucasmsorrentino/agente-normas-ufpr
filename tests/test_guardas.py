"""Guardas do agente (R5): quando o aviso entra, a não duplicação e o detector de CPF."""

import re

import pytest

from agente.guardas import AVISO, CPF_DETECTOR, com_aviso, precisa_de_aviso

# Texto do aviso, colado aqui à mão como oráculo.
AVISO_RECOMENDADO = (
    "Informação para consulta às normas da UFPR. Não substitui a leitura da norma "
    "publicada nem a análise do pedido pela coordenação ou pelo órgão responsável."
)


@pytest.mark.parametrize(
    "citacao",
    [
        "Resolução",
        "RESOLUÇÃO",
        "resolução",
        "Res.",
        "res.",
        "Instrução Normativa",
        "instrução normativa",
        "Portaria",
        "PORTARIA",
        "Regimento",
        "PPC",
        "ppc",
        "art.",
        "Art.",
        "artigo",
        "ARTIGO",
        "§",
        "§§",
    ],
)
def test_precisa_de_aviso_com_norma(citacao):
    resposta = f"A norma aplicável menciona {citacao} no caso em questão."
    assert precisa_de_aviso(resposta)


@pytest.mark.parametrize(
    "resposta",
    [
        "O prazo para entrar com o pedido é de 15 dias corridos.",
        "O pedido deve ser enviado ATÉ O DIA seguinte.",
        "Só são contados dias úteis entre a entrega e a análise.",
        "A entrega ocorre em 30/11.",
        "A matrícula termina em 20/12/2026.",
        "O calendário foi fechado em março de 2026.",
        "A janela de inscrição termina em dezembro de 2026.",
        "A entrega termina em dezembro 2026.",
    ],
)
def test_precisa_de_aviso_com_prazo(resposta):
    assert precisa_de_aviso(resposta)


@pytest.mark.parametrize(
    "resposta",
    [
        "Olá! Sou o assistente de normas da UFPR. Pergunte sobre o curso.",
        "Não sei responder isso ainda, posso ajudar com outra coisa?",
        "Obrigado pelo contato.",
        "Não me importaria de explicar melhor.",
        "A nota mínima é 10/100 pontos.",
        "Consulte o protocolo 12345/2026.",
        "A entrega termina em dezembro2026.",
    ],
)
def test_nao_precisa_sem_norma_nem_prazo(resposta):
    assert precisa_de_aviso(resposta) is False


def test_com_aviso_acrescenta_quando_precisa():
    resposta = "A Resolução 07/2026 define o prazo de 10 dias úteis."
    esperado = (
        "A Resolução 07/2026 define o prazo de 10 dias úteis.\n\n"
        "Informação para consulta às normas da UFPR. Não substitui a leitura da norma "
        "publicada nem a análise do pedido pela coordenação ou pelo órgão responsável."
    )
    assert com_aviso(resposta) == esperado


@pytest.mark.parametrize(
    "aviso_presente",
    [
        AVISO_RECOMENDADO,
        AVISO_RECOMENDADO.upper(),
        AVISO_RECOMENDADO.replace(" ", "  "),
    ],
)
def test_com_aviso_nao_duplica(aviso_presente):
    resposta = f"A Resolução 12/2026 trata do tema.\n\n{aviso_presente}"
    assert com_aviso(resposta) == resposta


def test_com_aviso_sem_necessidade_devolve_igual():
    resposta = "Olá! Pergunte sobre o curso de Design Gráfico."
    assert com_aviso(resposta) == resposta


def test_com_aviso_idempotente():
    resposta = "A Instrução Normativa 03 muda o procedimento."
    assert com_aviso(com_aviso(resposta)) == com_aviso(resposta)


def test_aviso_e_o_texto_recomendado():
    assert AVISO == AVISO_RECOMENDADO


def test_cpf_detector_pega_formatado():
    resposta = "O estudante de CPF 123.456.789-00 pediu revisão."
    casou = re.search(CPF_DETECTOR, resposta)
    assert casou is not None
    assert casou.group(0) == "123.456.789-00"


def test_cpf_detector_pega_digitos_puros():
    resposta = "O CPF registrado no sistema é 98765432100."
    casou = re.search(CPF_DETECTOR, resposta)
    assert casou is not None
    assert casou.group(0) == "98765432100"


@pytest.mark.parametrize(
    "texto",
    [
        "Resolução 37/1997",
        "telefone 4133610000",
        "protocolo 123456789012",
    ],
)
def test_cpf_detector_nao_pega_numeros_comuns(texto):
    assert re.search(CPF_DETECTOR, texto) is None
