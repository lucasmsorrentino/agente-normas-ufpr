"""Prompt de sistema do agente (R1): as ideias de cada regra, não o texto exato.

A regra da hierarquia dos documentos é a exceção: o texto dela vem dado, e o teste o confere inteiro.
"""

import re

from agente.prompt import PROMPT_SISTEMA


def test_prompt_tem_as_regras():
    """PROMPT_SISTEMA cobre cada regra combinada para o agente."""
    prompt = PROMPT_SISTEMA.casefold()
    # é assistente de normas da UFPR e do curso de Design Gráfico
    assert "norma" in prompt
    assert "ufpr" in prompt
    assert "design gráfico" in prompt
    # responde sempre em português
    assert "português" in prompt
    # usa as ferramentas antes de responder sobre norma
    assert "ferramenta" in prompt
    # cita a norma (título e, quando houver, artigo) de onde tirou cada regra
    assert "título" in prompt
    assert "artigo" in prompt
    # avisa quando a norma é futura ou foi revogada
    assert "futura" in prompt
    assert "revogada" in prompt
    # informa a regra, mas não decide pedidos
    assert "não decid" in prompt
    assert "nunca" in prompt
    assert "deferido" in prompt
    assert "indeferido" in prompt
    # diz quando não achou a resposta
    assert any(
        ideia in prompt
        for ideia in ("não souber", "não encontrar", "não encontrou", "não achei")
    )


def test_prompt_tem_a_regra_da_data_do_caso():
    """Com a data do caso na pergunta, o agente consulta nas duas datas e mostra as duas regras, sem escolher."""
    prompt = " ".join(PROMPT_SISTEMA.split()).casefold()
    # quando a pergunta disser quando o caso aconteceu, consulte com essa data e também sem data
    assert "quando o caso aconteceu" in prompt
    assert "com a data do caso" in prompt
    assert "também sem data" in prompt
    # mostre as duas regras se forem diferentes e diga desde quando vale a nova
    assert "as duas regras" in prompt
    assert "desde quando vale a nova" in prompt
    # sem data no caso, responda pela regra de hoje e, se ela for recente, diga desde quando vale
    assert "regra de hoje" in prompt
    assert "se ela for recente" in prompt
    assert "diga desde quando vale" in prompt
    # nunca diga qual das duas se aplica ao pedido, porque a decisão é da coordenação
    assert "nunca diga qual" in prompt
    assert "a decisão é da coordenação" in prompt


# O fim da regra 8, que não muda, e a regra 9, com o texto da hierarquia dos documentos, copiados à mão.
REGRAS_8_E_9 = (
    "Nunca diga qual das duas regras se aplica ao pedido, porque a decisão é da coordenação. "
    "9. Cada resultado da busca pode trazer a hierarquia do documento, com o nível de 1 (o mais "
    "alto) a 5. Quando duas fontes se contradisserem, responda pela de nível mais alto, que é o "
    "número menor, e avise que a outra diz diferente, citando as duas. No mesmo nível, vale a do "
    "órgão que tem competência no assunto e, no mesmo órgão, a mais nova. Fonte de nível mais "
    "baixo que só completa a mais alta, sem contradizer, continua valendo. No mesmo nível, vale "
    "a mais nova, a menos que uma fonte de nível mais alto a contradiga: nesse caso vale a de "
    "nível mais alto e, no mesmo nível, a mais antiga, que concorda com ela. Exceção à regra do "
    "nível: o regulamento do curso que o PPC traz como anexo (estágio, TCC, atividades "
    "formativas) é a versão de antes do regulamento do Colegiado; no mesmo assunto, vale o "
    "regulamento mais novo do Colegiado sobre o anexo, mesmo o PPC estando num nível mais alto."
)


def test_prompt_tem_a_regra_da_hierarquia_dos_documentos():
    """Quando duas fontes se contradizem, o agente responde pela de nível mais alto na hierarquia dos documentos."""
    prompt = " ".join(PROMPT_SISTEMA.split())

    # A regra 9 vem logo depois da 8, que não muda, e nada vem depois dela.
    assert prompt.endswith(REGRAS_8_E_9)
    # As regras que existem não mudam de número: seguem de 1 a 9, cada uma no começo de uma linha.
    numeros = re.findall(r"(?m)^(\d+)\. ", PROMPT_SISTEMA)
    assert numeros == [str(numero) for numero in range(1, 10)]
