"""Guardas do agente (R5): detector de CPF, aviso de consulta e quando o aviso entra."""

import re
import unicodedata

# A expressão regular de CPF que o PIIMiddleware recebe: casa o CPF
# pontuado (NNN.NNN.NNN-NN) e o CPF só com dígitos (11 números entre fronteiras).
CPF_DETECTOR = r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b|\b\d{11}\b"

# O texto do aviso acrescentado às respostas que citam norma ou prazo.
AVISO = (
    "Informação para consulta às normas da UFPR. Não substitui a leitura da norma "
    "publicada nem a análise do pedido pela coordenação ou pelo órgão responsável."
)

_MESES = (
    "janeiro|fevereiro|marco|abril|maio|junho|"
    "julho|agosto|setembro|outubro|novembro|dezembro"
)
_NORMA = re.compile(
    r"resolucao|\bres\.|instrucao normativa|\bportarias?\b|regimento|\bppc\b|\bart\.|\bartigo\b|§"
)
_PRAZO = re.compile(
    rf"prazo|ate o dia|dias uteis|(?<!\d)\d{{2}}/\d{{2}}(?:/\d{{4}})?(?!\d)|\b({_MESES})\s+(?:de\s+)?\d{{4}}\b"
)


def _sem_acento(texto: str) -> str:
    """Leva o texto para a forma decomposta e joga fora as marcas que sobraram."""
    decomposto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in decomposto if not unicodedata.combining(c))


def precisa_de_aviso(texto: str) -> bool:
    """Diz se a resposta cita norma ou prazo e, por isso, leva o aviso.

    Gatilhos de norma: «Resolução», «Res.», «Instrução Normativa», «Portaria»,
    «Regimento», «PPC», «art.», «artigo», «§». Gatilhos de prazo: «prazo»,
    «até o dia», «dias úteis», uma data dd/mm ou dd/mm/aaaa e um mês por extenso
    seguido de ano. A conferência não diferencia caixa, e o texto é comparado sem
    acento, então «RESOLUÇÃO» e «resolucao» contam igual.
    """
    plano = _sem_acento(texto).casefold()
    return bool(_NORMA.search(plano) or _PRAZO.search(plano))


def com_aviso(texto: str) -> str:
    """Acrescenta o AVISO ao fim, sem duplicar.

    Acrescenta uma linha em branco e o `AVISO` apenas quando `precisa_de_aviso` diz
    que sim e quando o aviso ainda não está na resposta, conferido sem caixa, sem
    acento e sem espaços. Por isso, aplicar duas vezes dá o mesmo texto que
    aplicar uma.
    """
    if not precisa_de_aviso(texto):
        return texto
    if _ja_tem_aviso(texto):
        return texto
    return f"{texto}\n\n{AVISO}"


def _ja_tem_aviso(texto: str) -> bool:
    """Confere se o AVISO já está na resposta, sem caixa, acento e espaços."""
    aviso = re.sub(r"\s+", "", _sem_acento(AVISO)).casefold()
    plano = re.sub(r"\s+", "", _sem_acento(texto)).casefold()
    return aviso in plano
