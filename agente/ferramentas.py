"""Ferramentas próprias do agente: cada uma consulta a API HTTP pública do GraphRAG e devolve um `dict`.

- `buscar_normas`: a API de busca do GraphRAG das normas da UFPR, pela regra de hoje ou, quando a
  pergunta diz quando o caso aconteceu, pela regra da data do caso (`data`); com a data do caso, a API
  devolve também as normas que valiam naquela data (`regras_da_epoca`), que a ferramenta repassa com o
  texto do trecho cortado em 700 caracteres, e, quando ficou norma de fora, as que ficaram
  (`regras_da_epoca_omitidas`), só com título e identificador; cada trecho sai com `hierarquia`, o
  nível do documento na hierarquia dos documentos, ou `None` quando a base não o tem;
- `normas_pendentes`: a lista, na mesma API, das resoluções publicadas pela SOC que ainda não entraram na base.

Nenhuma levanta exceção: status diferente de 200, tempo esgotado, falha de conexão e resposta
em formato inesperado viram `{"erro": "<mensagem>"}`, com o serviço no texto. Data fora de
`aaaa-mm-dd` ou inexistente (`data` de `buscar_normas`, `desde` de `normas_pendentes`) devolve
`{"erro": "data inválida: use aaaa-mm-dd"}` sem consultar.
"""

import json
from datetime import datetime
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from agente.config import TEMPO_MAX_S, URL_API


def _erro_de_status(status):
    return None, {"erro": f"a API respondeu {status}", "status": status}


class _SemRedirecionamento(HTTPRedirectHandler):
    # devolver None antes de ler o Location faz a urllib levantar HTTPError com o próprio 3xx
    def http_error_302(self, req, fp, code, msg, headers):
        return None

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _consultar(url, servico, dados=None):
    """Faz um pedido HTTP e devolve (corpo, erro); só um dos dois é diferente de None.

    Nenhuma falha do transporte escapa: cada uma vira o dicionário de erro, com o serviço no texto.
    Redirecionamento não é seguido: um 3xx é status diferente de 200 e vira o erro com o status.
    """
    cabecalhos = {"Content-Type": "application/json"} if dados is not None else {}
    try:
        requisicao = Request(url, data=dados, headers=cabecalhos)
    except ValueError:
        return None, {"erro": f"endereço inválido ao consultar {servico}"}
    try:
        with build_opener(_SemRedirecionamento).open(requisicao, timeout=TEMPO_MAX_S) as resposta:
            if resposta.status != 200:
                return _erro_de_status(resposta.status)
            return resposta.read(), None
    except HTTPError as exc:
        return _erro_de_status(exc.code)
    except (TimeoutError, URLError, OSError, HTTPException, ValueError) as exc:
        motivo = exc.reason if isinstance(exc, URLError) else exc
        if isinstance(motivo, TimeoutError):
            return None, {"erro": f"tempo esgotado ao consultar {servico}"}
        return None, {"erro": f"falha de conexão ao consultar {servico}"}


def _data_iso(data) -> str:
    """A data em `aaaa-mm-dd`, sem os espaços das pontas; vazia (ou ausente) vem vazia.

    Levanta `ValueError` fora do formato ou quando o dia não existe no calendário.
    """
    data = str(data or "").strip()
    if not data:
        return ""
    return datetime.strptime(data, "%Y-%m-%d").date().isoformat()


def buscar_normas(pergunta: str, base: str = "ambas", data: str = "") -> dict:
    """Use para buscar trechos de normas da UFPR na base GraphRAG antes de responder sobre qualquer regra.

    `pergunta` é a dúvida em português; `base` é "curso" (normas do curso de Design Gráfico),
    "conselho" (resoluções dos conselhos superiores da UFPR) ou "ambas". Use `data`, em `aaaa-mm-dd`,
    quando a pergunta disser quando o caso aconteceu: a API calcula a vigência nessa data e deixa de
    fora o que já estava revogado nela, e devolve também `regras_da_epoca`, as normas que valiam
    naquela data, cada uma com as datas em que começou e acabou, quem a substituiu, as cláusulas, o
    link e até 2 trechos; quando valiam mais de três, são as três mais próximas da pergunta, e vêm
    também `regras_da_epoca_omitidas`, até 10 das que ficaram de fora, só com título e identificador.
    Sem `data`, vale a regra de hoje. Devolve até 5 trechos, cada um com
    título da norma, página, link e vigência, e `data_da_consulta`, a data que a API usou. O estado
    de vigência de cada trecho é o da data consultada: uma norma "futura" numa data passada pode já
    valer hoje. Qual das regras se aplica ao caso é decisão da coordenação: mostre a regra de hoje e
    a da data, sem escolher. Cada trecho traz `hierarquia`, com o `nivel` do documento na hierarquia
    dos documentos, de 1 a 5, e o `nome` do nível: o nível 1 é o mais alto, e, entre fontes que se
    contradizem, vale a de nível menor. No mesmo nível, vale a mais nova, a menos que uma fonte
    de nível mais alto a contradiga. Exceção à regra do nível: o regulamento do curso que o PPC
    traz como anexo (estágio, TCC, atividades formativas) é a versão de antes do regulamento do
    Colegiado; no mesmo assunto, vale o regulamento mais novo do Colegiado sobre o anexo do PPC,
    mesmo o PPC estando num nível mais alto. Sem o nível na base, `hierarquia` é None.
    """
    try:
        data = _data_iso(data)
    except ValueError:
        return {"erro": "data inválida: use aaaa-mm-dd"}
    consulta = {"pergunta": pergunta, "base": base, "k": 5, **({"data": data} if data else {})}
    dados = json.dumps(consulta).encode("utf-8")
    corpo, erro = _consultar(URL_API + "/buscar", "GraphRAG", dados)
    if erro:
        return erro
    try:
        resposta = json.loads(corpo)
        # O resultado da API traz o texto na chave `texto`; na saída ele se chama `trecho`.
        resultados = [{"titulo": item.get("titulo"), "documento_id": item.get("documento_id"),
                       "pagina": item.get("pagina"), "trecho": item["texto"][:700],
                       "url": item.get("url"), "vigencia": item.get("vigencia"),
                       "hierarquia": item.get("hierarquia")}
                      for item in resposta["resultados"]]
        saida = {"resultados": resultados, "data_da_consulta": resposta.get("data")}
        if resposta.get("regras_da_epoca") is not None:
            # A regra da época vem como a API devolveu; só o texto do trecho é cortado, como o dos resultados.
            saida["regras_da_epoca"] = [
                {**regra, "trechos": [{**trecho, "texto": trecho["texto"][:700]} for trecho in regra["trechos"]]}
                for regra in resposta["regras_da_epoca"]
            ]
        if resposta.get("regras_da_epoca_omitidas") is not None:
            # As que ficaram de fora vêm como a API devolveu: só título e identificador, sem texto a cortar.
            saida["regras_da_epoca_omitidas"] = resposta["regras_da_epoca_omitidas"]
        return saida
    except (ValueError, UnicodeDecodeError, KeyError, TypeError, AttributeError):
        return {"erro": "resposta inválida da API GraphRAG"}


CONSELHOS = ("CEPE", "COUN", "COPLAD", "CONCUR")


def normas_pendentes(conselho: str = "", desde: str = "") -> dict:
    """Use para saber quais resoluções e instruções normativas já foram publicadas pela SOC mas ainda não entraram na base GraphRAG, por exemplo quando a busca não achar uma norma recente ou a pessoa perguntar o que saiu de novo.

    `conselho` é "CEPE", "COUN", "COPLAD" ou "CONCUR" (vazio traz todos); `desde` é a data de publicação
    mínima, em `aaaa-mm-dd` (vazio: todas as pendentes). Devolve, das mais novas para as mais antigas, até
    10 normas com conselho, tipo, número, ano, título, data de publicação, ementa e link do PDF, além do
    total, da data de publicação mais recente que a base já tem (`base_atualizada_ate`) e de quando a lista
    foi conferida na SOC. O conteúdo dessas normas ainda não está na base: responda só
    com a ementa e indique o PDF.
    """
    conselho = str(conselho or "").strip().upper()
    if conselho == "CEP":
        conselho = "CEPE"
    if conselho and conselho not in CONSELHOS:
        return {"erro": "conselho inválido: use " + ", ".join(CONSELHOS) + " ou deixe vazio"}
    try:
        desde = _data_iso(desde)
    except ValueError:
        return {"erro": "data inválida: use aaaa-mm-dd"}
    parametros = {"limite": 10, **({"desde": desde} if desde else {}), **({"conselho": conselho} if conselho else {})}
    corpo, erro = _consultar(f"{URL_API}/pendentes?{urlencode(parametros)}", "GraphRAG")
    if erro:
        return erro
    try:
        resposta = json.loads(corpo)
        campos = ("conselho", "tipo_norma", "numero", "ano", "titulo", "data_publicacao", "ementa", "link_pdf")
        resumo = {"lista_gerada_em": resposta["gerado_em"], "base_atualizada_ate": resposta.get("base_atualizada_ate"),
                  "total": resposta["total"],
                  "pendentes": [{campo: item.get(campo) for campo in campos} for item in resposta["pendentes"]]}
        if resposta.get("aviso"):
            resumo["aviso"] = resposta["aviso"]
        return resumo
    except (ValueError, UnicodeDecodeError, KeyError, TypeError, AttributeError):
        return {"erro": "resposta inválida da API GraphRAG"}
