"""Montagem do agente com LangChain.

O modelo é a fronteira: entra um dublê do LangChain com falas escritas à mão. A
memória é um `AsyncSqliteSaver` de verdade, num arquivo em `tmp_path`. O
servidor MCP, o Ollama, a API GraphRAG também são fronteira: o MCP entra como ferramenta dublê
ou como servidor dublê falado por HTTP sem abrir porta; o Ollama e a API
GraphRAG, como servidores dublês em 127.0.0.1. As ferramentas próprias rodam de
verdade contra esses dublês. Nenhum teste sai da máquina nem chama o Ollama de
verdade.
"""

import asyncio
import json
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import langchain_mcp_adapters.sessions
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from agente import ferramentas, montar
from agente.montar import conversar, criar_agente

# O texto do aviso, copiado à mão.
AVISO_ESPERADO = (
    "Informação para consulta às normas da UFPR. Não substitui a leitura da norma "
    "publicada nem a análise do pedido pela coordenação ou pelo órgão responsável."
)


class ModeloDuble(GenericFakeChatModel):
    """Modelo dublê: devolve as falas escritas à mão e anota as ferramentas que recebe."""

    ferramentas_recebidas: list = []

    def bind_tools(self, tools, **kwargs):
        self.ferramentas_recebidas = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self


class ModeloEco(BaseChatModel):
    """Modelo dublê que responde com as falas do usuário que recebeu, juntas por « | »."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        falas = [m.content for m in messages if isinstance(m, HumanMessage)]
        resposta = AIMessage(content=" | ".join(falas))
        return ChatResult(generations=[ChatGeneration(message=resposta)])

    @property
    def _llm_type(self):
        return "eco"

    def bind_tools(self, tools, **kwargs):
        return self


class ModeloQueConsulta(BaseChatModel):
    """Modelo dublê que chama `consultar_grafo` e depois repete o que a ferramenta devolveu."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        ultima = messages[-1]
        if isinstance(ultima, ToolMessage):
            resposta = AIMessage(content=ultima.text)
        else:
            chamada = {"name": "consultar_grafo", "args": {"pergunta": ultima.content}, "id": "c1"}
            resposta = AIMessage(content="", tool_calls=[chamada])
        return ChatResult(generations=[ChatGeneration(message=resposta)])

    @property
    def _llm_type(self):
        return "consulta"

    def bind_tools(self, tools, **kwargs):
        return self


def modelo(*falas):
    """Modelo dublê que devolve, em ordem, as falas dadas (texto ou AIMessage)."""
    mensagens = [f if isinstance(f, AIMessage) else AIMessage(content=f) for f in falas]
    return ModeloDuble(messages=iter(mensagens))


@tool
def consultar_grafo(pergunta: str) -> str:
    """Dublê de uma ferramenta do servidor MCP."""
    return "Requerimento de Ana, CPF 987.654.321-00, sobre a Resolução 37/97-CEPE."


def falar(caminho_db, thread_id, fala, llm, ferramentas_mcp=()):
    """Abre a memória no arquivo, monta o agente e manda uma fala; devolve o estado final."""

    async def rodar():
        async with AsyncSqliteSaver.from_conn_string(str(caminho_db)) as memoria:
            agente = criar_agente(llm, list(ferramentas_mcp), memoria)
            return await agente.ainvoke(
                {"messages": [{"role": "user", "content": fala}]},
                {"configurable": {"thread_id": thread_id}},
            )

    return asyncio.run(rodar())


class Terminal:
    """Dublê de `input` e `print`: entrega as falas em ordem e guarda o que sai."""

    def __init__(self, falas):
        self.falas = list(falas)
        self.perguntas = []
        self.saidas = []

    def entrada(self, pergunta=""):
        self.perguntas.append(pergunta)
        if not self.falas:
            raise AssertionError("a conversa pediu mais entrada do que havia")
        return self.falas.pop(0)

    def saida(self, *partes):
        self.saidas.append(" ".join(str(p) for p in partes))


def rodar_conversa(caminho_db, falas, llm):
    terminal = Terminal(falas)
    asyncio.run(
        conversar(
            entrada=terminal.entrada,
            saida=terminal.saida,
            caminho_db=str(caminho_db),
            llm=llm,
            ferramentas_mcp=[],
        )
    )
    return terminal


# Memória por nome, no mesmo arquivo SQLite.


def test_lembra_a_conversa_com_o_mesmo_nome(tmp_path):
    banco = tmp_path / "conversas.db"
    rodar_conversa(banco, ["Lucas", "Meu curso é Design Gráfico.", "sair"], ModeloEco())

    terminal = rodar_conversa(banco, ["lucas", "Qual é o meu curso?", "sair"], ModeloEco())

    assert "Meu curso é Design Gráfico. | Qual é o meu curso?" in terminal.saidas


def test_nao_lembra_com_outro_nome(tmp_path):
    banco = tmp_path / "conversas.db"
    rodar_conversa(banco, ["Lucas", "Meu curso é Design Gráfico.", "sair"], ModeloEco())

    terminal = rodar_conversa(banco, ["Ana", "Qual é o meu curso?", "sair"], ModeloEco())

    assert "Qual é o meu curso?" in terminal.saidas
    assert not any("Design Gráfico" in s for s in terminal.saidas)


# CPF na fala do modelo sai trocado pela marca do redact.


@pytest.mark.parametrize("cpf", ["123.456.789-09", "12345678909"])
def test_cpf_redigido_na_saida(tmp_path, cpf):
    llm = modelo(f"O CPF {cpf} consta no requerimento.")

    estado = falar(tmp_path / "conversas.db", "lucas", "De quem é o requerimento?", llm)

    assert estado["messages"][-1].content == "O CPF [REDACTED_CPF] consta no requerimento."


# Um CPF sintético partido entre dois blocos de texto, com e sem citação de norma (e,
# portanto, com e sem o aviso). O esperado é o texto redigido, escrito à mão.
CPF_PARTIDO_ENTRE_BLOCOS = [
    pytest.param(
        ["O CPF 111.222.", "333-00 consta no pedido."],
        "O CPF [REDACTED_CPF] consta no pedido.",
        id="sem-aviso",
    ),
    pytest.param(
        ["O CPF 111.222.", "333-00 consta no pedido da Resolução 37/97-CEPE."],
        "O CPF [REDACTED_CPF] consta no pedido da Resolução 37/97-CEPE.\n\n" + AVISO_ESPERADO,
        id="com-aviso",
    ),
]


def em_blocos(*textos):
    return AIMessage(content=[{"type": "text", "text": t} for t in textos])


@pytest.mark.parametrize(("blocos", "esperado"), CPF_PARTIDO_ENTRE_BLOCOS)
def test_cpf_partido_entre_blocos_redigido_na_fala_do_modelo(tmp_path, blocos, esperado):
    estado = falar(tmp_path / "conversas.db", "lucas", "De quem é o pedido?", modelo(em_blocos(*blocos)))

    falas_do_modelo = [m for m in estado["messages"] if isinstance(m, AIMessage)]
    assert len(falas_do_modelo) == 1
    assert falas_do_modelo[0].text == esperado


@pytest.mark.parametrize(("blocos", "esperado"), CPF_PARTIDO_ENTRE_BLOCOS)
def test_conversar_mostra_redigido_o_cpf_partido_entre_blocos(tmp_path, blocos, esperado):
    terminal = rodar_conversa(
        tmp_path / "conversas.db", ["Lucas", "De quem é o pedido?", "sair"], modelo(em_blocos(*blocos))
    )

    assert terminal.saidas == [esperado]


def test_cpf_so_e_trocado_na_fala_do_modelo(tmp_path):
    chamada = AIMessage(
        content="",
        tool_calls=[{"name": "consultar_grafo", "args": {"pergunta": "requerimento"}, "id": "c1"}],
    )
    llm = modelo(chamada, "Achei o requerimento.")

    estado = falar(
        tmp_path / "conversas.db",
        "lucas",
        "Meu CPF é 123.456.789-09, achou meu requerimento?",
        llm,
        ferramentas_mcp=[consultar_grafo],
    )

    pergunta = next(m for m in estado["messages"] if isinstance(m, HumanMessage))
    resultado = next(m for m in estado["messages"] if isinstance(m, ToolMessage))
    assert pergunta.content == "Meu CPF é 123.456.789-09, achou meu requerimento?"
    assert "CPF 987.654.321-00" in resultado.content
    assert estado["messages"][-1].content == "Achei o requerimento."


# Ferramentas: as duas próprias e as do MCP chegam ao modelo.


def test_modelo_recebe_as_ferramentas_proprias_e_as_do_mcp(tmp_path):
    llm = modelo("Olá! Em que posso ajudar?")

    falar(tmp_path / "conversas.db", "lucas", "Oi", llm, ferramentas_mcp=[consultar_grafo])

    assert set(llm.ferramentas_recebidas) == {"buscar_normas", "normas_pendentes", "consultar_grafo"}


class ModeloQueUsaAsProprias(BaseChatModel):
    """Modelo dublê que pede as duas ferramentas próprias, cada uma pelo nome, e depois encerra."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if isinstance(messages[-1], ToolMessage):
            resposta = AIMessage(content="Consultei as duas.")
        else:
            chamadas = [
                {"name": "normas_pendentes", "args": {"conselho": "CEPE", "desde": "2026-12-01"}, "id": "pendentes"},
                {"name": "buscar_normas", "args": {"pergunta": "Qual é o prazo do trancamento?"}, "id": "api"},
            ]
            resposta = AIMessage(content="", tool_calls=chamadas)
        return ChatResult(generations=[ChatGeneration(message=resposta)])

    @property
    def _llm_type(self):
        return "usa-as-proprias"

    def bind_tools(self, tools, **kwargs):
        return self


# A API GraphRAG dublê responde à lista de pendentes e à busca, cada uma no próprio caminho.
PENDENTES = {"gerado_em": "2026-12-12T07:30:00+00:00", "total": 1, "pendentes": [{
    "conselho": "CEPE", "tipo_norma": "resolucao", "numero": "55", "ano": 2026, "titulo": "Resolução nº 55/26-CEPE",
    "data_publicacao": "2026-12-11", "ementa": "Aprova a criação de curso.", "link_pdf": "https://soc.ufpr.br/55.pdf"}]}
RESPOSTA_DA_API = {
    "resultados": [
        {
            "titulo": "Resolução 37/97-CEPE",
            "documento_id": "res-37-97",
            "pagina": 4,
            "texto": "O trancamento pode ser pedido até a metade do período.",
            "url": "https://soc.ufpr.br/res-37-97.pdf",
            "vigencia": "vigente",
        }
    ]
}


RESPOSTA_COM_REGRA_DA_EPOCA = {
    "resultados": RESPOSTA_DA_API["resultados"], "data": "2015-06-01",
    "regras_da_epoca": [{
        "titulo": "Resolução 37/97-CEPE", "chave": "resolucao 37 1997 CEPE", "inicio": "1998-01-01", "fim": "2027-01-01",
        "substituida_por": {"titulo": "Resolução 20/26-CEPE", "documento_id": "res-20-26"},
        "clausula": "Fica revogada a Resolução 37/97-CEPE.",
        "clausula_de_vigencia": "Esta Resolução entra em vigor em 1º de janeiro de 2027.",
        "url": "https://soc.ufpr.br/res-37-97.pdf", "aviso": None,
        "trechos": [{"texto": "b" * 701, "pagina": 3, "artigo": "Art. 5º"}],
    }],
}
# Cada pergunta da busca tem a sua resposta.
RESPOSTAS_DA_BUSCA = {
    "Qual é o prazo do trancamento?": RESPOSTA_DA_API,
    "Qual era a regra do trancamento em 2015?": RESPOSTA_COM_REGRA_DA_EPOCA,
}


class ApiDuble(BaseHTTPRequestHandler):
    """API GraphRAG dublê em GET /api/pendentes e POST /api/buscar; o resto recebe 404."""

    def do_GET(self):
        if self.path == "/api/pendentes?limite=10&desde=2026-12-01&conselho=CEPE":
            self._responder(200, "application/json", json.dumps(PENDENTES).encode())
        else:
            self._responder(404, "text/plain", b"")

    def do_POST(self):
        pedido = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        resposta = RESPOSTAS_DA_BUSCA.get(pedido.get("pergunta"))
        if self.path == "/api/buscar" and resposta is not None:
            self._responder(200, "application/json", json.dumps(resposta).encode())
        else:
            self._responder(404, "text/plain", b"")

    def _responder(self, status, tipo, dados):
        self.send_response(status)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(dados)))
        self.end_headers()
        self.wfile.write(dados)

    def log_message(self, *args):
        pass


@pytest.fixture
def api_duble(monkeypatch):
    """Sobe a API GraphRAG dublê numa porta livre e aponta as ferramentas para elas."""
    servidor = ServidorSemConsultaDeNome(("127.0.0.1", 0), ApiDuble)
    linha = threading.Thread(target=servidor.serve_forever, daemon=True)
    linha.start()
    endereco = f"http://127.0.0.1:{servidor.server_port}"
    monkeypatch.setattr(ferramentas, "URL_API", endereco + "/api")
    yield
    servidor.shutdown()
    servidor.server_close()
    linha.join()


def test_cada_ferramenta_propria_responde_pelo_proprio_nome(tmp_path, api_duble):
    estado = falar(tmp_path / "conversas.db", "lucas", "E o trancamento?", ModeloQueUsaAsProprias())

    resultados = {m.tool_call_id: (m.name, json.loads(m.content)) for m in estado["messages"] if isinstance(m, ToolMessage)}
    assert resultados["pendentes"] == ("normas_pendentes", {
        "lista_gerada_em": PENDENTES["gerado_em"], "base_atualizada_ate": None, "total": 1,
        "pendentes": PENDENTES["pendentes"]})
    assert resultados["api"] == (
        "buscar_normas",
        {
            "resultados": [
                {
                    "titulo": "Resolução 37/97-CEPE",
                    "documento_id": "res-37-97",
                    "pagina": 4,
                    "trecho": "O trancamento pode ser pedido até a metade do período.",
                    "url": "https://soc.ufpr.br/res-37-97.pdf",
                    "vigencia": "vigente",
                    "hierarquia": None,  # a API dublê não manda o nível do documento
                }
            ],
            "data_da_consulta": None,  # a API dublê não devolve `data`
        },
    )


class ModeloQuePerguntaComAData(BaseChatModel):
    """Modelo dublê que pede `buscar_normas` com a data do caso e depois encerra."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if isinstance(messages[-1], ToolMessage):
            resposta = AIMessage(content="Consultei com a data do caso.")
        else:
            chamadas = [
                {"name": "buscar_normas",
                 "args": {"pergunta": "Qual era a regra do trancamento em 2015?", "data": "2015-06-01"}, "id": "api"},
            ]
            resposta = AIMessage(content="", tool_calls=chamadas)
        return ChatResult(generations=[ChatGeneration(message=resposta)])

    @property
    def _llm_type(self):
        return "pergunta-com-a-data"

    def bind_tools(self, tools, **kwargs):
        return self


def test_a_regra_da_epoca_da_ferramenta_chega_ao_modelo_com_o_trecho_cortado(tmp_path, api_duble):
    estado = falar(tmp_path / "conversas.db", "lucas", "E o trancamento em 2015?", ModeloQuePerguntaComAData())

    ferramenta = next(m for m in estado["messages"] if isinstance(m, ToolMessage))
    assert ferramenta.name == "buscar_normas"
    assert json.loads(ferramenta.content).get("regras_da_epoca") == [{
        **RESPOSTA_COM_REGRA_DA_EPOCA["regras_da_epoca"][0],
        "trechos": [{"texto": "b" * 700, "pagina": 3, "artigo": "Art. 5º"}],
    }]
    assert estado["messages"][-1].content == "Consultei com a data do caso."


# Aviso aplicado pelo @after_model à fala do modelo.


def test_aviso_na_resposta_que_cita_norma(tmp_path):
    resposta = "Pelo art. 5 da Resolução 37/97-CEPE, o prazo é de 10 dias úteis."

    estado = falar(tmp_path / "conversas.db", "lucas", "Qual é o prazo?", modelo(resposta))

    assert estado["messages"][-1].content == resposta + "\n\n" + AVISO_ESPERADO


def test_aviso_uma_vez_so(tmp_path):
    banco = tmp_path / "conversas.db"
    primeira = "Pelo art. 5 da Resolução 37/97-CEPE, o prazo é de 10 dias úteis."
    segunda = "A Portaria 12/2020 trata disso.\n\n" + AVISO_ESPERADO
    falar(banco, "lucas", "Qual é o prazo?", modelo(primeira))

    estado = falar(banco, "lucas", "E a portaria?", modelo(segunda))

    falas_do_modelo = [m.content for m in estado["messages"] if isinstance(m, AIMessage)]
    assert falas_do_modelo == [primeira + "\n\n" + AVISO_ESPERADO, segunda]


def test_aviso_na_resposta_em_blocos_de_texto(tmp_path):
    blocos = [
        {"type": "text", "text": "A Portaria 12/2020 "},
        {"type": "text", "text": "trata disso."},
    ]

    estado = falar(tmp_path / "conversas.db", "lucas", "E a portaria?", modelo(AIMessage(content=blocos)))

    falas_do_modelo = [m for m in estado["messages"] if isinstance(m, AIMessage)]
    assert len(falas_do_modelo) == 1
    assert falas_do_modelo[0].text == "A Portaria 12/2020 trata disso.\n\n" + AVISO_ESPERADO


def test_aviso_uma_vez_so_em_blocos_de_texto(tmp_path):
    blocos = [
        {"type": "text", "text": "A Portaria 12/2020 trata disso.\n\n"},
        {"type": "text", "text": AVISO_ESPERADO},
    ]

    estado = falar(tmp_path / "conversas.db", "lucas", "E a portaria?", modelo(AIMessage(content=blocos)))

    falas_do_modelo = [m for m in estado["messages"] if isinstance(m, AIMessage)]
    assert len(falas_do_modelo) == 1
    assert falas_do_modelo[0].text == "A Portaria 12/2020 trata disso.\n\n" + AVISO_ESPERADO


def test_sem_aviso_em_saudacao(tmp_path):
    estado = falar(tmp_path / "conversas.db", "lucas", "Oi", modelo("Olá! Em que posso ajudar?"))

    falas_do_modelo = [m.content for m in estado["messages"] if isinstance(m, AIMessage)]
    assert falas_do_modelo == ["Olá! Em que posso ajudar?"]


# conversar: pergunta o nome, conversa e sai com «sair».


@pytest.mark.parametrize("sair", ["sair", "SAIR", "  Sair "])
def test_conversar_pergunta_o_nome_e_sai_com_sair(tmp_path, sair):
    terminal = rodar_conversa(
        tmp_path / "conversas.db", ["Lucas", "Bom dia", sair], modelo("Olá! Em que posso ajudar?")
    )

    assert "nome" in terminal.perguntas[0].casefold()
    assert "Olá! Em que posso ajudar?" in terminal.saidas
    assert len(terminal.perguntas) == 3


def test_conversar_pergunta_o_nome_de_novo_quando_vem_vazio(tmp_path):
    terminal = rodar_conversa(
        tmp_path / "conversas.db", ["", "Lucas", "Bom dia", "sair"], modelo("Olá! Em que posso ajudar?")
    )

    assert "nome" in terminal.perguntas[0].casefold()
    assert "nome" in terminal.perguntas[1].casefold()
    assert "Olá! Em que posso ajudar?" in terminal.saidas


# Ferramentas do MCP: sem `ferramentas_mcp`, a conversa as descobre no servidor em URL_MCP.

ENDERECO_DO_MCP = "http://graphrag.teste/mcp"


class SoNoEnderecoDoMcp(httpx.AsyncBaseTransport):
    """Rede dublê onde só existe o ENDERECO_DO_MCP: esquema, host, porta e caminho.

    Pedido a qualquer outro endereço falha como falharia um host que não existe.
    """

    def __init__(self, aplicacao):
        self.servidor = httpx.ASGITransport(app=aplicacao)

    async def handle_async_request(self, request):
        if str(request.url.copy_with(query=None, fragment=None)) != ENDERECO_DO_MCP:
            raise httpx.ConnectError(f"endereço inexistente: {request.url}", request=request)
        return await self.servidor.handle_async_request(request)


@pytest.fixture
def servidor_mcp(monkeypatch):
    """Servidor MCP dublê, falado por HTTP sem abrir porta, só no ENDERECO_DO_MCP inteiro.

    O cliente HTTP do MCP é a fronteira: ele passa a entregar os pedidos a uma
    rede dublê em que só o ENDERECO_DO_MCP (com o host) chega ao servidor dublê.
    """
    servidor = FastMCP(
        "ufpr-graphrag",
        stateless_http=True,
        json_response=True,
        streamable_http_path="/mcp",
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @servidor.tool()
    def consultar_grafo(pergunta: str) -> str:
        """Consulta o grafo das normas."""
        return "Achei no grafo: aproveitamento de estudos."

    aplicacao = servidor.streamable_http_app()

    def cliente_http(headers=None, timeout=None, auth=None):
        return httpx.AsyncClient(transport=SoNoEnderecoDoMcp(aplicacao), headers=headers, timeout=timeout)

    monkeypatch.setattr(langchain_mcp_adapters.sessions, "create_mcp_http_client", cliente_http)
    monkeypatch.setattr(montar, "URL_MCP", ENDERECO_DO_MCP)
    return servidor


def test_conversar_descobre_as_ferramentas_do_mcp_em_url_mcp(tmp_path, servidor_mcp):
    terminal = Terminal(["Lucas", "Como peço aproveitamento?", "sair"])

    async def rodar():
        async with servidor_mcp.session_manager.run():
            await conversar(
                entrada=terminal.entrada,
                saida=terminal.saida,
                caminho_db=str(tmp_path / "conversas.db"),
                llm=ModeloQueConsulta(),
            )

    asyncio.run(rodar())

    assert terminal.saidas == ["Achei no grafo: aproveitamento de estudos."]


# Modelo padrão: sem `llm`, a conversa pede ao Ollama o gemma4:e4b.


def corpo_do_chat(conteudo, done_reason="stop"):
    """Um corpo de resposta do `/api/chat` do Ollama, escrito à mão: a fala do modelo e por que parou."""
    corpo = {
        "model": "gemma4:e4b",
        "created_at": "2026-12-08T00:00:00Z",
        "message": {"role": "assistant", "content": conteudo},
        "done": True,
    }
    if done_reason is not None:
        corpo["done_reason"] = done_reason
    return corpo


class OllamaDuble(BaseHTTPRequestHandler):
    """Ollama dublê que só tem o gemma4:e4b: outro modelo recebe 404, como no Ollama de verdade.

    Responde ao `/api/chat` com os corpos de `respostas` do servidor, um por pedido, na ordem; o
    último se repete.
    """

    def do_POST(self):
        pedido = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.pedidos.append(pedido)
        if self.path == "/api/chat" and pedido.get("model") == "gemma4:e4b":
            status = 200
            respostas = self.server.respostas
            corpo = respostas.pop(0) if len(respostas) > 1 else respostas[0]
        else:
            status = 404
            corpo = {"error": f"model '{pedido.get('model')}' not found"}
        dados = (json.dumps(corpo) + "\n").encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Length", str(len(dados)))
        self.end_headers()
        self.wfile.write(dados)

    def log_message(self, *args):
        pass


class ServidorSemConsultaDeNome(ThreadingHTTPServer):
    def server_bind(self):
        # o HTTPServer pergunta o nome do host ao ligar, o que pode levar segundos
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address


@pytest.fixture
def ollama(monkeypatch):
    """Sobe o Ollama dublê numa porta livre e aponta o OLLAMA_HOST para ele.

    Devolve o servidor dublê: `pedidos` é a lista dos pedidos que ele recebeu, como chegaram, e
    `respostas` são os corpos com que ele responde à conversa (um por pedido, na ordem; o último se repete).
    """
    servidor = ServidorSemConsultaDeNome(("127.0.0.1", 0), OllamaDuble)
    servidor.pedidos = []
    servidor.respostas = [corpo_do_chat("Olá, aqui é o gemma.")]
    linha = threading.Thread(target=servidor.serve_forever, daemon=True)
    linha.start()
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{servidor.server_port}")
    yield servidor
    servidor.shutdown()
    servidor.server_close()
    linha.join()


def test_conversar_sem_modelo_usa_o_gemma_do_ollama(tmp_path, ollama):
    terminal = Terminal(["Lucas", "Oi", "sair"])

    asyncio.run(
        conversar(
            entrada=terminal.entrada,
            saida=terminal.saida,
            caminho_db=str(tmp_path / "conversas.db"),
            ferramentas_mcp=[],
        )
    )

    assert terminal.saidas == ["Olá, aqui é o gemma."]


# Trecho da regra 2 do prompt de sistema, copiado à mão.
REGRA_DE_CONSULTAR_AS_FERRAMENTAS = "Use as ferramentas de busca antes de responder qualquer pergunta sobre norma"


def test_conversar_sem_modelo_manda_ao_ollama_as_regras_em_portugues(tmp_path, ollama):
    terminal = Terminal(["Lucas", "Oi", "sair"])

    asyncio.run(
        conversar(
            entrada=terminal.entrada,
            saida=terminal.saida,
            caminho_db=str(tmp_path / "conversas.db"),
            ferramentas_mcp=[],
        )
    )

    mensagens = ollama.pedidos[0]["messages"]
    assert mensagens[0]["role"] == "system"
    assert REGRA_DE_CONSULTAR_AS_FERRAMENTAS in mensagens[0]["content"]
    assert mensagens[-1] == {"role": "user", "content": "Oi"}


def rodar_conversa_sem_modelo(caminho_db, falas):
    """Roda a conversa sem `llm`, contra o Ollama dublê, sem ferramentas do MCP; devolve o terminal."""
    terminal = Terminal(falas)
    asyncio.run(
        conversar(
            entrada=terminal.entrada,
            saida=terminal.saida,
            caminho_db=str(caminho_db),
            ferramentas_mcp=[],
        )
    )
    return terminal


# O que a conversa mostra quando a resposta do modelo não veio (sem texto e sem chamada de ferramenta),
# ou veio e foi cortada: as frases, escritas à mão.
RESPOSTA_NAO_VEIO = "A resposta não veio. Pergunte de novo ou comece outra conversa, com outro nome."
RESPOSTA_NAO_VEIO_POR_TAMANHO = (
    "A resposta não veio: a conversa ficou longa demais. Pergunte de novo ou comece outra conversa, com outro nome."
)
RESPOSTA_CORTADA = (
    "A resposta foi cortada porque a conversa ficou longa demais. Pergunte de novo ou comece outra conversa, com outro nome."
)


def test_conversar_pede_o_contexto_grande_ao_ollama(tmp_path, ollama):
    rodar_conversa_sem_modelo(tmp_path / "conversas.db", ["Lucas", "Oi", "sair"])

    # Com o padrão da máquina (8.192 no PC, 4.096 numa placa menor), a quarta fala do roteiro do
    # notebook já enche o contexto e a geração para, por tamanho, antes de escrever texto.
    assert ollama.pedidos[0].get("options", {}).get("num_ctx") == 32768


def test_resposta_vazia_por_tamanho_explica(tmp_path, ollama):
    # A geração parou por tamanho antes de escrever a primeira palavra.
    ollama.respostas = [corpo_do_chat("", "length")]

    terminal = rodar_conversa_sem_modelo(tmp_path / "conversas.db", ["Lucas", "E o trancamento?", "sair"])

    assert terminal.saidas == [RESPOSTA_NAO_VEIO_POR_TAMANHO]


@pytest.mark.parametrize(("conteudo", "done_reason"), [("", "stop"), ("", None), ("  \n", "stop")], ids=["parou", "sem-dizer-por-que", "so-espacos"])
def test_resposta_vazia_sem_motivo_explica(tmp_path, ollama, conteudo, done_reason):
    ollama.respostas = [corpo_do_chat(conteudo, done_reason)]

    terminal = rodar_conversa_sem_modelo(tmp_path / "conversas.db", ["Lucas", "E o trancamento?", "sair"])

    assert terminal.saidas == [RESPOSTA_NAO_VEIO]


@pytest.mark.parametrize("done_reason", ["stop", None], ids=["parou", "sem-dizer-por-que"])
def test_resposta_com_texto_sai_sem_a_linha_do_corte(tmp_path, ollama, done_reason):
    ollama.respostas = [corpo_do_chat("Olá, aqui é o gemma.", done_reason)]

    terminal = rodar_conversa_sem_modelo(tmp_path / "conversas.db", ["Lucas", "Oi", "sair"])

    assert terminal.saidas == ["Olá, aqui é o gemma."]


def test_resposta_cortada_avisa(tmp_path, ollama):
    # A frase parou no meio, por tamanho; e como cita norma, leva o aviso antes da linha do corte.
    ollama.respostas = [corpo_do_chat("Pelo art. 5 da Resolução 37/97-CEPE, o prazo é de", "length")]

    terminal = rodar_conversa_sem_modelo(tmp_path / "conversas.db", ["Lucas", "Qual é o prazo?", "sair"])

    assert terminal.saidas == ["Pelo art. 5 da Resolução 37/97-CEPE, o prazo é de\n\n" + AVISO_ESPERADO + "\n\n" + RESPOSTA_CORTADA]


def test_fala_depois_da_vazia_funciona(tmp_path, ollama):
    ollama.respostas = [corpo_do_chat("", "length"), corpo_do_chat("O aproveitamento depende de estar aprovado.")]

    terminal = rodar_conversa_sem_modelo(tmp_path / "conversas.db", ["Lucas", "E o trancamento?", "E o aproveitamento?", "sair"])

    assert terminal.saidas == [RESPOSTA_NAO_VEIO_POR_TAMANHO, "O aproveitamento depende de estar aprovado."]
    # A frase é para o leitor: ao modelo chega a conversa como estava, com a resposta vazia no lugar dela.
    assistente, usuario = ollama.pedidos[-1]["messages"][-2:]
    assert usuario == {"role": "user", "content": "E o aproveitamento?"}
    assert assistente["role"] == "assistant" and not assistente.get("content")


def test_conversar_mostra_o_texto_da_resposta_em_blocos(tmp_path):
    blocos = [{"type": "text", "text": "Olá! "}, {"type": "text", "text": "Em que posso ajudar?"}]

    terminal = rodar_conversa(
        tmp_path / "conversas.db", ["Lucas", "Bom dia", "sair"], modelo(AIMessage(content=blocos))
    )

    assert terminal.saidas == ["Olá! Em que posso ajudar?"]
