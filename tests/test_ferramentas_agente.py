import contextlib
import json
import socket
import socketserver
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agente import ferramentas


# (ferramenta, serviço): o serviço é o nome que aparece no texto de cada erro
def _pendentes(_):
    return ferramentas.normas_pendentes("CEPE", "2026-01-01")


FERRAMENTAS = [(ferramentas.buscar_normas, "GraphRAG"), (_pendentes, "GraphRAG")]


class ServidorSemConsultaDeNome(ThreadingHTTPServer):
    def server_bind(self):
        # o HTTPServer pergunta o nome do host ao ligar, o que leva segundos em 127.0.0.2
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address


@contextlib.contextmanager
def no_ar(host):
    """Sobe um servidor HTTP de teste em `host`, numa porta livre, e entrega a classe que o configura."""
    class Servidor(BaseHTTPRequestHandler):
        status = 200
        corpo = b""
        demora = 0
        pedido = None
        crua = None  # bytes escritos no lugar de uma resposta HTTP
        tamanho_declarado = None  # Content-Length enviado no lugar do tamanho do corpo
        abortar = False  # derruba a conexão com reset em vez de responder
        desvios = {}  # caminho (sem a consulta) -> (status 3xx, Location)
        pedidos = []  # (método, caminho sem a consulta) de cada pedido recebido

        def responder(self):
            self.__class__.pedido = (self.command, self.path, self.rfile.read(
                int(self.headers.get("Content-Length", 0))))
            caminho = self.path.split("?")[0]
            self.__class__.pedidos.append((self.command, caminho))
            time.sleep(self.demora)
            if self.abortar:
                # com espera zero no fechamento, o sistema manda reset em vez de fim de arquivo
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                self.connection.close()
                return
            if caminho in self.desvios:
                status, destino = self.desvios[caminho]
                self.send_response(status)
                self.send_header("Location", destino)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.crua is not None:
                self.wfile.write(self.crua)
                return
            self.send_response(self.status)
            if self.tamanho_declarado is not None:
                self.send_header("Content-Length", str(self.tamanho_declarado))
            self.end_headers()
            try:
                self.wfile.write(self.corpo)
            except (BrokenPipeError, ConnectionResetError):
                pass

        do_GET = responder
        do_POST = responder

        def log_message(self, *args):
            pass

    http = ServidorSemConsultaDeNome((host, 0), Servidor)
    # desligar sem esperar a sondagem padrão de meio segundo do serve_forever
    thread = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    Servidor.endereco = f"http://{host}:{http.server_port}"
    try:
        yield Servidor
    finally:
        http.shutdown()
        http.server_close()
        thread.join()


@pytest.fixture
def servidor(monkeypatch):
    with no_ar("127.0.0.1") as local:
        monkeypatch.setattr(ferramentas, "URL_API", local.endereco + "/api")
        yield local


@pytest.fixture
def porta_sem_aceite():
    """Porta que fica escutando sem aceitar, com a fila de conexões cheia: a conexão não se completa."""
    with socket.socket() as escuta, contextlib.ExitStack() as abertas:
        escuta.bind(("127.0.0.1", 0))
        escuta.listen(0)
        completas = 0
        while True:  # ocupa a fila até a próxima conexão não completar
            ocupada = socket.socket()
            ocupada.settimeout(0.3)
            try:
                ocupada.connect(escuta.getsockname())
            except OSError:
                ocupada.close()
                break
            abertas.enter_context(ocupada)
            completas += 1
        assert completas, "a primeira conexão deveria completar"
        yield escuta.getsockname()[1]


def test_buscar_normas_resume_resultados(servidor):
    # A API responde no formato Resultado dela: o texto do trecho vem na chave `texto`. Carga antiga, sem o
    # nível do documento: `hierarquia` sai None.
    vigencia = {"estado": "vigente", "inicio": "2026-01-01", "revogada_por": [], "revogada_a_partir_de": None}
    servidor.corpo = json.dumps({"pergunta": "prazo", "base": "curso", "data": "2026-12-08", "resultados": [{
        "trecho_id": "t1", "documento_id": "d1", "titulo": "Norma", "base": "curso", "orgao": "CEPE",
        "tipo": "resolucao", "pagina": 3, "pagina_fim": 3, "texto": "a" * 701, "score": 0.91,
        "url": "https://exemplo", "vigencia": vigencia}]}).encode()
    assert ferramentas.buscar_normas("prazo", "curso") == {"resultados": [{
        "titulo": "Norma", "documento_id": "d1", "pagina": 3, "trecho": "a" * 700,
        "url": "https://exemplo", "vigencia": vigencia, "hierarquia": None}], "data_da_consulta": "2026-12-08"}
    metodo, caminho, corpo = servidor.pedido
    assert (metodo, caminho, json.loads(corpo)) == (
        "POST", "/api/buscar", {"pergunta": "prazo", "base": "curso", "k": 5})


def test_buscar_normas_repassa_a_hierarquia_de_cada_resultado(servidor):
    # O nível do documento na hierarquia dos documentos sai como a API devolveu; sem o
    # campo (carga antiga), sai None.
    servidor.corpo = json.dumps({"resultados": [
        {"documento_id": "d1", "titulo": "Resolução 37/1997", "pagina": 3, "texto": "a",
         "hierarquia": {"nivel": 2, "nome": "resolução ou ato de conselho superior"}},
        {"documento_id": "d2", "titulo": "Regulamento de Estágio", "pagina": 2, "texto": "b",
         "hierarquia": {"nivel": 4, "nome": "ata ou regulamento do Colegiado ou da Plenária Departamental"}},
        {"documento_id": "d3", "titulo": "Instrução Normativa 02/2030", "pagina": 7, "texto": "c"},
    ]}).encode()

    assert ferramentas.buscar_normas("prazo") == {"resultados": [
        {"titulo": "Resolução 37/1997", "documento_id": "d1", "pagina": 3, "trecho": "a", "url": None,
         "vigencia": None, "hierarquia": {"nivel": 2, "nome": "resolução ou ato de conselho superior"}},
        {"titulo": "Regulamento de Estágio", "documento_id": "d2", "pagina": 2, "trecho": "b", "url": None,
         "vigencia": None,
         "hierarquia": {"nivel": 4, "nome": "ata ou regulamento do Colegiado ou da Plenária Departamental"}},
        {"titulo": "Instrução Normativa 02/2030", "documento_id": "d3", "pagina": 7, "trecho": "c", "url": None,
         "vigencia": None, "hierarquia": None},
    ], "data_da_consulta": None}


def test_buscar_normas_envia_a_data(servidor):
    # O caso aconteceu em 2024: a busca pede a regra dessa data, e não a de hoje.
    servidor.corpo = json.dumps({"pergunta": "trancamento", "base": "conselho", "data": "2024-05-06",
                                 "resultados": []}).encode()
    assert ferramentas.buscar_normas("trancamento", "conselho", data="2024-05-06") == {
        "resultados": [], "data_da_consulta": "2024-05-06"}
    metodo, caminho, corpo = servidor.pedido
    assert (metodo, caminho, json.loads(corpo)) == (
        "POST", "/api/buscar", {"pergunta": "trancamento", "base": "conselho", "k": 5, "data": "2024-05-06"})


@pytest.mark.parametrize("data_passada", [(), ("",)], ids=["omitida", "vazia"])
def test_buscar_normas_sem_data_nao_muda_o_pedido(servidor, data_passada):
    servidor.corpo = json.dumps({"pergunta": "trancamento", "base": "conselho", "data": "2026-12-19",
                                 "resultados": []}).encode()
    assert ferramentas.buscar_normas("trancamento", "conselho", *data_passada) == {
        "resultados": [], "data_da_consulta": "2026-12-19"}
    metodo, caminho, corpo = servidor.pedido
    assert (metodo, caminho, json.loads(corpo)) == (
        "POST", "/api/buscar", {"pergunta": "trancamento", "base": "conselho", "k": 5})


@pytest.mark.parametrize("data", ["11/12/2026", "2026-02-30", "20260101", "amanhã"])
def test_buscar_normas_data_invalida_nao_consulta(servidor, data):
    servidor.corpo = b'{"data": "0001-01-01", "resultados": []}'
    assert ferramentas.buscar_normas("trancamento", data=data) == {"erro": "data inválida: use aaaa-mm-dd"}
    assert servidor.pedidos == []


@pytest.mark.parametrize("resposta, data_da_consulta", [
    ({"pergunta": "trancamento", "base": "ambas", "data": "2024-05-06", "resultados": []}, "2024-05-06"),
    ({"pergunta": "trancamento", "base": "ambas", "resultados": []}, None),
], ids=["a_API_devolve", "a_API_não_devolve"])
def test_buscar_normas_devolve_a_data_da_consulta(servidor, resposta, data_da_consulta):
    servidor.corpo = json.dumps(resposta).encode()
    assert ferramentas.buscar_normas("trancamento") == {"resultados": [], "data_da_consulta": data_da_consulta}


REGRA_DA_EPOCA = {
    "titulo": "Resolução nº 37/97-CEPE", "chave": "resolucao 37 1997 CEPE", "inicio": "1998-01-01", "fim": "2027-01-01",
    "substituida_por": {"titulo": "Resolução nº 20/26-CEPE", "documento_id": "conselho:resolucao-20-26-cepe.pdf"},
    "clausula": "Fica revogada a Resolução nº 37/97-CEPE.",
    "clausula_de_vigencia": "Esta Resolução entra em vigor em 1º de janeiro de 2027.",
    "url": "https://exemplo.invalid/res-37-97.pdf", "aviso": None,
    "trechos": [{"texto": "a" * 701, "pagina": 3, "artigo": "Art. 5º"}],
}


@pytest.mark.parametrize("com_regra", [False, True], ids=["sem_regra", "com_a_regra"])
def test_buscar_normas_repassa_as_regras_da_epoca_com_o_trecho_cortado(servidor, com_regra):
    servidor.corpo = json.dumps({
        "resultados": [], "data": "2015-06-01", "regras_da_epoca": [REGRA_DA_EPOCA] if com_regra else [],
    }).encode()

    assert ferramentas.buscar_normas("trancamento", data="2015-06-01") == {
        "resultados": [], "data_da_consulta": "2015-06-01",
        "regras_da_epoca": [
            {**REGRA_DA_EPOCA, "trechos": [{"texto": "a" * 700, "pagina": 3, "artigo": "Art. 5º"}]},
        ] if com_regra else [],
    }


NORMAS_DA_EPOCA_OMITIDAS = [
    {"titulo": "Resolução nº 39/18-CEPE", "documento_id": "conselho:resolucao-39-18-cepe.pdf"},
    {"titulo": "Resolução nº 37/97-CEPE", "chave": "resolucao 37 1997 CEPE"},
]


def test_buscar_normas_repassa_as_normas_da_epoca_que_ficaram_de_fora(servidor):
    servidor.corpo = json.dumps({
        "resultados": [], "data": "2026-03-01", "regras_da_epoca": [REGRA_DA_EPOCA],
        "regras_da_epoca_omitidas": NORMAS_DA_EPOCA_OMITIDAS,
    }).encode()

    assert ferramentas.buscar_normas("trancamento", data="2026-03-01") == {
        "resultados": [], "data_da_consulta": "2026-03-01",
        "regras_da_epoca": [{**REGRA_DA_EPOCA, "trechos": [{"texto": "a" * 700, "pagina": 3, "artigo": "Art. 5º"}]}],
        "regras_da_epoca_omitidas": NORMAS_DA_EPOCA_OMITIDAS,
    }


def test_buscar_normas_repassa_o_trecho_da_regra_da_epoca_com_a_mascara_do_cpf_antes_do_corte(servidor):
    # A API já entrega o trecho mascarado, e o marcador começa no caractere 690: ele atravessa o corte em 700.
    servidor.corpo = json.dumps({
        "resultados": [], "data": "2015-06-01",
        "regras_da_epoca": [{**REGRA_DA_EPOCA,
                             "trechos": [{"texto": "a" * 689 + " [CPF removido]" + " b", "pagina": 3, "artigo": "Art. 5º"}]}],
    }).encode()

    saida = ferramentas.buscar_normas("trancamento", data="2015-06-01")

    assert saida["regras_da_epoca"] == [
        {**REGRA_DA_EPOCA, "trechos": [{"texto": "a" * 689 + " [CPF remov", "pagina": 3, "artigo": "Art. 5º"}]}]


def test_descricao_de_buscar_normas_diz_as_regras_da_epoca():
    """A descrição é o que o modelo lê: com a data do caso vêm as normas que valiam naquela data, e a escolha não é do agente."""
    descricao = " ".join(ferramentas.buscar_normas.__doc__.split())

    assert "`regras_da_epoca`" in descricao
    assert "valiam naquela data" in descricao
    assert "decisão da coordenação" in descricao


def porta_fechada():
    """Devolve o número de uma porta de loopback que ninguém escuta."""
    with socket.socket() as soquete:
        soquete.bind(("127.0.0.1", 0))
        return soquete.getsockname()[1]


def test_buscar_normas_status_500(servidor):
    servidor.status = 500
    assert ferramentas.buscar_normas("x") == {"erro": "a API respondeu 500", "status": 500}


@pytest.mark.parametrize("ferramenta", [f for f, _ in FERRAMENTAS], ids=["buscar", "pendentes"])
def test_status_204_vira_erro(servidor, ferramenta):
    servidor.status = 204
    assert ferramenta("x") == {"erro": "a API respondeu 204", "status": 204}


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_buscar_normas_nao_segue_redirecionamento(servidor, status):
    servidor.corpo = b'{"resultados": []}'  # o destino responderia 200 com JSON válido
    servidor.desvios = {"/api/buscar": (status, "/final")}
    assert ferramentas.buscar_normas("x") == {"erro": f"a API respondeu {status}", "status": status}
    assert servidor.pedidos == [("POST", "/api/buscar")]


def test_buscar_normas_redirecionamento_para_endereco_malformado_traz_o_status(servidor):
    servidor.desvios = {"/api/buscar": (302, "http://[quebrado")}
    assert ferramentas.buscar_normas("x") == {"erro": "a API respondeu 302", "status": 302}


def test_buscar_normas_tempo_esgotado(servidor, monkeypatch):
    servidor.demora = 0.2
    monkeypatch.setattr(ferramentas, "TEMPO_MAX_S", 0.03)
    assert "tempo esgotado" in ferramentas.buscar_normas("x")["erro"]


def test_buscar_normas_json_invalido(servidor):
    servidor.corpo = b"{invalido"
    assert ferramentas.buscar_normas("x") == {"erro": "resposta inválida da API GraphRAG"}


def test_sem_conexao(monkeypatch):
    endereco = f"http://127.0.0.1:{porta_fechada()}"
    monkeypatch.setattr(ferramentas, "URL_API", endereco)
    assert ferramentas.buscar_normas("x") == {"erro": "falha de conexão ao consultar GraphRAG"}


@pytest.mark.parametrize("ferramenta, servico", FERRAMENTAS, ids=["buscar", "pendentes"])
def test_tempo_esgotado_quando_a_conexao_nao_se_completa(porta_sem_aceite, monkeypatch, ferramenta, servico):
    monkeypatch.setattr(ferramentas, "URL_API", f"http://127.0.0.1:{porta_sem_aceite}")
    monkeypatch.setattr(ferramentas, "TEMPO_MAX_S", 0.05)
    assert ferramenta("x") == {"erro": f"tempo esgotado ao consultar {servico}"}


@pytest.mark.parametrize("ferramenta, servico", FERRAMENTAS, ids=["buscar", "pendentes"])
def test_resposta_interrompida_vira_erro(servidor, ferramenta, servico):
    servidor.tamanho_declarado = 100
    servidor.corpo = b"corpo curto"
    assert ferramenta("x") == {"erro": f"falha de conexão ao consultar {servico}"}


@pytest.mark.parametrize("ferramenta, servico", FERRAMENTAS, ids=["buscar", "pendentes"])
def test_resposta_que_nao_e_http_vira_erro(servidor, ferramenta, servico):
    servidor.crua = b"isso nao e uma resposta HTTP\r\n\r\n"
    assert ferramenta("x") == {"erro": f"falha de conexão ao consultar {servico}"}


@pytest.mark.parametrize("ferramenta, servico", FERRAMENTAS, ids=["buscar", "pendentes"])
def test_endereco_sem_esquema_vira_erro(monkeypatch, ferramenta, servico):
    monkeypatch.setattr(ferramentas, "URL_API", "/api")
    assert ferramenta("x") == {"erro": f"endereço inválido ao consultar {servico}"}


@pytest.mark.parametrize("ferramenta, servico", FERRAMENTAS, ids=["buscar", "pendentes"])
def test_conexao_que_cai_depois_do_pedido_vira_erro(servidor, ferramenta, servico):
    servidor.abortar = True
    assert ferramenta("x") == {"erro": f"falha de conexão ao consultar {servico}"}


def test_configuracao_padrao_e_endereco_do_ambiente():
    import os
    import subprocess
    import sys
    ambiente = dict(os.environ, GRAPHRAG_URL="https://exemplo.test///")
    codigo = ("from agente.config import URL_GRAPHRAG, URL_API, URL_MCP, TEMPO_MAX_S; "
              "print(URL_GRAPHRAG, URL_API, URL_MCP, TEMPO_MAX_S, sep='|')")
    saida = subprocess.check_output([sys.executable, "-c", codigo], env=ambiente, text=True)
    assert saida.strip() == ("https://exemplo.test|https://exemplo.test/api|"
                             "https://exemplo.test/mcp|20")


def test_docstrings_orientam_uso_das_ferramentas():
    assert "buscar" in ferramentas.buscar_normas.__doc__.lower()
    assert "GraphRAG" in ferramentas.buscar_normas.__doc__
    assert "SOC" in ferramentas.normas_pendentes.__doc__
    assert "ainda não entraram na base" in ferramentas.normas_pendentes.__doc__


def test_descricao_da_busca_diz_quando_usar_a_data_e_de_que_data_e_a_vigencia():
    """A descrição de `buscar_normas` é o que o modelo lê: quando usar `data` e que a vigência é a da data consultada."""
    descricao = " ".join(ferramentas.buscar_normas.__doc__.split()).casefold()
    # quando usar: a pergunta diz quando o caso aconteceu
    assert "`data`" in descricao
    assert "quando o caso aconteceu" in descricao
    # o estado de vigência é o da data consultada: uma norma «futura» numa data passada pode já valer hoje
    assert "estado de vigência" in descricao
    assert "data consultada" in descricao
    assert "futura" in descricao
    assert "hoje" in descricao


def test_descricao_da_busca_diz_como_usar_a_hierarquia_dos_documentos():
    """A descrição de `buscar_normas` é o que o modelo lê: cada resultado pode trazer `hierarquia`, o nível 1 é o mais alto e valem as exceções da hierarquia."""
    descricao = " ".join(ferramentas.buscar_normas.__doc__.split())

    assert "`hierarquia`" in descricao
    assert "o nível 1 é o mais alto" in descricao
    # as duas ressalvas da hierarquia: o anexo do PPC e o mais novo no mesmo nível
    assert "anexo do PPC" in descricao
    assert "vale a mais nova, a menos que uma fonte de nível mais alto" in descricao
    # a relação inteira do anexo, com quem vale sobre quem nomeado
    assert "no mesmo assunto, vale o regulamento mais novo do Colegiado sobre o anexo do PPC" in descricao


PENDENTE = {"conselho": "CEPE", "tipo_norma": "resolucao", "numero": "55", "ano": 2026,
            "titulo": "Resolução nº 55/26-CEPE", "data_publicacao": "2026-12-11",
            "ementa": "Aprova a criação do Curso de Especialização.", "link_pdf": "https://soc.ufpr.br/55.pdf"}


def test_normas_pendentes_pede_a_rota_e_resume(servidor):
    from urllib.parse import parse_qs, urlsplit
    servidor.corpo = json.dumps({"gerado_em": "2026-12-12T07:30:00+00:00", "base_atualizada_ate": "2026-11-30",
                                 "corte": "2026-10-31", "total": 7, "pendentes": [dict(PENDENTE, extra="x")],
                                 "aviso": "não foi possível atualizar a lista agora (OSError)"}).encode()
    assert ferramentas.normas_pendentes("cep", "2026-01-01") == {
        "lista_gerada_em": "2026-12-12T07:30:00+00:00", "base_atualizada_ate": "2026-11-30", "total": 7,
        "pendentes": [PENDENTE], "aviso": "não foi possível atualizar a lista agora (OSError)"}
    metodo, caminho, _ = servidor.pedido
    assert metodo == "GET" and urlsplit(caminho).path == "/api/pendentes"
    assert parse_qs(urlsplit(caminho).query) == {"conselho": ["CEPE"], "desde": ["2026-01-01"], "limite": ["10"]}


def test_normas_pendentes_sem_filtro_pede_todas(servidor):
    from urllib.parse import parse_qs, urlsplit
    servidor.corpo = b'{"gerado_em": "x", "total": 0, "pendentes": []}'
    assert ferramentas.normas_pendentes() == {"lista_gerada_em": "x", "base_atualizada_ate": None, "total": 0,
                                              "pendentes": []}
    assert parse_qs(urlsplit(servidor.pedido[1]).query) == {"limite": ["10"]}


@pytest.mark.parametrize("args, trecho", [(("XYZ",), "conselho inválido"), (("", "11/12/2026"), "data inválida"),
                                          (("", "2026-02-30"), "data inválida")])
def test_normas_pendentes_entrada_invalida_nao_consulta(servidor, args, trecho):
    assert trecho in ferramentas.normas_pendentes(*args)["erro"]
    assert servidor.pedidos == []


def test_normas_pendentes_lista_ainda_nao_gerada(servidor):
    servidor.status = 503
    assert ferramentas.normas_pendentes() == {"erro": "a API respondeu 503", "status": 503}


@pytest.mark.parametrize("corpo", [b"{invalido", b"[]", b'{"total": 1}', b'{"gerado_em": "x", "total": 1, "pendentes": [1]}'])
def test_normas_pendentes_resposta_invalida(servidor, corpo):
    servidor.corpo = corpo
    assert ferramentas.normas_pendentes() == {"erro": "resposta inválida da API GraphRAG"}


def test_normas_pendentes_tempo_esgotado(servidor, monkeypatch):
    servidor.demora = 0.2
    monkeypatch.setattr(ferramentas, "TEMPO_MAX_S", 0.03)
    assert ferramentas.normas_pendentes() == {"erro": "tempo esgotado ao consultar GraphRAG"}
