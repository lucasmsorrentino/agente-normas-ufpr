"""Montagem do agente com LangChain.

O agente junta o modelo (`ChatOllama` com `gemma4:e4b`, ou outro que se passe),
as duas ferramentas próprias de `agente.ferramentas` (com `@tool`, sem reescrever
a lógica), as ferramentas do servidor MCP do GraphRAG e dois middlewares:

- `PIIMiddleware` de CPF, só na fala do modelo: o CPF sai trocado por
  `[REDACTED_CPF]`; a pergunta do usuário e o resultado das ferramentas
  ficam como estão;
- `aviso_nas_respostas`, um `@after_model` que aplica `com_aviso` à
  última mensagem do modelo, em texto simples ou em blocos de texto. A resposta
  em blocos sai dele com um bloco de texto só, para que um CPF partido entre
  dois blocos também chegue inteiro à redação.

Os `after_model` rodam em ordem inversa da lista de middlewares: por isso o do
aviso vem depois do `PIIMiddleware` na lista e roda antes dele.

A memória é um `AsyncSqliteSaver`: o nome dado na abertura vira o `thread_id`
(`thread_id_do_nome`), e quem volta com o mesmo nome, no mesmo arquivo, retoma a
conversa anterior.

O modelo padrão pede ao Ollama um contexto de `CONTEXTO_DO_MODELO` tokens: com o
padrão da máquina, a conversa enche o contexto em poucas falas e a geração para
antes de escrever texto. Quando a resposta do modelo vem sem texto, ou vem cortada
por tamanho (`done_reason` igual a `length`), a conversa mostra uma frase que diz
isso, em vez de sair em branco ou de cortar sem aviso.
"""

from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware, after_model
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agente.config import URL_MCP
from agente.ferramentas import buscar_normas, normas_pendentes
from agente.guardas import CPF_DETECTOR, com_aviso
from agente.memoria import thread_id_do_nome
from agente.prompt import PROMPT_SISTEMA

MODELO = "gemma4:e4b"

# Tamanho do contexto do modelo, em tokens. Sem ele vale o padrão do Ollama da máquina (8.192 no PC,
# 4.096 numa placa menor): a quarta fala do roteiro do notebook já enche o contexto, e a geração para,
# por tamanho, antes de escrever texto.
CONTEXTO_DO_MODELO = 32768

# O que a conversa mostra em lugar da resposta do modelo que não veio (sem texto e sem chamada de
# ferramenta), e a linha que ela acrescenta à resposta que veio cortada.
RESPOSTA_NAO_VEIO = "A resposta não veio. Pergunte de novo ou comece outra conversa, com outro nome."
RESPOSTA_NAO_VEIO_POR_TAMANHO = (
    "A resposta não veio: a conversa ficou longa demais. Pergunte de novo ou comece outra conversa, com outro nome."
)
RESPOSTA_CORTADA = (
    "A resposta foi cortada porque a conversa ficou longa demais. Pergunte de novo ou comece outra conversa, com outro nome."
)

# As ferramentas próprias (R2): a docstring de cada função vira a descrição que o modelo lê.
FERRAMENTAS_PROPRIAS = [tool(buscar_normas), tool(normas_pendentes)]


@after_model
def aviso_nas_respostas(state, runtime):
    """Aplica `com_aviso` à última mensagem do modelo, mantendo o mesmo `id`.

    A conferência é feita sobre o texto da mensagem. Quando o conteúdo vem em
    blocos, os blocos de texto viram um só, no lugar do primeiro, com o texto
    deles junto (os blocos que não são de texto ficam onde estavam): assim a
    redação do CPF, que olha cada bloco em separado e roda depois deste
    middleware, vê o texto inteiro. Se o aviso entra, vai no fim desse texto.
    Devolver a mensagem com o mesmo `id` faz o estado trocá-la no lugar, em vez
    de acrescentar uma segunda fala. Mensagem que não é do modelo, ou texto
    simples que não precisa de aviso, passam sem mudança.
    """
    ultima = state["messages"][-1]
    if not isinstance(ultima, AIMessage):
        return None
    texto = com_aviso(ultima.text)
    if isinstance(ultima.content, str):
        conteudo = texto
    else:
        conteudo = _um_bloco_de_texto(ultima.content, texto)
    if conteudo == ultima.content:
        return None
    return {"messages": [ultima.model_copy(update={"content": conteudo})]}


def _e_bloco_de_texto(bloco):
    return isinstance(bloco, str) or (bloco.get("type") == "text" and isinstance(bloco.get("text"), str))


def _um_bloco_de_texto(blocos, texto):
    """Troca os blocos de texto por um só, com `texto`, no lugar do primeiro; os outros blocos ficam."""
    novos = []
    primeiro = None
    for bloco in blocos:
        if not _e_bloco_de_texto(bloco):
            novos.append(bloco)
        elif primeiro is None:
            primeiro = bloco
            novos.append({**bloco, "text": texto} if isinstance(bloco, dict) else {"type": "text", "text": texto})
    if primeiro is None and texto:
        novos.append({"type": "text", "text": texto})
    return novos


def _redigir_cpf():
    """Middleware que troca o CPF só na fala do modelo."""
    return PIIMiddleware(
        "cpf",
        detector=CPF_DETECTOR,
        strategy="redact",
        apply_to_input=False,
        apply_to_tool_results=False,
        apply_to_output=True,
    )


async def ferramentas_do_mcp():
    """Busca as ferramentas do servidor MCP do GraphRAG (transporte HTTP, em `URL_MCP`)."""
    cliente = MultiServerMCPClient({"ufpr-graphrag": {"transport": "http", "url": URL_MCP}})
    return await cliente.get_tools()


def criar_agente(llm, ferramentas_mcp, checkpointer):
    """Monta o agente com `create_agent`.

    `llm` é o modelo de chat (precisa aceitar ferramentas), `ferramentas_mcp` é a
    lista de ferramentas do MCP (pode ser vazia) e `checkpointer` é a memória da
    conversa (um `AsyncSqliteSaver` aberto). O agente usa o `PROMPT_SISTEMA`, as
    duas ferramentas próprias mais as do MCP e os dois middlewares. Como a
    memória é assíncrona, chame com `await agente.ainvoke(...)` e passe o
    `thread_id` em `{"configurable": {"thread_id": ...}}`.
    """
    return create_agent(
        llm,
        tools=[*FERRAMENTAS_PROPRIAS, *ferramentas_mcp],
        system_prompt=PROMPT_SISTEMA,
        middleware=[_redigir_cpf(), aviso_nas_respostas],
        checkpointer=checkpointer,
    )


def _pedir_nome(entrada):
    """Pergunta o nome até vir um que gere `thread_id`; nome vazio pergunta de novo."""
    while True:
        try:
            return thread_id_do_nome(entrada("Qual é o seu nome? "))
        except ValueError:
            continue


def _o_que_mostrar(resposta):
    """O que a conversa mostra de uma resposta do modelo: o texto, ou a frase de quando não veio ou foi cortada.

    `done_reason` em `response_metadata` diz por que o modelo parou. Sem texto nenhum, sai a frase de
    que a resposta não veio (com `length`, dizendo que a conversa ficou longa demais); com texto e
    `length`, o texto sai com uma linha a mais, que diz que foi cortada. O resto sai como veio.
    """
    parou_por_tamanho = resposta.response_metadata.get("done_reason") == "length"
    if not resposta.text.strip():
        return RESPOSTA_NAO_VEIO_POR_TAMANHO if parou_por_tamanho else RESPOSTA_NAO_VEIO
    if parou_por_tamanho:
        return resposta.text + "\n\n" + RESPOSTA_CORTADA
    return resposta.text


async def conversar(entrada=input, saida=print, caminho_db="conversas.db", llm=None, ferramentas_mcp=None):
    """Conversa no terminal até o usuário digitar «sair».

    Pergunta o nome (pergunta de novo se vier vazio), abre o `AsyncSqliteSaver` em
    `caminho_db` com o `thread_id` do nome e, a cada fala, mostra com `saida` a
    resposta do agente (o texto dela, também quando vem em blocos). Resposta sem
    texto nenhum sai com uma frase que diz que não veio e sugere perguntar de novo
    ou começar outra conversa com outro nome; se o modelo parou por tamanho
    (`done_reason` igual a `length`), a frase diz que a conversa ficou longa
    demais, e a resposta com texto sai com uma linha a mais, que diz que foi
    cortada. A frase é só para o leitor: a conversa gravada fica como o modelo
    deixou. «sair» vale sem diferenciar caixa nem espaços nas pontas. Sem `llm`,
    usa `ChatOllama` com `MODELO` e contexto de `CONTEXTO_DO_MODELO` tokens; sem
    `ferramentas_mcp`, busca as do servidor MCP em `URL_MCP` (de `agente.config`).
    É assíncrona porque o notebook já roda num laço de eventos: no Colab, chame
    `await conversar()`; num script, `asyncio.run(conversar())`.
    """
    thread_id = _pedir_nome(entrada)
    if llm is None:
        llm = ChatOllama(model=MODELO, num_ctx=CONTEXTO_DO_MODELO)
    if ferramentas_mcp is None:
        ferramentas_mcp = await ferramentas_do_mcp()
    config = {"configurable": {"thread_id": thread_id}}
    async with AsyncSqliteSaver.from_conn_string(caminho_db) as memoria:
        agente = criar_agente(llm, ferramentas_mcp, memoria)
        while True:
            fala = entrada("Você: ")
            if fala.strip().casefold() == "sair":
                return
            estado = await agente.ainvoke({"messages": [{"role": "user", "content": fala}]}, config)
            saida(_o_que_mostrar(estado["messages"][-1]))
