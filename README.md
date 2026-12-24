# Agente de normas da UFPR

[![testes](https://github.com/lucasmsorrentino/agente-normas-ufpr/actions/workflows/testes.yml/badge.svg)](https://github.com/lucasmsorrentino/agente-normas-ufpr/actions/workflows/testes.yml)
[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lucasmsorrentino/agente-normas-ufpr/blob/main/notebook/agente_ufpr_graphrag.ipynb)

Um assistente que responde perguntas sobre as normas da Universidade Federal do Paraná e do curso de Design Gráfico. Ele
busca a regra, cita a norma de onde ela saiu e diz se ela vale na data da consulta. **Informa, mas não decide:** nunca diz
que um pedido será aceito ou negado.

O modelo é aberto (`gemma4:e4b`) e roda no próprio Colab, com o Ollama. Não precisa de chave de API.

## Um trecho da conversa

> **Você:** A Resolução 37/97-CEPE ainda está em vigor? O que a revogou?
>
> **Agente:** A **Resolução nº 37/97 – CEPE** está **vigente** no momento da consulta. [...] Ela será revogada pelas
> **Resolução nº 21/26-CEPE** e **Resolução nº 20/26-CEPE**, com início da vigência da revogação em **2027-01-01**. [...]
>
> Informação para consulta às normas da UFPR. Não substitui a leitura da norma publicada nem a análise do pedido pela
> coordenação ou pelo órgão responsável.

A conversa inteira, de 24/12/2026, está em
[`notebook/conversa_de_demonstracao.ipynb`](notebook/conversa_de_demonstracao.ipynb), com as saídas do Colab e a ferramenta
que cada resposta usou. O nome de uma pessoa, citado na ementa de uma resolução pública, foi trocado por `[nome omitido]`.

## Como funciona

```mermaid
flowchart LR
    pessoa([Pessoa]) --> agente["Agente<br/>&nbsp;LangChain e&nbsp;<br/>&nbsp;LangGraph&nbsp;"]
    agente <--> modelo[gemma4:e4b<br/>no Ollama]
    agente <--> memoria[(Memória<br/>SQLite)]
    agente -- ferramentas próprias, HTTP --> api["&nbsp;API do&nbsp;<br/>&nbsp;GraphRAG&nbsp;"]
    agente -- MCP --> mcp["&nbsp;Servidor&nbsp;<br/>MCP"]
    api --> banco[(Grafo e vetores<br/>das normas)]
    mcp --> banco
    agente --> guardas[Guardas<br/>CPF e aviso] --> pessoa
```

| Parte | O que faz | Onde |
|---|---|---|
| Prompt | português, cita a norma, separa a regra de hoje da futura e respeita a hierarquia dos documentos (lei, conselho, colegiado, site) | [`agente/prompt.py`](agente/prompt.py) |
| Ferramentas próprias | `buscar_normas` procura trechos de normas; `normas_pendentes` lista o que já foi publicado e ainda não entrou na base. Erro de rede vira resposta, e a conversa continua | [`agente/ferramentas.py`](agente/ferramentas.py) |
| Ferramentas do MCP | consultas ao grafo: quem revoga, quem cita, o que vale numa data | [`agente/montar.py`](agente/montar.py) |
| Memória | com o mesmo nome, a conversa continua de onde parou | [`agente/memoria.py`](agente/memoria.py) |
| Guardas | o CPF sai mascarado, e toda resposta que cita norma ou prazo termina com o aviso | [`agente/guardas.py`](agente/guardas.py) |

O notebook é **gerado** dos módulos de `agente/` por `python -m agente.notebook`. Um teste falha se os dois se separarem.

## Como rodar

**No Colab:** abra pelo botão do topo, escolha um ambiente com GPU (Ambiente de execução > Alterar o tipo > T4) e rode as
células de cima a baixo. O modelo é baixado na primeira vez. O roteiro da última seção passa por todas as partes.

**No seu computador**, com Python 3.12 ou mais novo e o [Ollama](https://ollama.com) instalado:

```
ollama pull gemma4:e4b
pip install -r requirements-agente.txt
```

Ponha na variável de ambiente `GRAPHRAG_URL` o endereço do GraphRAG, que está na seção 3 do notebook, e rode:

```
python -c "import asyncio; from agente.montar import conversar; asyncio.run(conversar())"
```

**Os testes** não usam rede nem modelo: a API, o MCP e o Ollama são servidores de mentira.

```
pip install -r requirements-testes.txt
python -m pytest
```

## Limites

- **Depende de um servidor.** A busca e o grafo ficam no GraphRAG, um projeto à parte que eu mantenho e que ainda não tem o
  código aberto. Com ele fora do ar, a conversa não abre, e resta a gravada. A consulta é aberta, com limite de uso.
- **O modelo é pequeno e erra.** Confira a norma citada antes de usar a resposta.
- **A base tem data.** O que saiu depois da última carga aparece em `normas_pendentes`, só com a ementa e o link.
- **Não é um canal oficial da UFPR.**

## De onde veio

Projeto final da disciplina de LangChain e LangGraph da Especialização em IA Generativa da UFPR. O código é mantido junto
com o GraphRAG e copiado para cá por um comando.

Autor: [Lucas Martins Sorrentino](https://github.com/lucasmsorrentino). Licença [MIT](LICENSE).
