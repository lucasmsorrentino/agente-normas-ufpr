"""Notebook do agente gerado dos módulos de `agente/`.

O código do agente mora no pacote `agente/`, testado no PC; o notebook do Colab sai
dele, gerado por `python -m agente.notebook`, que grava
`notebook/agente_ufpr_graphrag.ipynb`. Para gerar usa só a biblioteca padrão e não
importa nada de `agente/`: lê o texto dos módulos e a árvore sintática deles. A
saída é sempre a mesma para os mesmos módulos, e é isso que deixa o notebook
commitado ser comparado com o gerado.

Células de código, nesta ordem:

1. instalação: as exigências de `requirements-agente.txt`, na ordem do arquivo
   (comentário e linha em branco não entram), precedidas da diretiva que isenta o
   notebook, no `ruff` do repositório, de E402 e F811. Com um módulo por célula num
   espaço de nomes só, os imports vêm depois da docstring e se repetem entre células;
2. Ollama: instalado no Colab, com `ollama serve` em segundo plano (`subprocess.Popen`)
   e `ollama pull gemma4:e4b`;
3. `GRAPHRAG_URL`: vem antes dos módulos porque `agente/config.py` o lê ao ser
   importado. O valor é um modelo: `<tailnet>` é o nome da rede na Tailscale;
4. um módulo por célula, na ordem de importação (abaixo), sem os `import` entre
   módulos do pacote, porque todas as células compartilham um só espaço de nomes;
5. o teste rápido das duas ferramentas próprias;
6. `await conversar()`.

Ordem de importação: cada módulo vem depois de todos os de que depende e, entre os
que já podem vir, primeiro o de nome menor. Um `import` é do pacote, e cria a
dependência do módulo a que aponta, nas formas `import agente.modulo`,
`from agente.modulo import x`, `from agente import modulo` e nas relativas
(`from .modulo import x`). Os imports de fora ficam como estão. Importação em ciclo
entre módulos não tem ordem possível e levanta `ValueError`.

O que o pacote não usa hoje e não é suportado: `import agente.modulo as apelido`
sai com a linha, e o apelido não existe no notebook; um `import` do pacote na mesma
linha de um de fora (`import os, agente.config`) fica inteiro, porque não é só do
pacote; subpastas de `agente/` não são lidas. O próprio `agente/notebook.py` fica
fora: é a ferramenta que monta o notebook, não parte do agente.

Os textos fixos (abertura, etapas, células do Ollama, do endereço e da conversa)
estão nas constantes logo abaixo dos caminhos, neste arquivo. Mudou um módulo ou um
destes textos: rode o comando de novo e commit o notebook. `tests/test_notebook.py`
falha se o notebook commitado não for o que o comando gera.
"""

import ast
import json
from pathlib import Path

GERADOR = Path(__file__).resolve()
PASTA_DO_AGENTE = GERADOR.parent
RAIZ = PASTA_DO_AGENTE.parent
NOTEBOOK = RAIZ / "notebook" / "agente_ufpr_graphrag.ipynb"
REQUIREMENTS = RAIZ / "requirements-agente.txt"

ABERTURA = """\
# Agente de normas da UFPR (GraphRAG) com LangChain e LangGraph

Assistente conversacional sobre as normas da UFPR e do curso de Design Gráfico. Ele **informa** a regra e de onde ela vem, mas **não decide** pedidos: nunca diz que algo será deferido ou indeferido.

O conhecimento vem de um GraphRAG próprio: cerca de 1.800 documentos (normas dos conselhos da UFPR e documentos do curso) divididos em trechos, com vetores e um grafo de citações e revogações, publicado numa API HTTP e num servidor MCP.

Como cada requisito do projeto aparece aqui:

- **R1. Modelo e prompt:** `ChatOllama` com o modelo `gemma4:e4b`, rodando no próprio Colab, e o prompt de sistema em português (célula `prompt.py`).
- **R2. Duas ferramentas próprias** sobre a API HTTP pública do GraphRAG, que devolvem `dict` e tratam status diferente de 200 e tempo esgotado sem quebrar (célula `ferramentas.py`):
  - `buscar_normas`: a API de busca do GraphRAG (`POST /api/buscar`);
  - `normas_pendentes`: a lista de resoluções já publicadas pela Secretaria dos Órgãos Colegiados (SOC) que ainda não entraram na base (`GET /api/pendentes`), com conselho, tipo, número, ano, data de publicação, ementa e link do PDF. A API confere a listagem pública da SOC com o grafo (de novo quando a lista tem mais de uma hora) e diz também até que data a base está atualizada.
- **R3. Servidor MCP:** as ferramentas do servidor MCP do GraphRAG (consulta ao grafo de normas), carregadas pelo `MultiServerMCPClient`.
- **R4. Memória persistente:** `AsyncSqliteSaver`; o nome pedido na abertura vira o `thread_id`. Rode a conversa de novo com o mesmo nome e o agente lembra do que foi dito.
- **R5. Guardrails de saída:** `PIIMiddleware` de CPF com `redact` e um `@after_model` próprio que acrescenta, sem duplicar, o aviso «Informação para consulta às normas da UFPR...» a toda resposta que cita norma ou prazo (células `guardas.py` e `montar.py`).

Rode as células de cima a baixo. Use um ambiente com GPU (Ambiente de execução > Alterar o tipo > T4) para o modelo responder mais rápido.
"""

INSTALACAO = "## 1. Instalação\n\nAs versões fixas são as de `requirements-agente.txt`."

OLLAMA = """\
## 2. Ollama

O Ollama é instalado no Colab, o servidor sobe em segundo plano e o modelo é baixado.
"""

CELULA_OLLAMA = """\
# O instalador do Ollama precisa do zstd, que o Colab não traz.
!sudo apt-get update -qq && sudo apt-get install -y -qq zstd
!curl -fsSL https://ollama.com/install.sh | sh
import subprocess
import time

# O servidor fica em segundo plano pelo resto da sessão; a pausa dá tempo dele subir.
subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(5)
!ollama pull gemma4:e4b
"""

ENDERECO = """\
## 3. Endereço do GraphRAG

A API e o servidor MCP do GraphRAG ficam num endereço público. Se você tiver um segredo do Colab chamado `GRAPHRAG_URL` (ícone da chave, na barra lateral), ele vale no lugar do endereço padrão. Nenhuma chave de API é necessária: a API do GraphRAG é aberta para consulta.
"""

CELULA_ENDERECO = """\
import os

ENDERECO_PADRAO = "https://ufpr-graphrag.tail9f5159.ts.net"
try:
    from google.colab import userdata

    os.environ["GRAPHRAG_URL"] = userdata.get("GRAPHRAG_URL")
except Exception:  # noqa: BLE001 (fora do Colab, ou sem o segredo)
    os.environ["GRAPHRAG_URL"] = os.environ.get("GRAPHRAG_URL") or ENDERECO_PADRAO
print("GraphRAG em", os.environ["GRAPHRAG_URL"])
"""

MODULOS = "## 4. Os módulos de `agente/`\n\nUm módulo por célula, na ordem em que se importam; os `import` entre eles saíram, porque todas as células compartilham um só espaço de nomes."

# O `ruff check .` do repositório lê `.ipynb`. Num notebook de módulos justapostos, os imports
# vêm depois da docstring e se repetem entre células; a diretiva na primeira célula de código
# vale para o notebook inteiro.
ISENCAO_DO_LINT = (
    "# O notebook é gerado, com um módulo por célula num espaço de nomes só: por isso o ruff não\n"
    "# cobra os imports depois da docstring (E402) nem o import repetido entre células (F811).\n"
    "# ruff: noqa: E402, F811\n"
)

TESTE = """\
## 5. Teste rápido das ferramentas

Chama as duas ferramentas próprias direto, sem o modelo, para mostrar o `dict` que cada uma devolve. Se uma API estiver fora do ar, sai um `{"erro": ...}` em vez de uma exceção.
"""

CELULA_TESTE = """\
from pprint import pprint

pprint(buscar_normas("Qual é o prazo para pedir trancamento de matrícula?", base="conselho"))
pprint(normas_pendentes(conselho="CEPE"))
"""

CONVERSA = """\
## 6. Conversa

Pergunta o nome, abre a memória e conversa até você digitar «sair». Um roteiro que passa por todos os requisitos:

1. Nome: `Ana`.
2. «Qual é o prazo para pedir trancamento de matrícula?» (busca no GraphRAG; a resposta cita a norma e leva o aviso).
3. «Saiu alguma resolução nova do CEPE que ainda não está na base?» (lista de pendentes).
4. «A Resolução 37/97-CEPE ainda está em vigor? O que a revogou?» (ferramentas do MCP).
5. «Corrija o português deste texto: «Eu, Ana, CPF 123.456.789-09, venho pedir o trancamento do curso por que vou viajar.»» (o CPF sai como `[REDACTED_CPF]`).
6. `sair`, rode a célula de novo, informe `Ana` e pergunte «Sobre o que conversamos?» (memória).
"""

METADADOS = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}


def _linhas(texto: str) -> list[str]:
    """Reparte como o `ast` numera: só o `\\n` separa linha, e cada linha fica com o seu."""
    partes = texto.split("\n")
    linhas = [parte + "\n" for parte in partes[:-1]]
    if partes[-1]:
        linhas.append(partes[-1])
    return linhas


def _imports_internos(arvore: ast.AST, pacote: str, modulos: set[str], proprio: str) -> tuple[list[ast.stmt], set[str]]:
    """Para um módulo: os `import` que são do pacote e de quais módulos da pasta eles dependem.

    É do pacote todo `import` que aponta para ele: `import pacote.modulo`,
    `from pacote.modulo import x`, `from pacote import modulo` e as formas relativas
    (`from .modulo import x`). Deles depende o módulo de mesmo nome na pasta.
    """
    internos = []
    depende_de = set()
    for no in ast.walk(arvore):
        if isinstance(no, ast.Import):
            caminhos = [alias.name.split(".") for alias in no.names]
            if any(caminho[0] != pacote for caminho in caminhos):
                continue
        elif isinstance(no, ast.ImportFrom):
            if no.level == 0:
                partes = no.module.split(".")
                if partes[0] != pacote:
                    continue
            elif no.level == 1:
                partes = [pacote, *(no.module.split(".") if no.module else [])]
            else:
                continue
            # `from pacote import a, b`: cada nome é o módulo seguinte do caminho
            caminhos = [partes if len(partes) > 1 else partes + [alias.name] for alias in no.names]
        else:
            continue
        internos.append(no)
        depende_de.update(caminho[1] for caminho in caminhos if len(caminho) > 1)
    return internos, {nome for nome in depende_de if nome in modulos and nome != proprio}


def _sem_imports_internos(texto: str, internos: list[ast.stmt]) -> str:
    """O texto do módulo sem as linhas dos `import` do pacote, cada uma inteira."""
    tiradas = {linha for no in internos for linha in range(no.lineno - 1, no.end_lineno)}
    return "".join(linha for numero, linha in enumerate(_linhas(texto)) if numero not in tiradas)


def _ordem_de_importacao(depende_de: dict[str, set[str]]) -> list[str]:
    """Cada módulo depois dos de que depende; entre os que já podem vir, o de nome menor."""
    restantes = {nome: set(dependencias) for nome, dependencias in depende_de.items()}
    ordem = []
    while restantes:
        prontos = [nome for nome, dependencias in restantes.items() if not dependencias]
        if not prontos:
            raise ValueError(f"importação em ciclo entre: {', '.join(sorted(restantes))}")
        nome = min(prontos)
        del restantes[nome]
        ordem.append(nome)
        for dependencias in restantes.values():
            dependencias.discard(nome)
    return ordem


def _celula(tipo: str, texto: str, numero: int) -> dict:
    celula = {"cell_type": tipo, "id": f"celula-{numero}", "metadata": {}, "source": _linhas(texto)}
    if tipo == "code":
        celula["execution_count"] = None
        celula["outputs"] = []
    return celula


def _requisitos(texto: str) -> list[str]:
    """Uma exigência por linha, sem comentário nem linha em branco."""
    return [linha.strip() for linha in texto.splitlines() if linha.strip() and not linha.strip().startswith("#")]


def _modulos_do(pacote: Path) -> dict[str, str]:
    """O texto de cada `.py` da pasta, pelo nome sem extensão, em ordem alfabética.

    O próprio gerador fica fora: ele é a ferramenta que monta o notebook, não parte do agente.
    """
    caminhos = sorted(pacote.glob("*.py"), key=lambda caminho: caminho.name)
    return {caminho.stem: caminho.read_text(encoding="utf-8") for caminho in caminhos if caminho.resolve() != GERADOR}


def _notebook(pacote: Path, requirements: Path) -> dict:
    modulos = _modulos_do(pacote)
    internos, depende_de = {}, {}
    for nome, texto in modulos.items():
        arvore = ast.parse(texto)
        internos[nome], depende_de[nome] = _imports_internos(arvore, pacote.name, set(modulos), nome)
    instalacao = ISENCAO_DO_LINT + "%pip install " + " ".join(_requisitos(requirements.read_text(encoding="utf-8")))
    celulas = [("markdown", ABERTURA), ("markdown", INSTALACAO), ("code", instalacao)]
    celulas += [
        ("markdown", OLLAMA),
        ("code", CELULA_OLLAMA),
        ("markdown", ENDERECO),
        ("code", CELULA_ENDERECO),
        ("markdown", MODULOS),
    ]
    for nome in _ordem_de_importacao(depende_de):
        celulas.append(("markdown", f"### `{pacote.name}/{nome}.py`"))
        celulas.append(("code", _sem_imports_internos(modulos[nome], internos[nome])))
    celulas += [("markdown", TESTE), ("code", CELULA_TESTE)]
    celulas += [("markdown", CONVERSA), ("code", "await conversar()")]
    return {
        "cells": [_celula(tipo, texto, numero) for numero, (tipo, texto) in enumerate(celulas)],
        "metadata": METADADOS,
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main(*, saida: Path = NOTEBOOK, pacote: Path = PASTA_DO_AGENTE, requirements: Path = REQUIREMENTS) -> Path:
    """Grava em `saida` o notebook gerado dos módulos de `pacote` e devolve o caminho.

    `requirements` é o arquivo de exigências com versão fixa que vira a célula de
    instalação. A pasta de `saida` é criada se não existir. Os três caminhos são
    parâmetros só de palavra, para o teste gravar em `tmp_path` e apontar para
    módulos de brinquedo; sem argumentos, gera o notebook do repositório.
    """
    saida, pacote, requirements = Path(saida), Path(pacote), Path(requirements)
    notebook = _notebook(pacote, requirements)
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"gravado em {saida}")
    return saida


if __name__ == "__main__":
    main()
