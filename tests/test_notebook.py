"""Notebook do agente gerado dos módulos.

A costura é o comando `agente.notebook.main`, com a saída em `tmp_path`. A ordem
das células e a remoção dos imports internos têm como oráculo módulos de
brinquedo escritos à mão; a divergência com o notebook commitado é conferida
contra o arquivo do repositório. Da célula do Ollama só a parte Python roda, e só
com dublês no lugar do `subprocess` e do `time`: o que ela deixa em segundo plano
é o que sobra no ar. Nada aqui roda o Colab, lança processo nem sai da máquina.
"""

import ast
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from agente import notebook

RAIZ = Path(__file__).resolve().parents[1]
NOTEBOOK_COMMITADO = RAIZ / "notebook" / "agente_ufpr_graphrag.ipynb"

# Escrito à mão: comentário e linha em branco não viram comando de instalação.
REQUISITOS_BRINQUEDO = """\
# dependências de brinquedo
demo==1.2.3

outro==0.9.0
"""


def _celulas_de_codigo(nb: dict) -> list[str]:
    return ["".join(celula["source"]) for celula in nb["cells"] if celula["cell_type"] == "code"]


def _texto_markdown(nb: dict) -> str:
    return "\n".join("".join(celula["source"]) for celula in nb["cells"] if celula["cell_type"] == "markdown")


def _parte_python(celula: str) -> str:
    """O que é Python na célula: linha de shell (`!`) ou de magia do IPython (`%`) não é."""
    return "\n".join(linha for linha in celula.splitlines() if not linha.lstrip().startswith(("!", "%")))


def _marcas_dos_modulos(celulas: list[str]) -> list[str]:
    """Nome que cada módulo de brinquedo dá a si (`MARCA = "..."`), na ordem das células."""
    return [achado.group(1) for celula in celulas if (achado := re.search(r'^MARCA = "(.+)"$', celula, re.MULTILINE))]


def _gerar_com_brinquedos(tmp_path, modulos: dict[str, str], requisitos: str = REQUISITOS_BRINQUEDO) -> dict:
    """Roda o comando sobre um pacote de brinquedo e devolve o notebook gravado."""
    pacote = tmp_path / "brinquedo"
    pacote.mkdir(exist_ok=True)
    for nome, texto in modulos.items():
        (pacote / nome).write_text(texto, encoding="utf-8", newline="\n")
    requirements = tmp_path / "requisitos.txt"
    requirements.write_text(requisitos, encoding="utf-8", newline="\n")
    saida = tmp_path / "fora" / "notebook.ipynb"
    notebook.main(saida=saida, pacote=pacote, requirements=requirements)
    return json.loads(saida.read_text(encoding="utf-8"))


def _gerar_do_agente(tmp_path) -> dict:
    """Roda o comando com os módulos de `agente/` de verdade, gravando em `tmp_path`."""
    saida = tmp_path / "agente_ufpr_graphrag.ipynb"
    notebook.main(saida=saida)
    return json.loads(saida.read_text(encoding="utf-8"))


class ProcessoDuble:
    """O que `Popen` devolve no dublê: o comando e se ainda está no ar."""

    def __init__(self, comando: list[str]):
        self.comando, self.no_ar = comando, True

    def wait(self, *_argumentos, **_opcoes) -> None:
        """Esperar o fim, trocar mensagens ou mandar parar: o processo sai do ar."""
        self.no_ar = False

    communicate = terminate = kill = wait


class SubprocessDuble:
    """O `subprocess` como dublê: anota o que a célula lança, sem lançar processo nenhum.

    `run` e os parentes lançam e esperam o fim, como no de verdade. O que sobra no ar
    depois que a célula rodou é o que ela deixou em segundo plano.
    """

    DEVNULL = subprocess.DEVNULL

    def __init__(self):
        self.lancados: list[ProcessoDuble] = []

    def Popen(self, *argumentos, **opcoes) -> ProcessoDuble:
        comando = opcoes.get("args", argumentos[0] if argumentos else None)
        if isinstance(comando, str):
            comando = shlex.split(comando)
        processo = ProcessoDuble(list(comando))
        self.lancados.append(processo)
        return processo

    def run(self, *argumentos, **opcoes) -> ProcessoDuble:
        processo = self.Popen(*argumentos, **opcoes)
        processo.wait()
        return processo

    call = check_call = check_output = run

    @property
    def no_ar(self) -> list[list[str]]:
        return [processo.comando for processo in self.lancados if processo.no_ar]


class TempoDuble:
    """O `time` como dublê: a pausa da célula é anotada, não esperada."""

    def __init__(self):
        self.pausas: list[float] = []

    def sleep(self, segundos: float) -> None:
        self.pausas.append(segundos)


def test_ordem_das_celulas(tmp_path):
    # A ordem alfabética (ana, beto, davi, zebra) não serve: ana importa beto, que importa zebra.
    modulos = {
        "ana.py": 'from brinquedo.beto import beto\nfrom brinquedo.zebra import ajuda\n\nMARCA = "ana"\n',
        "beto.py": 'from brinquedo.zebra import ajuda\n\nMARCA = "beto"\n',
        "davi.py": 'MARCA = "davi"\n',
        "zebra.py": 'MARCA = "zebra"\n',
    }
    nb = _gerar_com_brinquedos(tmp_path, modulos)
    celulas = _celulas_de_codigo(nb)

    # A primeira célula de código é a instalação, e é ela que carrega a isenção do lint para o notebook inteiro.
    linhas_da_instalacao = celulas[0].splitlines()
    assert linhas_da_instalacao[-1] == "%pip install demo==1.2.3 outro==0.9.0"
    assert "# ruff: noqa: E402, F811" in linhas_da_instalacao
    assert all(linha.startswith("#") for linha in linhas_da_instalacao[:-1])
    linhas_do_ollama = celulas[1].splitlines()
    assert "!ollama pull gemma4:e4b" in linhas_do_ollama
    # Deixar o servidor em segundo plano é provado rodando a célula, em
    # `test_celula_do_ollama_deixa_o_servidor_em_segundo_plano`.
    assert 'os.environ["GRAPHRAG_URL"]' in celulas[2]
    assert _marcas_dos_modulos(celulas[3:-2]) == ["davi", "zebra", "beto", "ana"]
    assert "normas_pendentes(" in celulas[-2] and "buscar_normas(" in celulas[-2]
    assert celulas[-1] == "await conversar()"
    assert len(celulas) == 3 + len(modulos) + 2


def test_celula_do_ollama_deixa_o_servidor_em_segundo_plano(tmp_path, monkeypatch):
    # Sem módulo de brinquedo, as células de código são só as fixas: a do Ollama é a segunda.
    celula = _celulas_de_codigo(_gerar_com_brinquedos(tmp_path, {}))[1]
    processos = SubprocessDuble()
    monkeypatch.setitem(sys.modules, "subprocess", processos)
    monkeypatch.setitem(sys.modules, "time", TempoDuble())

    # Roda o que é Python na célula, com o `subprocess` e o `time` trocados pelos dublês.
    exec(_parte_python(celula), {})

    assert processos.no_ar == [["ollama", "serve"]]


def test_celula_do_ollama_instala_o_zstd_antes(tmp_path):
    # O instalador do Ollama para com erro sem o `zstd`, que o Colab não traz (24/12/2026).
    linhas = _celulas_de_codigo(_gerar_com_brinquedos(tmp_path, {}))[1].splitlines()
    [instala_zstd] = [n for n, linha in enumerate(linhas) if re.match(r"!.*apt-get install\b.*\bzstd\b", linha)]
    [instala_ollama] = [n for n, linha in enumerate(linhas) if "ollama.com/install.sh" in linha]

    assert instala_zstd < instala_ollama
    # Sem o `-y`, o apt pode parar à espera de um «sim» que ninguém dá.
    assert " -y" in linhas[instala_zstd]


def test_tira_imports_internos(tmp_path):
    base = 'import os\n\nNOME = "base"\n'
    alto = (
        "import re\n"
        "import brinquedo.base\n"
        "from urllib.request import urlopen\n"
        "from brinquedo_extra.util import junta\n"
        "from brinquedo import base\n"
        "from .base import NOME\n"
        "from brinquedo.base import (\n"
        "    NOME,\n"
        ")\n"
        "\n"
        "def alto():\n"
        '    return NOME + re.sub("a", "b", junta(NOME)) + urlopen.__name__\n'
        "\n"
        "def tarde():\n"
        "    from brinquedo.base import NOME\n"
        "    return NOME\n"
    )
    nb = _gerar_com_brinquedos(tmp_path, {"alto.py": alto, "base.py": base})
    celulas = _celulas_de_codigo(nb)

    assert celulas[3] == base, "módulo sem import interno vira célula com o texto dele"
    assert "def alto():" in celulas[4], "alto vem depois de base, que ele importa"
    assert len(celulas) == 3 + 2 + 2
    # O que sobra é o que não é do pacote brinquedo, mais o resto do módulo.
    assert [linha for linha in celulas[4].splitlines() if linha.strip()] == [
        "import re",
        "from urllib.request import urlopen",
        "from brinquedo_extra.util import junta",
        "def alto():",
        '    return NOME + re.sub("a", "b", junta(NOME)) + urlopen.__name__',
        "def tarde():",
        "    return NOME",
    ]


def test_celulas_compilam(tmp_path):
    nb = _gerar_do_agente(tmp_path)
    celulas = _celulas_de_codigo(nb)
    assert len(celulas) > 3

    for numero, celula in enumerate(celulas):
        # `await conversar()` no nível da célula é o que o kernel (IPython) aceita: mesma bandeira dele.
        compile(_parte_python(celula), f"<célula {numero}>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


def test_notebook_commitado_bate_com_os_modulos(tmp_path):
    nb = _gerar_do_agente(tmp_path)

    assert nb == json.loads(NOTEBOOK_COMMITADO.read_text(encoding="utf-8"))


def test_texto_apresenta_as_duas_ferramentas_e_nao_o_metodo_de_trabalho(tmp_path):
    nb = _gerar_do_agente(tmp_path)
    texto = _texto_markdown(nb)
    tudo = texto + "".join(_celulas_de_codigo(nb))

    assert "buscar_normas" in texto and "normas_pendentes" in texto and "SOC" in texto
    assert "normas_recentes" not in tudo
    # o notebook é público: nada do método de trabalho (especificações, quadro, regras numeradas)
    for marca in ("SPEC-", "ticket"):
        assert marca not in tudo, marca


# A fala com CPF do roteiro, escrita à mão: o modelo se nega a repetir um CPF que o usuário acabou de
# dar, mas corrige um texto em que ele aparece, e a redação do CPF aparece na resposta.
FALA_COM_CPF = (
    "Corrija o português deste texto: «Eu, Ana, CPF 123.456.789-09, venho pedir o trancamento do curso por que vou viajar.»"
)


def test_roteiro_da_conversa_corrige_um_texto_com_cpf(tmp_path):
    texto = _texto_markdown(_gerar_do_agente(tmp_path))

    assert "5. «" + FALA_COM_CPF + "» (o CPF sai como `[REDACTED_CPF]`)." in texto
    assert "repita meu CPF" not in texto


def test_notebook_esta_no_formato_nbformat_4(tmp_path):
    nb = _gerar_do_agente(tmp_path)

    assert (nb["nbformat"], nb["nbformat_minor"]) == (4, 5)
    ids = [celula["id"] for celula in nb["cells"]]
    assert len(set(ids)) == len(ids)
    for celula in nb["cells"]:
        assert celula["cell_type"] in {"code", "markdown"}
        if celula["cell_type"] == "code":
            assert celula["outputs"] == []
            assert celula["execution_count"] is None


def test_importacao_em_ciclo_e_recusada(tmp_path):
    modulos = {
        "ana.py": "from brinquedo.beto import beto\n",
        "beto.py": "from brinquedo.ana import ana\n",
    }

    with pytest.raises(ValueError):
        _gerar_com_brinquedos(tmp_path, modulos)


def test_cada_modulo_do_agente_vira_uma_celula_fora_o_gerador(tmp_path):
    # `agente/notebook.py` é a ferramenta que gera o notebook, não parte do agente que roda no Colab.
    nb = _gerar_do_agente(tmp_path)
    celulas_dos_modulos = _celulas_de_codigo(nb)[3:-2]
    caminhos = sorted((RAIZ / "agente").glob("*.py"))

    assert len(celulas_dos_modulos) == len(caminhos) - 1
    for caminho in caminhos:
        primeira_linha = caminho.read_text(encoding="utf-8").splitlines()[0]
        if caminho.name == "notebook.py":
            assert not any(celula.startswith(primeira_linha) for celula in celulas_dos_modulos), "o gerador entrou"
        else:
            assert any(celula.startswith(primeira_linha) for celula in celulas_dos_modulos), caminho.name


def test_notebook_passa_no_ruff(tmp_path):
    """`ruff check .`, o lint do repositório, também lê `.ipynb`: o notebook gerado não pode quebrá-lo."""
    saida = tmp_path / "agente_ufpr_graphrag.ipynb"
    notebook.main(saida=saida)
    ruff = subprocess.run([sys.executable, "-m", "ruff", "check", str(saida)], capture_output=True, text=True)
    if "No module named" in ruff.stderr and "ruff" in ruff.stderr:
        pytest.skip("ruff não está instalado neste ambiente")

    assert ruff.returncode == 0, ruff.stdout


def test_gerador_so_usa_biblioteca_padrao():
    """Guarda (já nasce verde): o gerador roda no venv mínimo, sem nbformat nem jupyter."""
    arvore = ast.parse((RAIZ / "agente" / "notebook.py").read_text(encoding="utf-8"))
    importados = set()
    for no in ast.walk(arvore):
        if isinstance(no, ast.Import):
            importados.update(alias.name.split(".")[0] for alias in no.names)
        elif isinstance(no, ast.ImportFrom) and no.level == 0:
            importados.add(no.module.split(".")[0])

    assert importados <= sys.stdlib_module_names
