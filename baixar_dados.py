"""Baixa os dados oficiais usados no trabalho (INEP e IBGE).

Uso:  python baixar_dados.py

Os arquivos vão para data/raw/<fonte>/ (ignorado pelo git, ~400 MB).
Fontes (acessadas em 04/12/2026):
  - INEP, Indicadores Educacionais 2024, por escola
    https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais
      * Taxas de Rendimento (aprovação, reprovação, abandono) de 2024 e de 2023
      * TDI  - Taxa de Distorção Idade-Série
      * AFD  - Adequação da Formação Docente
      * ATU  - Média de Alunos por Turma
      * HAD  - Média de Horas-Aula Diárias
  - INEP, Microdados do Censo Escolar 2024 (cadastro e infraestrutura das escolas)
    https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/censo-escolar
  - IBGE/SIDRA, Tabela 5938 (PIB dos Municípios, 2023) e Tabela 4709 (população, Censo 2022)
    https://sidra.ibge.gov.br
"""
import io
import urllib.request
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent / "data" / "raw"
INEP_IND = "https://download.inep.gov.br/informacoes_estatisticas/indicadores_educacionais"
INDICADORES = ["tx_rend_escolas_2024", "tx_rend_escolas_2023", "TDI_2024_ESCOLAS", "AFD_2024_ESCOLAS",
               "ATU_2024_ESCOLAS", "HAD_2024_ESCOLAS"]
CENSO = "https://download.inep.gov.br/dados_abertos/microdados_censo_escolar_2024.zip"
SIDRA = {
    "pib.json": "https://apisidra.ibge.gov.br/values/t/5938/n6/all/v/37/p/2023?formato=json",
    "pop_censo2022.json": "https://apisidra.ibge.gov.br/values/t/4709/n6/all/v/93/p/2022?formato=json",
}


def baixar(url: str) -> bytes:
    print("baixando", url)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def extrair(conteudo: bytes, destino: Path, termina_com: tuple[str, ...]) -> None:
    """Extrai do zip só os arquivos cujo nome termina com um dos sufixos (sem subpastas)."""
    with zipfile.ZipFile(io.BytesIO(conteudo)) as z:
        for nome in z.namelist():
            if nome.endswith(termina_com):
                (destino / Path(nome).name).write_bytes(z.read(nome))


def main() -> None:
    for nome in INDICADORES:
        pasta = RAIZ / nome
        pasta.mkdir(parents=True, exist_ok=True)
        if not any(pasta.glob("*.xlsx")):
            ano = nome.split("_")[-1] if nome.startswith("tx") else nome.split("_")[1]
            extrair(baixar(f"{INEP_IND}/{ano}/{nome}.zip"), pasta, (".xlsx",))

    pasta = RAIZ / "censo2024"
    pasta.mkdir(parents=True, exist_ok=True)
    if not (pasta / "microdados_ed_basica_2024.csv").exists():
        extrair(baixar(CENSO), pasta, ("microdados_ed_basica_2024.csv", "Leia-me.pdf"))

    pasta = RAIZ / "ibge"
    pasta.mkdir(parents=True, exist_ok=True)
    for arquivo, url in SIDRA.items():
        if not (pasta / arquivo).exists():
            (pasta / arquivo).write_bytes(baixar(url))
    print("pronto:", RAIZ)


if __name__ == "__main__":
    main()
