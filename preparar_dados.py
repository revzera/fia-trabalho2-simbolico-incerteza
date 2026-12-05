"""Monta a base analítica: uma linha por escola PÚBLICA de ensino médio (Brasil, 2024).

Uso:  python preparar_dados.py      (depois de baixar_dados.py)
Saída: data/processed/escolas_em_2024.csv

Pergunta prática: "no início do ano letivo de 2024, dá para prever se a escola
terá ABANDONO ALTO no ensino médio ao fim do ano?"

Por isso todos os atributos são conhecidos no começo do ano:
  - abandono de 2023 (divulgado pelo INEP antes do ano de 2024 terminar);
  - dados do Censo Escolar 2024 (data de referência: última quarta-feira de maio);
  - indicadores de 2024 calculados a partir da matrícula do Censo (TDI, AFD, ATU, HAD);
  - PIB per capita do município (IBGE).
O alvo (taxa de abandono 2024) só é conhecido depois do fim do ano letivo.
"""
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

RAIZ = Path(__file__).resolve().parent
RAW = RAIZ / "data" / "raw"
SAIDA = RAIZ / "data" / "processed" / "escolas_em_2024.csv"

CORTE_ALTO = 5.0        # % de abandono no EM acima do qual a escola é "abandono alto"
MIN_MATRICULAS = 30     # escolas com menos alunos no EM têm taxas muito instáveis


def ler_planilha_inep(caminho: Path) -> pd.DataFrame:
    """As planilhas do INEP têm ~9 linhas de título; o cabeçalho real começa em NU_ANO_CENSO."""
    linhas = openpyxl.load_workbook(caminho, read_only=True).active.iter_rows(values_only=True)
    for linha in linhas:
        if linha and linha[0] == "NU_ANO_CENSO":
            cabecalho = list(linha)
            break
    dados = [l for l in linhas if l and isinstance(l[0], (int, float))]
    return pd.DataFrame(dados, columns=cabecalho)


def numero(serie: pd.Series) -> pd.Series:
    """O INEP usa '--' para 'não se aplica'."""
    return pd.to_numeric(serie, errors="coerce")


def indicador(arquivo: str, coluna: str, nome: str) -> pd.DataFrame:
    df = ler_planilha_inep(next((RAW / arquivo).glob("*.xlsx")))
    return pd.DataFrame({"CO_ENTIDADE": df["CO_ENTIDADE"], nome: numero(df[coluna])})


def main() -> None:
    print("lendo taxas de rendimento 2024...")
    rend = ler_planilha_inep(next((RAW / "tx_rend_escolas_2024").glob("*.xlsx")))
    base = pd.DataFrame({
        "CO_ENTIDADE": rend["CO_ENTIDADE"],
        "NO_ENTIDADE": rend["NO_ENTIDADE"],
        "CO_MUNICIPIO": rend["CO_MUNICIPIO"],
        "NO_MUNICIPIO": rend["NO_MUNICIPIO"],
        "SG_UF": rend["SG_UF"],
        "regiao": rend["NO_REGIAO"],
        "localizacao": rend["NO_CATEGORIA"],
        "dependencia": rend["NO_DEPENDENCIA"],
        "abandono": numero(rend["3_CAT_MED"]),          # alvo contínuo (%)
        "reprovacao": numero(rend["2_CAT_MED"]),        # só descritivo (não é atributo)
    })
    base = base[base["abandono"].notna() & (base["dependencia"] != "Privada")]

    print("lendo indicadores (2023, TDI, AFD, ATU, HAD)...")
    for arq, col, nome in [
        ("tx_rend_escolas_2023", "3_CAT_MED", "abandono_2023"),
        ("TDI_2024_ESCOLAS", "MED_CAT_0", "distorcao"),        # % alunos com 2+ anos de atraso
        ("AFD_2024_ESCOLAS", "MED_CAT_1", "formacao_adequada"),  # % docentes do grupo 1
        ("ATU_2024_ESCOLAS", "MED_CAT_0", "alunos_turma"),
        ("HAD_2024_ESCOLAS", "MED_CAT_0", "horas_aula"),
    ]:
        base = base.merge(indicador(arq, col, nome), on="CO_ENTIDADE", how="left")

    print("lendo Censo Escolar 2024...")
    censo = pd.read_csv(
        RAW / "censo2024" / "microdados_ed_basica_2024.csv", sep=";", encoding="latin1",
        usecols=["CO_ENTIDADE", "QT_MAT_BAS", "QT_MAT_BAS_N", "QT_MAT_MED", "QT_MAT_MED_INT",
                 "IN_EJA", "IN_INTERNET_ALUNOS", "IN_BIBLIOTECA", "IN_LABORATORIO_CIENCIAS"],
        low_memory=False,
    )
    base = base.merge(censo, on="CO_ENTIDADE", how="left")
    base["pct_noturno"] = 100 * base["QT_MAT_BAS_N"] / base["QT_MAT_BAS"]
    base["pct_integral"] = 100 * base["QT_MAT_MED_INT"] / base["QT_MAT_MED"]
    base = base.rename(columns={"QT_MAT_MED": "matriculas_em", "IN_EJA": "oferece_eja",
                                "IN_INTERNET_ALUNOS": "internet_alunos",
                                "IN_BIBLIOTECA": "biblioteca",
                                "IN_LABORATORIO_CIENCIAS": "lab_ciencias"})

    print("lendo IBGE...")
    pib = pd.read_json(RAW / "ibge" / "pib.json").iloc[1:]
    pop = pd.read_json(RAW / "ibge" / "pop_censo2022.json").iloc[1:]
    mun = pd.DataFrame({"CO_MUNICIPIO": pib["D1C"].astype(int), "pib_mil": numero(pib["V"])}).merge(
        pd.DataFrame({"CO_MUNICIPIO": pop["D1C"].astype(int), "populacao": numero(pop["V"])}))
    mun["pib_per_capita"] = mun["pib_mil"] * 1000 / mun["populacao"]
    base = base.merge(mun[["CO_MUNICIPIO", "pib_per_capita", "populacao"]], on="CO_MUNICIPIO", how="left")

    # ---- filtros -----------------------------------------------------------------
    n0 = len(base)
    base = base[base["matriculas_em"] >= MIN_MATRICULAS]
    n1 = len(base)
    obrig = ["abandono_2023", "distorcao", "formacao_adequada", "alunos_turma", "horas_aula",
             "pct_noturno", "pct_integral", "pib_per_capita"]
    base = base.dropna(subset=obrig)
    print(f"escolas públicas com EM: {n0}; com >= {MIN_MATRICULAS} matrículas: {n1}; "
          f"sem dados faltantes: {len(base)}")

    # ---- versões discretas (interpretáveis) para árvore, Bayes e rede -------------
    base["abandono_alto"] = (base["abandono"] > CORTE_ALTO).astype(int)              # ALVO
    base["abandono_ant"] = np.where(base["abandono_2023"] > CORTE_ALTO, "alto", "baixo")
    base["distorcao_cat"] = pd.cut(base["distorcao"], [-0.1, 15, 30, 100.1],
                                   labels=["baixa", "media", "alta"]).astype(str)
    base["noturno_cat"] = pd.cut(base["pct_noturno"], [-0.1, 0, 25, 100.1],
                                 labels=["nenhum", "ate25", "mais25"]).astype(str)
    base["integral"] = np.where(base["pct_integral"] >= 50, "sim", "nao")
    base["eja"] = np.where(base["oferece_eja"] == 1, "sim", "nao")
    base["regiao"] = base["regiao"].str.strip()

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(SAIDA, index=False)
    print("salvo:", SAIDA, base.shape, "| fração abandono_alto =", round(base["abandono_alto"].mean(), 3))


if __name__ == "__main__":
    main()
