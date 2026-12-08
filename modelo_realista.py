"""Modelo realista do TCC 2: ponto único de carga para o painel e a API.

O modelo realista é o XGBoost da variante B (série longa, treino 2001–2022) com os
203 atributos disponíveis na semana da previsão (sem os 61 atributos do SINAN que
dependem da consolidação da ficha). É o resultado principal do TCC:
R² log 0,8886 no teste (2024–2026) e F1 macro 0,722 nos alertas por limiares.

Pontos que não podem mudar sem quebrar a paridade com o TCC:
- o arquivo do modelo foi treinado sem nomes de colunas, então os atributos são
  passados na ordem de `features_usadas` do relatório 58;
- a previsão usa `best_iteration + 1` árvores (269);
- a coluna `notificacoes` (contagem da semana t) já está nos splits e é atributo
  do modelo: nunca sobrescrevê-la;
- os limiares de risco são P50/P75/P90 de `notificacoes_t4` por mesorregião,
  calculados só no treino (mesma regra de scripts/61_classificacao_completa.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

RAIZ = Path(__file__).resolve().parent
DADOS = RAIZ / "data" / "model_ready_v4"
SPLITS = DADOS / "splits_b"
ARQ_MODELO = RAIZ / "models" / "regression_v4" / "xgb_B_realista.json"
ARQ_REL58 = DADOS / "58_vazamento_temporal_report.json"
ARQ_INTEGRADO = DADOS / "integrated_mesorregiao_v4.parquet"

CHAVES = ["cod_mesorregiao", "ano", "semana_epidemiologica"]
ALVO = "notificacoes_t4"

RISCO = {0: "Baixo", 1: "Moderado", 2: "Alto", 3: "Muito alto"}
RISCO_API = {0: "baixo", 1: "moderado", 2: "alto", 3: "muito_alto"}
RISCO_COR = {0: "#22c55e", 1: "#eab308", 2: "#f97316", 3: "#ef4444"}
CONJUNTOS = {"train": "treino", "val": "validação", "test": "teste"}

# Números do TCC (Tabelas 6 e 11), para exibição e para os testes de paridade.
METRICAS_TCC = {"R2_log": 0.889, "R2": 0.395, "MAE": 250, "F1_macro_alertas": 0.722}


@dataclass(frozen=True)
class Modelo:
    booster: xgb.Booster
    atributos: tuple[str, ...]
    n_arvores: int


@lru_cache(maxsize=1)
def carregar() -> Modelo:
    """Carrega o booster, a lista ordenada de atributos e o número de árvores."""
    rel = json.loads(ARQ_REL58.read_text())
    atributos = tuple(rel["cenarios"]["realista"]["features_usadas"])
    booster = xgb.Booster()
    booster.load_model(str(ARQ_MODELO))
    best = booster.attributes().get("best_iteration")
    if best is None:
        raise RuntimeError("Modelo realista sem best_iteration salvo.")
    if len(atributos) != 203:
        raise RuntimeError(f"Esperados 203 atributos, encontrados {len(atributos)}.")
    return Modelo(booster=booster, atributos=atributos, n_arvores=int(best) + 1)


def adicionar_notificacoes(df: pd.DataFrame) -> pd.DataFrame:
    """Preenche `notificacoes` só se a coluna faltar (nos splits da variante B ela já existe)."""
    if "notificacoes" in df.columns:
        return df
    base = pd.read_parquet(ARQ_INTEGRADO, columns=CHAVES + ["notificacoes"])
    return df.merge(base, on=CHAVES, how="left")


def carregar_splits() -> pd.DataFrame:
    """Treino, validação e teste da variante B num só DataFrame, com a coluna `conjunto`."""
    partes = []
    for nome, rotulo in CONJUNTOS.items():
        df = pd.read_parquet(SPLITS / f"{nome}.parquet")
        df["conjunto"] = rotulo
        partes.append(adicionar_notificacoes(df))
    return pd.concat(partes, ignore_index=True)


def limiares(treino: pd.DataFrame) -> pd.DataFrame:
    """P50, P75 e P90 de `notificacoes_t4` por mesorregião, só no treino."""
    lim = treino.groupby("cod_mesorregiao")[ALVO].quantile([0.50, 0.75, 0.90]).unstack()
    lim.columns = ["p50", "p75", "p90"]
    return lim


def nivel(valores, mesorregioes, lim: pd.DataFrame) -> np.ndarray:
    """Converte notificações (previstas ou reais) em nível de risco 0–3."""
    tab = lim.reindex(np.asarray(mesorregioes))
    v = np.asarray(valores, dtype=float)
    risco = np.zeros(len(v), dtype=int)
    risco[v > tab["p50"].to_numpy()] = 1
    risco[v > tab["p75"].to_numpy()] = 2
    risco[v > tab["p90"].to_numpy()] = 3
    return risco


def prever(df: pd.DataFrame, lim: pd.DataFrame, modelo: Modelo | None = None) -> pd.DataFrame:
    """Previsão do modelo realista: notificações em t+4 e nível de risco.

    Devolve um DataFrame com as chaves, `pred_notif` (escala original, >= 0) e `pred_risco`.
    """
    modelo = modelo or carregar()
    faltando = [a for a in modelo.atributos if a not in df.columns]
    if faltando:
        raise KeyError(f"Faltam {len(faltando)} atributos do modelo realista, ex.: {faltando[:5]}")
    matriz = xgb.DMatrix(df[list(modelo.atributos)].to_numpy())
    pred_log = modelo.booster.predict(matriz, iteration_range=(0, modelo.n_arvores))
    pred = np.maximum(np.expm1(pred_log), 0)
    out = df[CHAVES].copy()
    out["pred_notif"] = pred
    out["pred_risco"] = nivel(pred, df["cod_mesorregiao"], lim)
    return out


def shap_top10() -> pd.DataFrame:
    """Importância SHAP do modelo realista, da mesma fonte do slide A6 do TCC."""
    rel = json.loads(ARQ_REL58.read_text())
    return pd.DataFrame(rel["cenarios"]["realista"]["shap_top10"])


@lru_cache(maxsize=1)
def previsoes_completas() -> pd.DataFrame:
    """Todas as linhas da variante B com previsão, nível previsto e nível real."""
    base = carregar_splits()
    lim = limiares(base[base["conjunto"] == "treino"])
    pred = prever(base, lim)
    out = base[CHAVES + ["conjunto", "notificacoes", ALVO]].copy()
    out["pred_notif"] = pred["pred_notif"].to_numpy()
    out["pred_risco"] = pred["pred_risco"].to_numpy()
    out["real_risco"] = nivel(base[ALVO], base["cod_mesorregiao"], lim)
    lim_cols = lim.reindex(base["cod_mesorregiao"].to_numpy())
    for c in ("p50", "p75", "p90"):
        out[c] = lim_cols[c].to_numpy()
    return out
