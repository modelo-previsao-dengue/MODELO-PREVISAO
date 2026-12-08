"""
API de previsão de notificações de dengue por mesorregião (modelo realista do TCC 2).

Serve o mesmo modelo do painel e dos testes de paridade (modelo_realista.py):
XGBoost da variante B, 203 atributos disponíveis na semana da previsão,
R² log 0,889 nas previsões de 2024–2026 (período avaliado, fora do treino). O nível de risco vem da regressão com
limiares P50/P75/P90 de cada mesorregião no treino (F1 macro 0,722).

Uso:
    python3 -m uvicorn api.main:app --port 8000
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Path as PathParam, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import modelo_realista as mr  # noqa: E402

ARQ_NOMES = RAIZ / "data" / "model_ready_v3" / "municipio_mesorregiao.csv"
ARQ_CACHE = RAIZ / "dashboard" / "data" / "predictions_realista.parquet"

UF = {
    11: "RO", 12: "AC", 13: "AM", 14: "RR", 15: "PA", 16: "AP", 17: "TO",
    21: "MA", 22: "PI", 23: "CE", 24: "RN", 25: "PB", 26: "PE", 27: "AL",
    28: "SE", 29: "BA", 31: "MG", 32: "ES", 33: "RJ", 35: "SP",
    41: "PR", 42: "SC", 43: "RS", 50: "MS", 51: "MT", 52: "GO", 53: "DF",
}

estado: dict = {}


def _carregar() -> None:
    """Calcula as previsões de todas as semanas uma vez, na inicialização."""
    if (mr.SPLITS / "train.parquet").exists():
        prev = mr.previsoes_completas().copy()
    else:
        prev = pd.read_parquet(ARQ_CACHE)
    prev["conjunto"] = prev["conjunto"].map({"teste": "avaliacao", "validação": "validacao", "treino": "treino"})
    prev["uf"] = (prev["cod_mesorregiao"] // 100).map(UF)
    nomes = {}
    if ARQ_NOMES.exists():
        tab = pd.read_csv(ARQ_NOMES).drop_duplicates("cod_mesorregiao")
        nomes = dict(zip(tab["cod_mesorregiao"], tab["nome_mesorregiao"]))
    prev["nome"] = prev["cod_mesorregiao"].map(nomes).fillna("")
    estado["prev"] = prev


@asynccontextmanager
async def ciclo(_app: FastAPI):
    _carregar()
    yield


app = FastAPI(
    title="DengueCast API",
    description="Previsão de notificações de dengue 4 semanas à frente e nível de risco, "
                "por mesorregião, com o modelo realista do TCC 2.",
    version="2.0.0",
    lifespan=ciclo,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])

Conjunto = Literal["avaliacao", "validacao", "treino", "todos"]


class Previsao(BaseModel):
    cod_mesorregiao: int
    mesorregiao: str
    uf: str
    ano: int
    semana_epidemiologica: int
    notificacoes_previstas: float
    notificacoes_reais: float
    risco: str
    risco_nivel: int
    risco_cor: str
    conjunto: str


class Alerta(BaseModel):
    cod_mesorregiao: int
    mesorregiao: str
    uf: str
    ano: int
    semana_epidemiologica: int
    notificacoes_previstas: float
    risco: str
    risco_nivel: int
    limiar_muito_alto: float
    conjunto: str


class Mesorregiao(BaseModel):
    cod_mesorregiao: int
    mesorregiao: str
    uf: str
    media_notificacoes_2024_2026: float
    max_notificacoes_2024_2026: float


def _linha_previsao(r) -> Previsao:
    n = int(r.pred_risco)
    return Previsao(
        cod_mesorregiao=int(r.cod_mesorregiao), mesorregiao=r.nome, uf=r.uf or "",
        ano=int(r.ano), semana_epidemiologica=int(r.semana_epidemiologica),
        notificacoes_previstas=round(float(r.pred_notif), 1),
        notificacoes_reais=float(getattr(r, mr.ALVO)),
        risco=mr.RISCO_API[n], risco_nivel=n, risco_cor=mr.RISCO_COR[n], conjunto=r.conjunto,
    )


@app.get("/")
def raiz():
    prev = estado["prev"]
    return {
        "servico": "DengueCast API",
        "modelo": "realista (XGBoost, variante B, 203 atributos)",
        "metricas_2024_2026": {"R2_log": mr.METRICAS_TCC["R2_log"],
                           "F1_macro_alertas": mr.METRICAS_TCC["F1_macro_alertas"]},
        "periodos": {"treino": "2001–2022", "validacao": "2023", "avaliacao": "2024–2026"},
        "niveis_de_risco": mr.RISCO_API,
        "mesorregioes": int(prev["cod_mesorregiao"].nunique()),
    }


@app.get("/predict/{cod_mesorregiao}", response_model=list[Previsao])
def prever(
    cod_mesorregiao: int = PathParam(..., description="Código IBGE da mesorregião (4 dígitos, ex.: 5301 = DF)"),
    ano: Optional[int] = None,
    semana: Optional[int] = Query(None, ge=1, le=53),
    conjunto: Conjunto = Query("avaliacao", description="Período: avaliacao (2024–2026, padrão), validacao (2023), treino (2001–2022) ou todos"),
):
    prev = estado["prev"]
    sub = prev[prev["cod_mesorregiao"] == cod_mesorregiao]
    if sub.empty:
        raise HTTPException(404, "mesorregião não encontrada")
    if conjunto != "todos":
        sub = sub[sub["conjunto"] == conjunto]
    if ano is not None:
        sub = sub[sub["ano"] == ano]
    if semana is not None:
        sub = sub[sub["semana_epidemiologica"] == semana]
    if sub.empty:
        raise HTTPException(404, "sem dados para esse filtro; o período padrão é 2024–2026 (avaliacao). "
                                 "Para outros anos, use conjunto=todos")
    sub = sub.sort_values(["ano", "semana_epidemiologica"])
    return [_linha_previsao(r) for r in sub.itertuples(index=False)]


@app.get("/alerts", response_model=list[Alerta])
def alertas(
    min_risk: int = Query(3, ge=0, le=3, description="Nível mínimo: 0 baixo, 1 moderado, 2 alto, 3 muito alto (padrão)"),
    ano: Optional[int] = None,
    uf: Optional[str] = None,
    limit: int = Query(100, ge=1, le=1000),
):
    """Mesorregiões em alerta na última semana com dados de 2024–2026 (ou do `ano` informado).

    O campo `conjunto` indica se a semana é do período avaliado (previsão fora do treino) ou de treino/validação (ajuste).
    """
    prev = estado["prev"]
    sub = prev[prev["conjunto"] == "avaliacao"] if ano is None else prev[prev["ano"] == ano]
    if uf:
        sub = sub[sub["uf"] == uf.upper()]
    if sub.empty:
        return []
    ultima = sub.sort_values(["ano", "semana_epidemiologica"]).groupby("cod_mesorregiao").tail(1)
    alto = ultima[ultima["pred_risco"] >= min_risk].nlargest(limit, "pred_notif")
    return [Alerta(
        cod_mesorregiao=int(r.cod_mesorregiao), mesorregiao=r.nome, uf=r.uf or "",
        ano=int(r.ano), semana_epidemiologica=int(r.semana_epidemiologica),
        notificacoes_previstas=round(float(r.pred_notif), 1),
        risco=mr.RISCO_API[int(r.pred_risco)], risco_nivel=int(r.pred_risco),
        limiar_muito_alto=round(float(r.p90), 1), conjunto=r.conjunto,
    ) for r in alto.itertuples(index=False)]


@app.get("/mesorregioes", response_model=list[Mesorregiao])
def mesorregioes(uf: Optional[str] = None, limit: int = Query(137, ge=1, le=137)):
    prev = estado["prev"]
    t = prev[prev["conjunto"] == "avaliacao"]
    if uf:
        t = t[t["uf"] == uf.upper()]
    est = (t.groupby(["cod_mesorregiao", "nome", "uf"])[mr.ALVO]
           .agg(["mean", "max"]).reset_index().nlargest(limit, "max"))
    return [Mesorregiao(cod_mesorregiao=int(r.cod_mesorregiao), mesorregiao=r.nome, uf=r.uf or "",
                        media_notificacoes_2024_2026=round(float(r.mean), 1),
                        max_notificacoes_2024_2026=float(r.max)) for r in est.itertuples(index=False)]


@app.get("/health")
def saude():
    return {"status": "ok", "modelo": "realista", "linhas": int(len(estado.get("prev", [])))}
