"""API por mesorregião com o modelo realista."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

import modelo_realista as mr
from api.main import app


@pytest.fixture(scope="module")
def cliente():
    with TestClient(app) as c:
        yield c


def test_raiz(cliente):
    r = cliente.get("/").json()
    assert "realista" in r["modelo"]
    assert r["mesorregioes"] == 137
    assert "muito_alto" in r["niveis_de_risco"].values()


def test_predict_df_2024_bate_com_o_modulo(cliente):
    r = cliente.get("/predict/5301", params={"ano": 2024})
    assert r.status_code == 200
    dados = r.json()
    assert dados and all(d["conjunto"] == "avaliacao" and d["uf"] == "DF" for d in dados)
    ref = mr.previsoes_completas()
    ref = ref[(ref["cod_mesorregiao"] == 5301) & (ref["ano"] == 2024)].sort_values("semana_epidemiologica")
    assert np.allclose([d["notificacoes_previstas"] for d in dados], ref["pred_notif"].round(1), atol=0.05)
    assert [d["risco_nivel"] for d in dados] == ref["pred_risco"].tolist()


def test_predict_404(cliente):
    r = cliente.get("/predict/9999")
    assert r.status_code == 404
    assert r.json()["detail"] == "mesorregião não encontrada"


def test_alerts_padrao_muito_alto(cliente):
    r = cliente.get("/alerts")
    assert r.status_code == 200
    assert all(a["risco"] == "muito_alto" for a in r.json())


def test_alerts_422(cliente):
    assert cliente.get("/alerts", params={"min_risk": 5}).status_code == 422


def test_mesorregioes_e_health(cliente):
    ms = cliente.get("/mesorregioes", params={"uf": "DF"}).json()
    assert [m["cod_mesorregiao"] for m in ms] == [5301]
    assert cliente.get("/health").json()["status"] == "ok"


def test_nenhuma_resposta_com_surto(cliente):
    textos = [cliente.get(u).text.lower() for u in ("/", "/alerts?min_risk=0", "/predict/3515", "/mesorregioes")]
    assert not any("surto" in t or "teste" in t for t in textos)


def test_predict_ano_de_treino_explica_o_periodo(cliente):
    r = cliente.get("/predict/5301", params={"ano": 2015})
    assert r.status_code == 404
    assert "conjunto=todos" in r.json()["detail"]
    r = cliente.get("/predict/5301", params={"ano": 2015, "conjunto": "todos"})
    assert r.status_code == 200 and r.json()[0]["conjunto"] == "treino"


def test_alerts_informa_o_conjunto(cliente):
    assert all(a["conjunto"] == "avaliacao" for a in cliente.get("/alerts").json())
