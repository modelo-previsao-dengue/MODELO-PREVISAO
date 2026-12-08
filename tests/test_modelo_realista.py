"""Paridade do modelo realista com o TCC 2 (Tabelas 6 e 11)."""
import numpy as np
import pytest
from sklearn.metrics import f1_score, r2_score

import modelo_realista as mr


@pytest.fixture(scope="module")
def previsoes():
    return mr.previsoes_completas()


def test_203_atributos_e_269_arvores():
    m = mr.carregar()
    assert len(m.atributos) == 203
    assert m.n_arvores == 269


def test_r2_log_no_teste(previsoes):
    t = previsoes[previsoes["conjunto"] == "teste"]
    r2 = r2_score(np.log1p(t[mr.ALVO]), np.log1p(t["pred_notif"]))
    assert r2 == pytest.approx(0.8886, abs=0.0005)


def test_f1_macro_dos_alertas(previsoes):
    t = previsoes[previsoes["conjunto"] == "teste"]
    f1 = f1_score(t["real_risco"], t["pred_risco"], average="macro")
    assert f1 == pytest.approx(0.722, abs=0.002)


def test_nivel_real_igual_ao_rotulo_dos_splits():
    base = mr.carregar_splits()
    lim = mr.limiares(base[base["conjunto"] == "treino"])
    t = base[base["conjunto"] == "teste"]
    assert (mr.nivel(t[mr.ALVO], t["cod_mesorregiao"], lim) == t["risco_surto_t4"].to_numpy()).all()


def test_notificacoes_nao_e_sobrescrita():
    base = mr.carregar_splits()
    assert base["notificacoes"].notna().all()


def test_rotulos_sem_surto():
    for rotulos in (mr.RISCO, mr.RISCO_API):
        assert not any("surto" in r.lower() for r in rotulos.values())


def test_shap_igual_ao_slide_a6():
    s = mr.shap_top10()
    assert list(s["feature"][:3]) == ["notificacoes", "notificacoes_lag_1w", "week_of_year_cos"]
    assert s["shap_mean_abs"].iloc[0] == pytest.approx(1.129, abs=0.001)
