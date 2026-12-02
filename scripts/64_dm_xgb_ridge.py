#!/usr/bin/env python3
"""v4-64: Diebold-Mariano semanal e bootstrap em blocos, XGBoost realista x Ridge autorregressivo.

Mesmas features realistas, mesmo treino (variante B) e mesmo teste (2024-2026) dos
scripts 59 (Ridge) e 62 (DM). Escala log, h=4. Positivo = XGBoost melhor que o Ridge.
"""

import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score

SCRIPTS = Path(__file__).resolve().parent


def _carregar(nome, arquivo):
    spec = importlib.util.spec_from_file_location(nome, SCRIPTS / arquivo)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dm = _carregar("dm62", "62_dm_clima.py")
base = _carregar("base59", "59_baselines_avancados.py")


def main():
    t0 = time.time()
    print("=" * 60)
    print("  v4-64: DM + Bootstrap - XGBoost realista vs Ridge autorregressivo")
    print("=" * 60)

    train, val, test = dm.load_splits()
    dm.add_notificacoes(train, val, test)
    features = dm.get_realista_features()

    pred_xgb, r2_xgb = dm.train_and_predict(train, val, test, features, "xgboost_realista")
    pred_ridge, m_ridge, _, alpha = base.ridge_ar(train, val, test, features)

    y_log = np.log1p(test[dm.TARGET].values)
    r2_ridge = round(r2_score(y_log, np.log1p(np.maximum(pred_ridge, 0))), 4)

    report = {
        "xgboost_realista": {"R2_log": r2_xgb},
        "ridge_ar": {"R2_log": r2_ridge, "alpha": alpha},
        "delta_R2_log_xgb_menos_ridge": round(r2_xgb - r2_ridge, 4),
        "dm_pointwise": dm.dm_pointwise(test[dm.TARGET].values, pred_xgb, pred_ridge, h=4),
        "dm_weekly_aggregate": dm.dm_weekly_aggregate(test, pred_xgb, pred_ridge, h=4),
        "bootstrap_blocos": dm.block_bootstrap(test, pred_xgb, pred_ridge, n_boot=5000),
    }
    wk = report["dm_weekly_aggregate"]
    print(f"\nDelta R2_log (XGB - Ridge) = {report['delta_R2_log_xgb_menos_ridge']}")
    print(f"DM semanal = {wk['DM_stat']} | p = {wk['p_value_str']} | n_semanas = {wk['n_semanas']}")
    d = report["bootstrap_blocos"]["delta_R2_log"]
    print(f"Bootstrap: {d['mean']} [{d['ci_95'][0]}, {d['ci_95'][1]}] | {d['pct_positivo']}% positivo")

    report["tempo_total_s"] = round(time.time() - t0, 1)
    out = dm.DATA_DIR / "64_dm_xgb_ridge_report.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, cls=dm.NumpyEncoder)
    print(f"\nReport: {out}")


if __name__ == "__main__":
    main()
