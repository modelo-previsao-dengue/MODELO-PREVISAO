#!/usr/bin/env python3
"""Gera dashboard/data/predictions_realista.parquet (modo cache do painel, sem os splits).

Usa o mesmo modulo do painel e da API (modelo_realista.py).
Uso: python3 scripts/gerar_cache_painel.py
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import modelo_realista as mr  # noqa: E402

saida = RAIZ / "dashboard" / "data" / "predictions_realista.parquet"
mr.previsoes_completas().to_parquet(saida, index=False)
print(f"ok: {saida} ({saida.stat().st_size / 1e6:.1f} MB)")
