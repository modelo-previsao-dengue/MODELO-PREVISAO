# Guia de demonstração — TCC 2 (DengueCast)

Painel e API servem o **modelo realista** do TCC 2: XGBoost da variante B (série longa, treino 2001–2022),
com os 203 atributos disponíveis na semana da previsão. É o mesmo modelo dos slides:
R² log 0,889 nas previsões de 2024–2026 (período avaliado, fora do treino) e F1 macro 0,722 nos alertas de risco.

Os dois usam o módulo `modelo_realista.py`, e os testes em `tests/` garantem que reproduzem o TCC.

## 1. Subir o painel

```bash
cd ~/Documents/UnB/TCC/MODELO-PREVISAO
python3 -m streamlit run dashboard/app.py --server.port 8501
```

Abrir http://localhost:8501. A primeira carga leva alguns segundos (previsões de 180 mil semanas).

O que conferir:
- Barra lateral: cartão "Modelo realista · 203 atributos · R² log 0,889".
- Período padrão: **Previsões 2024–2026**, o período avaliado no TCC (semanas que o modelo não viu no treino). Os anos de treino aparecem marcados como "ajuste no treino".
- Níveis de risco: Baixo, Moderado, Alto e **Muito alto** (acima do P90 histórico da mesorregião).
- Aba "Análise": R² log 0,889, R² 0,395, MAE 250 e F1 0,722, calculados na hora sobre 2024–2026.

## 2. Subir a API

```bash
cd ~/Documents/UnB/TCC/MODELO-PREVISAO
python3 -m uvicorn api.main:app --port 8000
```

Documentação interativa (Swagger): http://localhost:8000/docs

```bash
# Informações do modelo
curl http://localhost:8000/

# Previsões do Distrito Federal (mesorregião 5301) em 2024
curl "http://localhost:8000/predict/5301?ano=2024"

# Uma semana específica da Metropolitana de São Paulo (3515)
curl "http://localhost:8000/predict/3515?ano=2024&semana=12"

# Mesorregiões em "muito alto" na última semana com dados (2026, semana 12)
curl "http://localhost:8000/alerts?limit=10"

# Alertas a partir de "alto" em Minas Gerais
curl "http://localhost:8000/alerts?uf=MG&min_risk=2"

# Lista das mesorregiões com estatísticas de 2024–2026
curl "http://localhost:8000/mesorregioes?uf=GO"
```

Códigos de mesorregião: 4 dígitos do IBGE (dois da UF + dois da mesorregião). Código inexistente → HTTP 404.

Produção: painel em https://modelo-previsao-ffqc3ugltpbxxeaa4mygvw.streamlit.app e API em https://denguecast-api.onrender.com/docs (planos gratuitos: o primeiro acesso depois de um tempo parado pode levar até 1 minuto).

Por padrão, `/predict` responde só o período avaliado (**2024–2026**, `conjunto=avaliacao`). Para anos de treino ou validação, use `conjunto=todos`
(ex.: `/predict/5301?ano=2015&conjunto=todos`); nesses anos a resposta é ajuste do modelo, não previsão.

## 3. Rodar os testes

```bash
cd ~/Documents/UnB/TCC/MODELO-PREVISAO
python3 -m pytest
```

Cobrem: paridade com o TCC (R² log 0,8886, F1 0,722, 203 atributos, 269 árvores, SHAP do slide A6),
o painel abrindo em todas as abas sem "Surto", e todos os endpoints da API.

## 4. Roteiro de demonstração (3 min)

1. **Painel, aba "Painel"**: mapa de risco da última semana com dados e as mesorregiões em "Muito alto".
2. **Aba "Regiões"**: escolher "Distrito Federal (DF)"; mostrar real × previsto × persistência e as faixas de risco.
3. **Aba "Análise"**: métricas de 2024–2026 iguais às do TCC e a comparação dos métodos de alerta (0,722 contra 0,650 da persistência).
4. **API**: em `/docs`, executar `/predict/5301?ano=2024` e mostrar o JSON com a previsão e o nível de risco.

## 5. Modo cache (sem os dados de treino)

Sem `data/model_ready_v4/splits_b/`, o painel e a API leem `dashboard/data/predictions_realista.parquet`.
Para regenerá-lo: `python3 scripts/gerar_cache_painel.py`.

## 6. Atualização dos dados

O workflow `.github/workflows/weekly-update.yml` baixa os dados novos do SINAN toda segunda-feira e os envia
ao HuggingFace (`pedrolucassantanaf/dengue-tcc2-data`). Ele não baixa o INMET, não retreina o modelo
e não altera o painel local.

## Problemas comuns

- **Porta ocupada:** `lsof -i :8501` ou `lsof -i :8000` e encerrar o processo.
- **`streamlit: command not found`:** usar `python3 -m streamlit ...`.
- **Painel diz que os dados não foram encontrados:** rodar `python3 scripts/gerar_cache_painel.py`.
