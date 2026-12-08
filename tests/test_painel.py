"""O painel abre sem erro em todas as abas e nao exibe 'Surto'."""
from streamlit.testing.v1 import AppTest


def test_painel_abre_sem_erro_e_sem_surto():
    at = AppTest.from_file("dashboard/app.py", default_timeout=240)
    at.run()
    assert not at.exception, at.exception
    textos = " ".join(str(m.value) for m in at.markdown) + " ".join(str(c.value) for c in at.caption)
    assert "surto" not in textos.lower()
    assert "Modelo realista" in textos
    assert at.sidebar.selectbox[0].value == "Previsões 2024–2026"
    assert "teste" not in textos.lower()


def test_painel_com_todos_os_periodos():
    at = AppTest.from_file("dashboard/app.py", default_timeout=240)
    at.run()
    at.sidebar.selectbox[0].select("Todos (inclui ajuste no treino)").run()
    assert not at.exception, at.exception
