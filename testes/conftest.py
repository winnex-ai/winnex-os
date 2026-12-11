"""Opções das suítes de `testes/`.

`--rapido` existe para separar o que mede o CONTRATO da rota (milissegundos)
do que mede o MODELO de verdade (minutos em CPU). Sem essa separação, alguém
rodando a suíte para um commit de documentação pagaria 15 minutos de
inferência sem mudar uma linha de código de inferência.
"""


def pytest_addoption(parser):
    parser.addoption(
        "--rapido", action="store_true", default=False,
        help="pula os testes que chamam o modelo; mede so o contrato da rota")
