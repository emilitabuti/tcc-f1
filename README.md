# Comparação de Modelos de Machine Learning Aplicados à Fórmula 1

Trabalho de Conclusão de Curso da PUC-SP (2026), de Caroline Guimarães Campos, Emili Vieira Tabuti e Isabela Groke Gomes, com orientação da Profª. Drª. Edith Ranzini.

O trabalho compara três modelos de Machine Learning (Ridge, Random Forest e Gradient Boosting), usando dados da Fórmula 1 de 2018 a 2025 como contexto de aplicação. Cada modelo prevê a posição final dos pilotos com informação anterior à corrida, e o pódio previsto são os três pilotos com as menores previsões. A comparação considera o desempenho preditivo e o custo computacional.

## Notebook

O experimento completo está em [`notebooks/F1Experimentos.ipynb`](notebooks/F1Experimentos.ipynb), com as saídas da última execução.

**Abrir no Colab:** https://colab.research.google.com/github/emilitabuti/tcc-f1/blob/master/notebooks/F1Experimentos.ipynb

### Como executar

1. Abra o notebook no Colab pelo link acima.
2. Use *Ambiente de execução > Executar tudo*. As duas primeiras células instalam o Optuna e clonam este repositório, que traz os dados na pasta `dados/`.
3. A execução completa leva cerca de 17 minutos no Colab com 2 núcleos de CPU.

As versões das bibliotecas da execução registrada estão em [`notebooks/requirements-colab.txt`](notebooks/requirements-colab.txt).

## Dados

A pasta `dados/` guarda os arquivos exatamente como o script de extração `src/extracao_base.py` os gerou, de 2018 a 2025, a partir do Jolpica (sucessor do Ergast) e do FastF1. O script gera mais arquivos do que o notebook usa: o notebook lê apenas `resultados`, `calendario_circuitos`, `pilotos` e `fastf1_qualifying`.

Os arquivos versionados são a referência dos resultados do notebook. Executar o script de novo baixa os dados outra vez das fontes externas, que podem ter sido corrigidas ou atualizadas, e por isso podem sair valores diferentes. As dependências do script estão em `requirements-extracao.txt`.

## Estrutura

- `notebooks/`: notebook do experimento e versões das bibliotecas usadas.
- `dados/`: arquivos CSV gerados pelo script de extração.
- `src/extracao_base.py`: script de extração dos dados.

## Licença

O código é distribuído sob a licença MIT (ver `LICENSE`). Os dados vêm de fontes públicas (Jolpica e FastF1), e o uso aqui é acadêmico; para outros usos, consulte os termos de cada fonte.
