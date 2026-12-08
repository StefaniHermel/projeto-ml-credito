# Projeto Avaliativo: Risco de Crédito com KNN e Árvore de Decisão

Projeto de Machine Learning e Visão Computacional [T5], Módulo 1, Semana 14 (Senai/SC).

## 1. Problema de negócio

Um banco precisa prever se um cliente se tornará **inadimplente** (`loan_status = 1`) ou pagará o empréstimo em dia (`loan_status = 0`).

- **Falso Positivo (FP):** um bom pagador é classificado como risco. O banco recusa um bom cliente e perde os juros.
- **Falso Negativo (FN):** um mau pagador é classificado como seguro. O banco concede o crédito e perde o valor emprestado.

Foram comparados dois algoritmos: **KNN** e **Árvore de Decisão**.

## 2. Resumo executivo

**Insights da análise exploratória (EDA):**
- A base original tinha 32.581 linhas. Cerca de **22% dos clientes são inadimplentes**, então a base é desbalanceada.
- Havia 165 linhas duplicadas e valores ausentes em `person_emp_length` e `loan_int_rate`.
- Havia erros de digitação, como idades de até 144 anos e tempo de emprego de até 123 anos.
- A coluna criada `comprometimento_renda` tem média de ≈ 24,6% entre os inadimplentes e ≈ 14,9% entre os bons pagadores, mostrando que quem compromete mais renda tem mais risco.

**Resultado dos modelos (conjunto de teste, 6.482 clientes):**

| Modelo | Acurácia | Recall (inadimplentes) | F1 (inadimplentes) | Falsos Positivos | Falsos Negativos |
|---|---|---|---|---|---|
| KNN (K = 9) | 0,8474 | 0,7257 | 0,6754 | 600 | 389 |
| Árvore (max_depth = 7) | 0,9091 | 0,7045 | 0,7723 | 170 | 419 |

**Veredito:** recomendo colocar em produção a **Árvore de Decisão com `max_depth = 7`**. O KNN encontra 30 inadimplentes a mais, mas recusa 430 bons pagadores a mais (cerca de 14 bons clientes recusados para cada inadimplente extra encontrado). A árvore tem melhor F1, menos erros no total e é mais fácil de explicar para a diretoria.

## 3. Etapas do projeto

1. **EDA:** tamanho da base, tipos, estatísticas, gráficos (alvo, distribuições e correlação) e análise dos outliers.
2. **Tratamento:** remoção de duplicadas, imputação de nulos com **mediana** (`person_emp_length` tem forte assimetria), remoção de valores impossíveis e *clipping* (percentis 1% e 99%) em renda e valor do empréstimo.
3. **Feature Engineering:** criação de `comprometimento_renda`.
4. **Preparação:** One-Hot Encoding, divisão 80/20 estratificada, **SMOTE apenas no treino** e `StandardScaler` apenas para o KNN (a árvore usa os dados sem escalonar).
5. **Modelagem:** KNN com K = 3, 5, 7 e 9; árvore com `max_depth` = 3, 5, 7 e None, comparando treino e teste para diagnosticar overfitting (a árvore sem limite chegou a 100% no treino).
6. **Avaliação:** relatório de classificação, matrizes de confusão e análise de negócio.

## 4. Dicionário de dados

| Coluna | Descrição |
|---|---|
| `person_age` | Idade do cliente |
| `person_income` | Renda anual do cliente |
| `person_home_ownership` | Situação da moradia (aluguel, própria, financiada, outra) |
| `person_emp_length` | Tempo de emprego, em anos |
| `loan_intent` | Finalidade do empréstimo |
| `loan_grade` | Nota (classificação) do empréstimo |
| `loan_amnt` | Valor do empréstimo |
| `loan_int_rate` | Taxa de juros do empréstimo |
| `loan_status` | **Alvo:** 1 = inadimplente, 0 = pagou em dia |
| `loan_percent_income` | Valor do empréstimo como proporção da renda |
| `cb_person_default_on_file` | Se o cliente já teve inadimplência registrada (Y/N) |
| `cb_person_cred_hist_length` | Tempo de histórico de crédito, em anos |
| **`comprometimento_renda`** | **Coluna criada:** `(loan_amnt / person_income) * 100`, a porcentagem da renda anual comprometida pelo empréstimo |

## 5. Como executar

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

Coloque o arquivo `credit_risk_dataset.csv` na pasta `data/` e execute o notebook `notebooks/projeto_ml.ipynb`.

## 6. Organização do repositório

O projeto foi desenvolvido em branches por fase (`fase/setup`, `fase/eda`, `fase/data-prep`, `fase/feature-engineering`, `fase/preparacao-modelos`, `fase/modelagem`, `fase/avaliacao`, `docs/readme`), com commits semânticos.

## 7. Vídeo de apresentação

https://drive.google.com/file/d/1yXxLpQI8cmSwY7lcWPaI-MgrE6x7wa7h/view?usp=drive_link
## Autora

Stefani Hermel