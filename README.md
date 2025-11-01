#  Machine Learning Aplicado à Saúde - Diabetes

##  Descrição do Projeto

Este projeto é uma aplicação web interativa desenvolvida com **Streamlit** que demonstra a aplicação de técnicas de **Machine Learning** (aprendizado supervisionado e não supervisionado) ao dataset de Diabetes da biblioteca Scikit-learn.

O objetivo é prever a progressão da diabetes em pacientes e identificar grupos de pacientes com características similares, facilitando o entendimento clínico e auxiliando em decisões médicas.

---

##  Objetivos

- Demonstrar **Aprendizado Supervisionado** através de modelos de regressão
- Demonstrar **Aprendizado Não Supervisionado** através de clustering (agrupamento)
- Criar uma interface intuitiva e interativa para exploração de dados médicos
- Facilitar a compreensão de conceitos de Machine Learning aplicados à saúde

---

##  Dataset

**Fonte:** Scikit-learn Diabetes Dataset

**Características:**
- **442 amostras** de pacientes
- **10 variáveis preditoras**: idade, sexo, IMC, pressão arterial média e 6 medidas séricas
- **Variável alvo**: medida quantitativa da progressão da diabetes um ano após a linha de base

---

##  Funcionalidades

### 1.  Introdução
- Apresentação do projeto e dataset
- Visualização das primeiras linhas dos dados

### 2.  Exploração de Dados
- Estatísticas descritivas completas
- Distribuição da progressão da diabetes
- Matriz de correlação entre variáveis
- Gráficos de dispersão interativos

### 3.  Modelo Supervisionado
- **Algoritmos implementados:**
  - Random Forest Regressor
  - Regressão Linear
- **Métricas de avaliação:**
  - R² Score (coeficiente de determinação)
  - MSE (Mean Squared Error)
- Gráfico de predições vs valores reais
- Importância de características
- **Ferramenta interativa** para fazer predições personalizadas

### 4.  Modelo Não Supervisionado
- **Algoritmo:** K-Means Clustering
- Agrupamento de pacientes similares
- Estatísticas por grupo identificado
- Visualização 3D dos clusters usando PCA
- Perfil detalhado de cada grupo

### 5.  Comparação
- Comparação didática entre aprendizado supervisionado e não supervisionado
- Tabela comparativa de características
- Quando usar cada técnica

---

##  Tecnologias Utilizadas

- **Python 3.10+**
- **Streamlit** - Framework para criação da aplicação web
- **Scikit-learn** - Biblioteca de Machine Learning
- **Pandas** - Manipulação de dados
- **NumPy** - Computação numérica
- **Plotly** - Visualizações interativas
- **Matplotlib & Seaborn** - Gráficos estáticos

---

##  Instalação e Execução Local

### Pré-requisitos
- Python 3.10 ou superior instalado
- Git instalado (opcional)

### Passo a Passo

1. **Clone o repositório** (ou baixe o ZIP):
