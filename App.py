import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import plotly.express as px
import plotly.graph_objects as go

# Configuração da página
st.set_page_config(
    page_title="ML Aplicado à Saúde - Diabetes",
    page_icon="",
    layout="wide"
)

# Título principal
st.title(" Machine Learning Aplicado à Saúde")
st.markdown("### Análise e Predição de Progressão de Diabetes")
st.markdown("---")

# Função para carregar dados
@st.cache_data
def carregar_dados():
    diabetes = load_diabetes()
    df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
    df['target'] = diabetes.target
    return df, diabetes

# Carregar dados
df, diabetes_info = carregar_dados()

# Sidebar com navegação
st.sidebar.title(" Navegação")
pagina = st.sidebar.radio(
    "Escolha uma seção:",
    [" Introdução", " Exploração de Dados", " Modelo Supervisionado", " Modelo Não Supervisionado", " Comparação"]
)

# INTRODUÇÃO
if pagina == " Introdução":
    st.header("Sobre o Projeto")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ###  Objetivo
         Demonstrar a aplicação de técnicas de Machine Learning 
        para análise e predição da progressão de diabetes em pacientes.
        
        ###  Dataset
        - **Fonte:** Scikit-learn Diabetes Dataset
        - **Amostras:** 442 pacientes
        - **Características:** 10 variáveis médicas
        - **Alvo:** Medida quantitativa da progressão da doença
        """)
        
    with col2:
        st.markdown("""
        ###  Técnicas Utilizadas
        
        **Aprendizado Supervisionado:**
        - Random Forest Regressor
        - Regressão Linear
        - Objetivo: Prever a progressão da diabetes
        
        **Aprendizado Não Supervisionado:**
        - K-Means Clustering
        - Objetivo: Agrupar pacientes similares
        """)
    
    st.info(" Use o menu lateral para navegar ")
    
    # Mostrar primeiras linhas dos dados
    st.subheader(" Primeiras linhas do dataset")
    st.dataframe(df.head(10), use_container_width=True)

# EXPLORAÇÃO DE DADOS
elif pagina == " Exploração de Dados":
    st.header("Exploração de Dados")
    
    # Estatísticas descritivas
    st.subheader(" Estatísticas Descritivas")
    st.dataframe(df.describe(), use_container_width=True)
    
    # Informações do dataset
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Número de Pacientes", df.shape[0])
    with col2:
        st.metric("Número de Características", df.shape[1] - 1)
    with col3:
        st.metric("Valor Médio de Progressão", f"{df['target'].mean():.2f}")
    
    st.markdown("---")
    
    # Distribuição da variável alvo
    st.subheader("📊 Distribuição da Progressão da Diabetes")
    fig = px.histogram(df, x='target', nbins=30, 
                       title="Distribuição dos Valores de Progressão",
                       labels={'target': 'Progressão da Diabetes'})
    st.plotly_chart(fig, use_container_width=True)
    
    # Correlação entre variáveis
    st.subheader("🔗 Correlação entre Variáveis")
    correlation = df.corr()
    fig = px.imshow(correlation, 
                    text_auto=True, 
                    aspect="auto",
                    title="Matriz de Correlação",
                    color_continuous_scale='RdBu_r')
    st.plotly_chart(fig, use_container_width=True)
    
    # Gráfico de dispersão interativo
    st.subheader("🎯 Análise de Características")
    col1, col2 = st.columns(2)
    with col1:
        feature_x = st.selectbox("Eixo X", df.columns[:-1])
    with col2:
        feature_y = st.selectbox("Eixo Y", df.columns[:-1], index=1)
    
    fig = px.scatter(df, x=feature_x, y=feature_y, color='target',
                     title=f"{feature_x} vs {feature_y}",
                     color_continuous_scale='viridis')
    st.plotly_chart(fig, use_container_width=True)

# MODELO SUPERVISIONADO
elif pagina == " Modelo Supervisionado":
    st.header("Aprendizado Supervisionado - Predição de Progressão")
    
    st.markdown("""
    ###  O que é Aprendizado Supervisionado?
    Usamos dados com **respostas conhecidas** (rotulados) para treinar o modelo.
    Aqui, queremos prever o valor de progressão da diabetes com base nas características dos pacientes.
    """)
    
    # Preparar dados
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Escolher modelo
    st.subheader(" Escolha o Modelo")
    modelo_escolhido = st.radio(
        "Selecione o algoritmo:",
        ["Random Forest", "Regressão Linear"]
    )
    
    if st.button(" Treinar Modelo"):
        with st.spinner("Treinando o modelo..."):
            # Treinar modelo
            if modelo_escolhido == "Random Forest":
                modelo = RandomForestRegressor(n_estimators=100, random_state=42)
            else:
                modelo = LinearRegression()
            
            modelo.fit(X_train, y_train)
            
            # Fazer predições
            y_pred_train = modelo.predict(X_train)
            y_pred_test = modelo.predict(X_test)
            
            # Calcular métricas
            mse_train = mean_squared_error(y_train, y_pred_train)
            mse_test = mean_squared_error(y_test, y_pred_test)
            r2_train = r2_score(y_train, y_pred_train)
            r2_test = r2_score(y_test, y_pred_test)
            
            # Mostrar resultados
            st.success(" Modelo treinado com sucesso!")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("R² (Treino)", f"{r2_train:.3f}")
            with col2:
                st.metric("R² (Teste)", f"{r2_test:.3f}")
            with col3:
                st.metric("MSE (Treino)", f"{mse_train:.2f}")
            with col4:
                st.metric("MSE (Teste)", f"{mse_test:.2f}")
            
            st.markdown("---")
            
            # Gráfico de predições vs valores reais
            st.subheader(" Predições vs Valores Reais")
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=y_test, y=y_pred_test, mode='markers',
                                     name='Predições', marker=dict(size=8)))
            fig.add_trace(go.Scatter(x=[y_test.min(), y_test.max()], 
                                     y=[y_test.min(), y_test.max()],
                                     mode='lines', name='Linha Ideal',
                                     line=dict(color='red', dash='dash')))
            fig.update_layout(title="Valores Reais vs Predições",
                            xaxis_title="Valores Reais",
                            yaxis_title="Predições")
            st.plotly_chart(fig, use_container_width=True)
            
            # Importância das features (apenas para Random Forest)
            if modelo_escolhido == "Random Forest":
                st.subheader(" Importância das Características")
                importancias = pd.DataFrame({
                    'Característica': X.columns,
                    'Importância': modelo.feature_importances_
                }).sort_values('Importância', ascending=False)
                
                fig = px.bar(importancias, x='Importância', y='Característica',
                           orientation='h', title="Importância de cada variável")
                st.plotly_chart(fig, use_container_width=True)
    
    # Ferramenta de predição
    st.markdown("---")
    st.subheader(" Faça sua própria predição")
    st.markdown("Ajuste os valores abaixo para simular um paciente:")
    
    col1, col2 = st.columns(2)
    inputs = {}
    for i, col_name in enumerate(X.columns):
        with col1 if i % 2 == 0 else col2:
            inputs[col_name] = st.slider(
                col_name, 
                float(X[col_name].min()), 
                float(X[col_name].max()), 
                float(X[col_name].mean())
            )
    
    if st.button("Prever"):
        # Criar modelo rápido para predição
        modelo_pred = RandomForestRegressor(n_estimators=100, random_state=42)
        modelo_pred.fit(X, y)
        
        input_array = np.array([list(inputs.values())])
        predicao = modelo_pred.predict(input_array)[0]
        
        st.success(f"### Predição: {predicao:.2f}")
        if predicao < 150:
            st.info(" Progressão baixa")
        elif predicao < 200:
            st.warning(" Progressão moderada")
        else:
            st.error(" Progressão alta")

# MODELO NÃO SUPERVISIONADO
elif pagina == " Modelo Não Supervisionado":
    st.header("Aprendizado Não Supervisionado - Agrupamento de Pacientes")
    
    st.markdown("""
    ###  O que é Aprendizado Não Supervisionado?
    Usamos dados **sem rótulos** para descobrir padrões escondidos.
    Aqui, vamos agrupar pacientes similares usando K-Means.
    """)
    
    # Preparar dados
    X = df.drop('target', axis=1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Escolher número de clusters
    st.subheader(" Configurar Agrupamento")
    n_clusters = st.slider("Número de grupos (clusters)", 2, 6, 3)
    
    if st.button(" Agrupar Pacientes"):
        with st.spinner("Agrupando pacientes..."):
            # Aplicar K-Means
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(X_scaled)
            
            # Adicionar clusters ao dataframe
            df_clustered = df.copy()
            df_clustered['Cluster'] = clusters
            
            st.success(f" Pacientes agrupados em {n_clusters} grupos!")
            
            # Estatísticas por cluster
            st.subheader(" Estatísticas por Grupo")
            cluster_stats = df_clustered.groupby('Cluster').agg({
                'target': ['mean', 'count'],
                'age': 'mean',
                'bmi': 'mean'
            }).round(2)
            st.dataframe(cluster_stats, use_container_width=True)
            
            # Distribuição de pacientes por cluster
            st.subheader(" Distribuição de Pacientes por Grupo")
            cluster_counts = df_clustered['Cluster'].value_counts().sort_index()
            fig = px.bar(x=cluster_counts.index, y=cluster_counts.values,
                        labels={'x': 'Cluster', 'y': 'Número de Pacientes'},
                        title="Número de pacientes em cada grupo")
            st.plotly_chart(fig, use_container_width=True)
            
            # Visualização 3D dos clusters
            st.subheader(" Visualização 3D dos Grupos")
            from sklearn.decomposition import PCA
            pca = PCA(n_components=3)
            X_pca = pca.fit_transform(X_scaled)
            
            df_pca = pd.DataFrame(X_pca, columns=['PC1', 'PC2', 'PC3'])
            df_pca['Cluster'] = clusters
            df_pca['Progressão'] = df['target'].values
            
            fig = px.scatter_3d(df_pca, x='PC1', y='PC2', z='PC3', 
                               color='Cluster',
                               size='Progressão',
                               title="Clusters em 3D (usando PCA)",
                               labels={'Cluster': 'Grupo'})
            st.plotly_chart(fig, use_container_width=True)
            
            # Caracterização dos clusters
            st.subheader(" Perfil dos Grupos")
            for cluster_id in range(n_clusters):
                with st.expander(f"Grupo {cluster_id} ({cluster_counts[cluster_id]} pacientes)"):
                    cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Progressão Média", f"{cluster_data['target'].mean():.2f}")
                    with col2:
                        st.metric("IMC Médio", f"{cluster_data['bmi'].mean():.3f}")
                    with col3:
                        st.metric("Idade Média", f"{cluster_data['age'].mean():.3f}")

# COMPARAÇÃO
elif pagina == " Comparação":
    st.header("Comparação: Supervisionado vs Não Supervisionado")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ###  Aprendizado Supervisionado
        
        **Características:**
        -  Usa dados rotulados
        -  Faz predições específicas
        -  Avalia performance com métricas
        -  Precisa de dados rotulados
        
        **Quando usar:**
        - Prever valores futuros
        - Classificar diagnósticos
        - Estimar riscos
        
        **Neste projeto:**
        Previmos a progressão da diabetes usando Random Forest e Regressão Linear.
        """)
    
    with col2:
        st.markdown("""
        ###  Aprendizado Não Supervisionado
        
        **Características:**
        -  Não precisa de rótulos
        -  Descobre padrões ocultos
        -  Agrupa dados similares
        -  Resultados menos específicos
        
        **Quando usar:**
        - Segmentar pacientes
        - Detectar anomalias
        - Explorar dados novos
        
        **Neste projeto:**
        Agrupamos pacientes similares usando K-Means para identificar perfis.
        """)
    
    st.markdown("---")
    
    st.subheader(" Tabela Comparativa")
    comparacao = pd.DataFrame({
        'Aspecto': ['Tipo de Dados', 'Objetivo', 'Algoritmos Usados', 'Validação', 'Aplicação'],
        'Supervisionado': [
            'Dados rotulados',
            'Fazer predições',
            'Random Forest, Regressão Linear',
            'R², MSE',
            'Prever progressão da doença'
        ],
        'Não Supervisionado': [
            'Dados não rotulados',
            'Descobrir padrões',
            'K-Means',
            'Silhouette Score, análise visual',
            'Agrupar pacientes similares'
        ]
    })
    st.table(comparacao)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### Sobre")
st.sidebar.info("""
**Projeto:** Machine Learning Aplicado à Saúde  
**Dataset:** Diabetes (Scikit-learn)  
**Técnicas:** Supervisionado e Não Supervisionado
""")
