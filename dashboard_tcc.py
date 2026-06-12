import streamlit as st
import cv2
from ultralytics import YOLO
import pandas as pd
import time
import os
from datetime import datetime

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(page_title="TCC - Monitoramento Inteligente", layout="wide", page_icon="🛡️")

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .reportview-container { background: #0e1117; }
    .metric-container { background-color: #1e2127; border-radius: 10px; padding: 20px; border: 1px solid #30363d; }
    </style>
    """, unsafe_allow_html=True)

# --- INICIALIZAÇÃO DE DIRETÓRIOS ---
# Criar pasta para salvar evidências das detecções (importante para o TCC)
EVIDENCIAS_DIR = "evidencias_deteccao"
if not os.path.exists(EVIDENCIAS_DIR):
    os.makedirs(EVIDENCIAS_DIR)

# --- SIDEBAR ---
st.sidebar.title("🛡️ Sistema de Defesa TCC")
st.sidebar.subheader("Controle de Fluxo")
cam_on = st.sidebar.toggle('Ativar Monitoramento', value=False)
save_evidences = st.sidebar.checkbox('Salvar Imagens de Alertas', value=True)

st.sidebar.divider()
st.sidebar.subheader("Parâmetros da IA")
conf_threshold = st.sidebar.slider("Limiar de Confiança (IoU)", 0.0, 1.0, 0.75)
st.sidebar.caption("Sugerido: 0.75 para evitar falsos positivos.")

st.sidebar.divider()
st.sidebar.info(f"**Hardware:** NVIDIA RTX 3070\n\n**Modelo:** YOLOv8 (Treino Personalizado)")

# --- CARREGAMENTO DO MODELO ---
@st.cache_resource
def load_model():
    # Usando o seu caminho específico do treino
    path = r'C:\Users\Raul\Desktop\tcc\runs\detect\runs\treino\tcc_seguranca\weights\best.pt'
    return YOLO(path)

model = load_model()

# --- ESTADO DA SESSÃO PARA ESTATÍSTICAS ---
if 'log_df' not in st.session_state:
    st.session_state.log_df = pd.DataFrame(columns=["Data/Hora", "Classe", "Confiança", "Caminho_Img"])

# --- ÁREA PRINCIPAL ---
st.title("Monitoramento de Segurança Escolar via Visão Computacional")
st.write("Implementação de camada de inferência distribuída para detecção de ameaças.")

# Métricas de Topo
m1, m2, m3, m4 = st.columns(4)
placeholder_fps = m1.empty()
placeholder_alerts = m2.empty()
placeholder_vram = m3.empty()
placeholder_status = m4.empty()

col_video, col_stats = st.columns([2, 1])

with col_video:
    video_feed = st.empty()

with col_stats:
    st.subheader("📊 Estatísticas da Sessão")
    chart_placeholder = st.empty()
    st.subheader("📋 Logs Recentes")
    table_placeholder = st.empty()

# --- LÓGICA DE EXECUÇÃO ---
if cam_on:
    cap = cv2.VideoCapture(0)
    prev_time = 0
    
    while cap.isOpened() and cam_on:
        ret, frame = cap.read()
        if not ret: break

        # Inferência na RTX 3070
        start_inf = time.time()
        results = model(frame, conf=conf_threshold, device=0, verbose=False)
        end_inf = time.time()
        
        # Tempo de Inferência (ms) - Excelente dado para o TCC
        inf_time = (end_inf - start_inf) * 1000
        fps = 1 / (time.time() - prev_time)
        prev_time = time.time()

        # Processar Detecções
        annotated_frame = results[0].plot()
        boxes = results[0].boxes

        if len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                conf = float(box.conf[0])
                
                agora = datetime.now()
                timestamp = agora.strftime("%H:%M:%S")
                img_name = ""

                # Salvar Evidência
                if save_evidences:
                    img_name = f"{EVIDENCIAS_DIR}/alert_{agora.strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(img_name, annotated_frame)

                # Atualizar DataFrame de Logs
                new_row = pd.DataFrame([{
                    "Data/Hora": timestamp,
                    "Classe": label,
                    "Confiança": f"{conf:.2%}",
                    "Caminho_Img": img_name
                }])
                st.session_state.log_df = pd.concat([new_row, st.session_state.log_df], ignore_index=True)

        # Atualizar Interface
        video_feed.image(annotated_frame, channels="BGR", use_container_width=True)
        
        # Métricas Dinâmicas
        placeholder_fps.metric("Latência de Inferência", f"{inf_time:.1f} ms", f"{fps:.1f} FPS")
        placeholder_alerts.metric("Alertas Totais", len(st.session_state.log_df))
        placeholder_vram.metric("Hardware", "GPU Ativa", "RTX 3070")
        placeholder_status.metric("Status", "MONITORANDO", delta_color="normal")

        # Gráfico de Classes Detectadas (Para o capítulo de resultados)
        if not st.session_state.log_df.empty:
            counts = st.session_state.log_df['Classe'].value_counts()
            chart_placeholder.bar_chart(counts)
            table_placeholder.dataframe(st.session_state.log_df.head(5), use_container_width=True)

        time.sleep(0.01)
    
    cap.release()
else:
    placeholder_status.metric("Status", "SISTEMA PAUSADO")
    video_feed.warning("Aguardando ativação do operador...")