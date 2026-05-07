# 🛡️ AI Security Monitor - Detecção de Ameaças com YOLOv8
**Trabalho de Conclusão de Curso - Ciência da Computação (2026)**

Este sistema representa uma solução completa de visão computacional para segurança escolar, unindo o estado da arte em detecção de objetos (YOLOv8) com uma interface de monitoramento em tempo real (Streamlit).

## 🛠️ Engenharia de Implementação (O que foi feito)

1.  **Treinamento Customizado:** O modelo foi treinado com foco em segurança, resultando no arquivo de pesos `best.pt`, otimizado para identificar ameaças específicas.
2.  **Otimização de Hardware:** Implementação de inferência via **CUDA**, utilizando uma GPU **NVIDIA RTX 3070** para garantir latência abaixo de 20ms por frame.
3.  **Pipeline de Dados:** * Captura de feed de vídeo via OpenCV.
    * Processamento paralelo de frames.
    * Geração de metadados de detecção (Logs de segurança).
4.  **Gestão de Versão Profissional:** * Estrutura de repositório otimizada via `.gitignore` para exclusão de ambientes virtuais (`tcc_env`) e binários pesados.
    * Garantia de integridade do código fonte no GitLab.
5.  **Interface de Operador:** Dashboard com métricas de performance (FPS), contador de objetos e salvamento automático de evidências fotográficas.

## 📊 Métricas Alcançadas
* **Hardware:** NVIDIA RTX 3070 (8GB VRAM).
* **Performance:** Médias de 30+ FPS em resolução Full HD.
* **Conformidade:** Processamento 100% local (Edge Computing), respeitando integralmente a LGPD.

## 🚀 Como Executar
1. Instale as dependências: `pip install -r requirements.txt`
2. Ative o ambiente virtual: `./tcc_env/Scripts/activate`
3. Inicie o sistema: `streamlit run dashboard_tcc.py`

---
**Projeto Acadêmico - Raul Ferreira - João Pessoa/PB**