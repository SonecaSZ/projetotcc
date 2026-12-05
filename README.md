# Detecção de Armas de Fogo com YOLOv8

**Prova de conceito para apoio à segurança escolar** · Trabalho de Conclusão de Curso, Ciência da Computação, UNIPÊ (2026)

Protótipo que detecta **armas de fogo** e **pessoas** em imagens e vídeos com o modelo **YOLOv8s**, acompanhado de um painel em **Streamlit** onde o operador envia um vídeo gravado e recebe de volta o vídeo com as detecções marcadas.

> **Aviso:** este é um projeto acadêmico. O contexto escolar é a motivação, não o ambiente avaliado: o dataset é heterogêneo e não contém imagens de escolas. O sistema **não** foi validado em campo e **não** deve ser usado como único meio de alerta. Veja [Limitações](#limitações-e-uso-responsável).

---

## Sumário

- [Resultados](#resultados)
- [Painel de monitoramento](#painel-de-monitoramento)
- [Como funciona](#como-funciona)
- [Limitações e uso responsável](#limitações-e-uso-responsável)
- [Como executar](#como-executar)
- [Tecnologias](#tecnologias)
- [Dataset](#dataset)
- [Autores](#autores)

---

## Resultados

Modelo treinado por 80 épocas em uma GPU NVIDIA RTX 3070 (8 GB), com imagens de 640 px, lote 16 e *data augmentation* padrão do Ultralytics.

### Conjunto de teste (947 imagens)

| Classe | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Todas | 82,9% | 81,4% | 84,3% | 54,4% |
| **Arma de fogo** | **88,8%** | **71,6%** | **80,3%** | **43,9%** |
| Pessoa | 77,1% | 91,3% | 88,4% | 64,9% |

Foi verificado vazamento de dados: 66 imagens do teste compartilhavam a foto de origem com o treino. Reavaliando sem elas (881 imagens), a classe arma de fogo ficou com Precision 88,2%, Recall 72,8% e mAP50 81,1%, ou seja, variação inferior a 1,5 ponto percentual nas métricas agregadas.

### O que os números significam

- Cerca de **28% das armas anotadas não foram detectadas** (Recall de 71,6%). Na matriz de confusão, com limiar de confiança 0,25, 21% das armas foram classificadas como fundo e 4% como pessoa.
- Houve **98 falsos positivos** entre 754 detecções de arma (13%).
- O desempenho no teste é inferior ao das próprias imagens de treino (mAP50 de 98,4%), o que indica que o modelo se ajustou melhor aos dados de treino do que a dados novos.

### Gráficos

| Matriz de confusão (normalizada) | Curva F1 × confiança |
|---|---|
| ![Matriz de confusão](docs/images/matriz_confusao.png) | ![Curva F1](docs/images/curva_f1.png) |

**Curva Precision-Recall**

![Curva Precision-Recall](docs/images/curva_precision_recall.png)

A curva F1 atinge o máximo (0,81) com limiar de confiança de 0,357, valor próximo ao padrão de 0,35 usado no painel. O limiar ideal depende do custo relativo entre falsos alarmes e armas não detectadas, decisão que cabe à equipe de segurança, não ao modelo.

---

## Painel de monitoramento

![Tela inicial do painel](docs/images/painel_tela_inicial.png)

O painel (`dashboard_tcc.py`) funciona em **processamento offline, em lote**:

1. O operador envia um vídeo (`.mp4`, `.avi` ou `.mov`, até 200 MB) pela barra lateral.
2. Define o **limiar de confiança mínimo** (0,1 a 1,0; padrão 0,35).
3. O painel lê o vídeo quadro a quadro, aplica o modelo e desenha caixas e rótulos nas detecções, com barra de progresso.
4. O vídeo anotado é convertido para MP4 (H.264) com FFmpeg e exibido em um player HTML5, que permite pausar e retroceder para revisar o momento da detecção.

**Desempenho medido:** em três vídeos de teste, o processamento levou de 14,12 a 35,67 s por vídeo, média de 32,25 quadros por segundo. Esse tempo inclui leitura, inferência, desenho, gravação e conversão com FFmpeg. A inferência isolada do modelo levou 4,3 ms por imagem de 640 px.

---

## Como funciona

```
Vídeo gravado  →  Leitura quadro a quadro (OpenCV)  →  YOLOv8s (best.pt, GPU/CUDA)
              →  Caixas + rótulos  →  AVI (XVID)  →  FFmpeg (MP4 H.264)  →  Player no Streamlit
```

- **Detector:** YOLOv8s (Ultralytics) com pesos pré-treinados, ajustado para duas classes: `arma de fogo` e `pessoa`.
- **Classe pessoa:** adicionada ao treino multiclasse para tentar reduzir confusões com braços cruzados, silhuetas e roupas escuras. A eficácia dessa estratégia **não foi comprovada** quantitativamente, e o treino multiclasse teve um custo: 4% das armas foram classificadas como pessoa.
- **Processamento local:** a inferência roda na máquina do operador, sem envio de vídeos a serviços externos.

---

## Limitações e uso responsável

Limitações conhecidas, detalhadas no texto do TCC:

- **Sem validação em ambiente escolar.** A avaliação usa o conjunto de teste do mesmo dataset, sem vídeos reais de escolas brasileiras. Câmeras, iluminação, vestimentas e tipos de arma diferentes podem reduzir o desempenho.
- **Não é um sistema de alerta em tempo real.** Não foram avaliados latência de ponta a ponta, transmissão contínua (*stream*), emissão de alertas na captura nem estabilidade em operação prolongada. O painel também não possui controle de intervalo entre alertas nem salvamento automático de imagens de alerta.
- **Seleção do checkpoint.** Por um erro de configuração (`data.yaml` apontando a validação para as imagens de treino), o `best.pt` foi escolhido com base em dados de treino, o que favorece épocas com maior ajuste e pode ter descartado checkpoints que generalizaram melhor. As curvas de validação geradas durante o treino não servem para diagnosticar sobreajuste, e por isso não aparecem neste README. As métricas acima vêm de uma avaliação posterior em dados independentes.
- **Dataset heterogêneo e internacional.** Há quadros de câmeras de segurança, fotos de objetos segurados e imagens de reportagens de TV. Possíveis diferenças em relação ao contexto brasileiro não foram avaliadas.
- **Não avaliado:** armas de brinquedo, objetos semelhantes, oclusões severas, objetos cortantes e comportamentos de risco.

**Privacidade e ética.** Vigilância algorítmica em escolas envolve dados de crianças e adolescentes (LGPD, art. 14). Uma eventual implantação exigiria finalidade e base legal definidas, tempo de retenção e controle de acesso aos vídeos, relatório de impacto à proteção de dados pessoais e verificação humana de todo alerta antes de qualquer intervenção. Processar localmente ajuda, mas não garante, por si só, conformidade com a LGPD. Falsos positivos podem levar a intervenções indevidas, e falsos negativos deixam ameaças sem alerta.

---

## Como executar

**Requisitos:** Python 3.11, GPU NVIDIA com CUDA (recomendado) e FFmpeg instalado e disponível no `PATH`.

1. Clone o repositório e instale as dependências:

   ```bash
   pip install -r requirements.txt
   ```

2. Ative o ambiente virtual:

   ```bash
   ./tcc_env/Scripts/activate
   ```

3. Coloque o arquivo de pesos `best.pt` no local esperado pelo `dashboard_tcc.py`. Por causa do tamanho, o arquivo não é versionado no repositório. **[ADICIONE AQUI O LINK PARA DOWNLOAD DOS PESOS]**

4. Inicie o painel:

   ```bash
   streamlit run dashboard_tcc.py
   ```

   O painel abre em `http://localhost:8501`.

---

## Tecnologias

Python 3.11 · Ultralytics 8.4.47 (YOLOv8) · PyTorch 2.5.1 (CUDA 12.1) · OpenCV 4.13 · Streamlit 1.57 · Pandas 3.0 · FFmpeg

As versões exatas estão no `requirements.txt`.

---

## Dataset

[Guns Computer Vision Model](https://universe.roboflow.com/sona-thc0d/guns-cabom) (autor: Sona), Roboflow Universe, no formato YOLOv8.

| Partição | Imagens |
|---|---|
| Treino | 11.870 (14.258 instâncias: 10.108 de arma de fogo e 4.150 de pessoa) |
| Validação | 1.508 |
| Teste | 949 (947 lidas; 1.066 instâncias) |

Confira a licença do dataset na página de origem antes de reutilizá-lo.

---

## Autores

Trabalho de Conclusão de Curso em Ciência da Computação, Centro Universitário de João Pessoa (UNIPÊ), João Pessoa/PB.

- Raul Ferreira de Aguiar Junior
- Erik de Sena Medeiros
- Igor Nascimento de Lima
- **Orientador:** José Raul de Brito Andrade

**Artigo/TCC:** *Detecção de armas de fogo com YOLOv8: prova de conceito com vistas à segurança escolar* **[ADICIONE AQUI O LINK PARA O PDF]**
