# Monitoramento Espacial Inteligente - Classificação de Infraestrutura Urbana (EuroSAT)

## Integrantes do Grupo
* Jéssica Witzler Costacurta - RM 99068
* Márcio Hitoshi Tahyra      - RM 552511

## 1. Definição do Problema (Indústria Espacial)
No contexto da Indústria Espacial e de Observação da Terra, o mapeamento autônomo do uso do solo por satélites é crucial para o planejamento urbano, logística e inteligência governamental. 

O desafio central deste projeto é classificar estruturas antropogênicas complexas usando dados ópticos do satélite **Sentinel-2**:
* `Highway` (Rodovias e estradas)
* `Industrial` (Galpões e complexos fabris)
* `Residential` (Casas e adensamentos urbanos)

Estas classes compartilham materiais com assinaturas de reflectância espectral muito semelhantes (asfalto, concreto e telhados cinzas). Portanto, o modelo não pode se apoiar apenas em cores brutas; ele é forçado a aprender **padrões geométricos, texturas e contextos espaciais**.

---

## 2. Dataset e Pré-processamento
Utilizamos o dataset **EuroSAT**, baseado nas bandas visíveis (RGB) do satélite Sentinel-2. 
* **Dimensões originais:** 64x64 pixels (onde cada pixel representa 10 metros de terreno real).
* **Divisão dos Dados:** 70% Treino, 15% Validação e 15% Teste de forma aleatória e estratificada.
* **Data Augmentation (Treino):** Aplicamos Giros Horizontais/Verticais aleatórios e rotações de até 15° para mitigar o risco de *overfitting* e simular diferentes órbitas e passagens do satélite sobre o terreno.
* **Normalização:** Ajustado conforme os padrões estatísticos do ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

---

## 3. Comparação entre Arquiteturas

Implementamos duas Convolutional Neural Networks (CNNs)

### Modelo 1: Baseline (Raso)
* **Estrutura:** 2 camadas convolucionais seguidas por MaxPool e uma camada densa final linear.
* **Desempenho:** Alcançou **85,25%** de acurácia máxima de validação.
* **Análise Técnica:** Por ser uma rede rasa, ela apresentou limitações severas na extração de características de alta ordem. O modelo falhou em atingir a meta estipulada de 88% porque confundia constantemente o asfalto das rodovias com os telhados das áreas industriais, comprovando que redes simples não resolvem problemas de espectros de cor similares.

### Modelo 2: Advanced (Profundo e Regularizado)
* **Estrutura:** 3 blocos convolucionais densos estruturados com **Batch Normalization** após cada convolução, seguidos por uma camada de classificação com **Dropout (50%)**.
* **Desempenho:** Alcançou **94,33%** de acurácia máxima de validação (Superando com folga a meta de 88%).
* **Análise Técnica:** A profundidade extra permitiu mapear linhas contínuas (estradas) vs. blocos massivos (indústrias). O *Batch Normalization* acelerou a convergência estabilizando os gradientes das texturas cinzas, e o *Dropout* forçou a rede a aprender caminhos redundantes, gerando um modelo com excelente poder de generalização e curvas de aprendizado estáveis.

---

## 4. Comparação dos Modelos
O **Modelo 2 (Advanced)** apresentou um desempenho drasticamente superior ao **Modelo 1 (Baseline)** devido a três fatores fundamentais:

### A. Profundidade e Extração de Características Complexas
Como as classes escolhidas (`Highway`, `Industrial` e `Residential`) compartilham assinaturas de cores muito parecidas (tons de cinza de asfalto, concreto e telhados), o problema não pode ser resolvido por histograma de cores brutas. 
* O **Modelo 1** possui apenas 2 camadas convolucionais rasas, limitando-se a extrair feições de baixa ordem (como bordas simples e cores planas). Por isso, ele confundia constantemente o asfalto das rodovias com a cobertura cinza dos galpões industriais.
* O **Modelo 2** conta com 3 blocos convolucionais profundos. Isso permitiu à rede criar uma hierarquia abstrata de filtros capazes de reconhecer **formas geométricas e contextos**: ele aprendeu que uma *Highway* é uma linha cinza contínua que corta a vegetação; que a zona *Industrial* é composta por blocos cinzas maciços e gigantescos; e que a zona *Residential* é um padrão fracionado de pequenos quadradinhos repetitivos.

### B. Estabilização via Batch Normalization
A introdução do `BatchNorm2d`. O Batch Normalization normaliza as ativações de cada lote durante o treino, o que impede que pequenas variações na iluminação ou contraste das fotos de satélite desestabilizem os gradientes. Isso acelerou o aprendizado e permitiu que a rede mapeasse as nuances texturais do concreto e asfalto sem divergir.

### C. Generalização com Dropout
O Modelo 1 não possuía nenhum mecanismo de regularização, o que o tornava propenso a flutuações e decoreba do padrão de treino. No Modelo 2, a aplicação de uma camada de `Dropout(0.5)` antes da saída forçou a rede a desligar aleatoriamente metade de seus neurônios a cada iteração de treino. Essa "dificuldade" artificial impediu que a rede dependesse de pixels ou filtros específicos, obrigando-a a aprender características redundantes e robustas. Ao desligar o Dropout na validação, o modelo mostrou um maior poder de generalização.
---

## Como Executar o Projeto

### 1. Instalar as Dependências
Certifique-se de ter o Python 3.10+ instalado. No terminal, execute:
```bash
pip install -r requirements.txt

```

### 2. Executar o Treinamento e Testes

Abra o notebook e execute todas as células em ordem. O dataset EuroSAT será baixado automaticamente e os pesos serão salvos como `melhor_modelo_satelite.pth`.

### 3. Rodar a Demonstração Funcional (Gradio)

Para abrir a interface web interativa e testar o modelo com novas imagens aéreas:

A interface do Gradio gerará um link local (e um link público temporário `share=True`) para você arrastar qualquer imagem e ver o modelo classificar ao vivo.

```