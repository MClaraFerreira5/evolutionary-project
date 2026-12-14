# Evolutionary Art Studio — Reconstrução Geométrica de Imagens

Projeto de **Algoritmos Evolucionários** para aproximação de imagens digitais utilizando primitivas geométricas semitransparentes (`Triângulos`, `Círculos/Elipses`, `Quadrados/Retângulos Rotacionáveis` e `Linhas`).

---

## Principais Diferenciais Científicos

1. **7 Funções Fitness Perceptuais e Estruturais (`ssim_lab`, `ssim`, `lab`, `perceptual_edge`, `redmean`, `mse`, `l1`)**:
   - Inclui índice de similaridade estrutural **SSIM** em janelas suaves $9\times 9$, distância cromática uniforme **CIE $L^*a^*b^*$ ($\Delta E^*$)** via LUT vetorizada, o híbrido **`ssim_lab`** ponderado por bordas **Sobel $3\times 3$** e a métrica **Redmean**.
2. **Auto-Adaptação Endógena de Taxas de Mutação (Estilo `jDE`)**:
   - Todos os algoritmos (`genetic_algo`, `adaptive_es`, `jde` e `moea`) co-evoluem automaticamente suas taxas e amplitudes de mutação ($p_m, \sigma_m, p_{\text{med}}, p_{\text{respawn}}, F_i, CR_i$) por sobrevivência com perturbação estocástica $\tau$ (Brest et al., 2006).
3. **Operadores em Espaço Real**:
   - **BLX-$\alpha$ Homólogo (`blend`)**: interpola coordenadas, raios, ângulos e cores RGBA entre genes compatíveis espacialmente próximos.
   - **Crossover Espacial 2D (`spatial`)**: particiona o plano geométrico $(x, y)$ preservando a ordem das camadas (*z-order*).
3. **Estratégia Evolucionária $(1 + \lambda)$ Adaptativa (`adaptive_es`)**:
   - Desbloqueio progressivo de camadas (*Coarse-to-Fine*), decaimento adaptativo da força de mutação e reestruturação opcional guiada por erro residual.
4. **Evolução Diferencial Auto-Adaptativa com Genoma Multiforma (`jde` / `de`)**:
   - Unifica os dois artigos base mapeando as 4 primitivas heterogêneas (`triangle`, `circle`, `rectangle`, `line`) em um tensor real homólogo normalizado em $[0, 1]^{N \times 17}$ (preservando centro espacial, escala e cor RGBA mesmo durante transições entre formas) e co-evoluindo automaticamente $F_i$ e $CR_i$ por indivíduo via **jDE** (Brest et al., 2006) ou parâmetros fixos via **DE** clássico.
5. **Tiling Espacial Anti-Costura (Zamuda & Brest — `TiledEvolution`)**:
   - Acelera a convergência dividindo a imagem em grade $G \times G$ ($2\times 2, 3\times 3, 4\times 4$) com alocação de formas ponderada por bordas Sobel e elimina as "costuras de Zamuda" via **margem de sobreposição + *backdrop* contextual RGBA** (`overlap_only`), **tiling inicial + refinamento global** (`initial_then_global`) ou o **híbrido completo** (`overlap_and_global`), funcionando sobre qualquer um dos 3 algoritmos.
6. **Otimização Multiobjetivo Qualidade × Bytes/Formas vs. JPEG & WebP (`moea` — Trabalho Futuro de Zamuda)**:
   - Motor **NSGA-II + jDE Multiforma** com arquivo externo exato de Pareto e serializador vetorial binário real (`.evg` com compressão de entropia `zlib`), comparando a curva Taxa-Distorção evolucionária diretamente contra **JPEG** e **WebP** no mesmo orçamento de bytes (`pareto_vs_jpeg_webp.png`, `comparacao_codecs_mesmo_tamanho.png` e `pareto_front.csv`).

---

## Como Configurar e Rodar (Anaconda)

No **Anaconda Prompt**, dentro da pasta do projeto:

```bash
conda create -n evo-art python=3.11 -y
conda activate evo-art
pip install -r requirements.txt
```

### 1. Abrir a Interface Gráfica Interativa (Modo Escuro)
```bash
python main.py
```

### 2. Rodar Experimentos pelo Terminal (Modo CLI)
```bash
# Estratégia Adaptativa (1+lambda) por 10.000 gerações
python main.py --cli --image data/input/sua_imagem.png --algo adaptive_es --generations 10000

# Algoritmo Genético com Crossover BLX-alpha vs Espacial 2D
python main.py --cli --image data/input/sua_imagem.png --algo genetic_algo --crossover blend --generations 1000
python main.py --cli --image data/input/sua_imagem.png --algo genetic_algo --crossover spatial --generations 1000

# jDE Auto-Adaptativo vs DE Clássico no Genoma Multiforma
python main.py --cli --image data/input/sua_imagem.png --algo jde --de-strategy current-to-best/1 --generations 1000
python main.py --cli --image data/input/sua_imagem.png --algo de --de-strategy rand/1 --de-f 0.5 --de-cr 0.9 --generations 1000

# Tiling Espacial (Costura de Zamuda): Sobreposição, Fase Inicial + Global ou Híbrido
python main.py --cli --algo jde --tiling overlap_and_global --tile-grid 2 --tile-overlap 0.20 --tile-global-ratio 0.30 --generations 2000
python main.py --cli --algo jde --tiling overlap_only --tile-grid 2 --tile-overlap 0.20 --generations 2000
python main.py --cli --algo jde --tiling initial_then_global --tile-grid 2 --tile-global-ratio 0.30 --generations 2000

# Multiobjetivo (Qualidade x Bytes .evg ou Nº Formas) comparado com JPEG e WebP no mesmo tamanho
python main.py --cli --algo moea --mo-metric bytes --generations 2000
python main.py --cli --algo moea --mo-metric shapes --generations 2000

# Fitness Perceptual/Estrutural SSIM + CIELAB com Auto-Adaptação de Taxas (estilo jDE)
python main.py --cli --algo adaptive_es --fitness ssim_lab --adaptive-mut true --generations 5000
python main.py --cli --algo genetic_algo --fitness ssim --adaptive-mut true --generations 2000
```

Os resultados (imagem HD vetorial `3x`, painel comparativo lado a lado, curva de convergência com a linha de meta de `91.54%` e `metrics_result.txt`) são salvos automaticamente em `data/output/`.
