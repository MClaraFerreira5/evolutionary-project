# Evolutionary Art Studio — Reconstrução Geométrica de Imagens

Projeto de **Algoritmos Evolucionários** para aproximação de imagens digitais utilizando primitivas geométricas semitransparentes (`Triângulos`, `Círculos/Elipses`, `Quadrados/Retângulos Rotacionáveis` e `Linhas`).

---

## Principais Diferenciais Científicos

1. **Função Fitness Perceptual Ponderada por Bordas (`perceptual_edge`)**:
   - Combina a métrica perceptual humana **Redmean** com um mapa de gradientes **Sobel $3\times 3$** pré-calculado, concentrando pressão seletiva em contornos e detalhes estruturais.
2. **Operadores em Espaço Real**:
   - **BLX-$\alpha$ Homólogo (`blend`)**: interpola coordenadas, raios, ângulos e cores RGBA entre genes compatíveis espacialmente próximos.
   - **Crossover Espacial 2D (`spatial`)**: particiona o plano geométrico $(x, y)$ preservando a ordem das camadas (*z-order*).
3. **Estratégia Evolucionária $(1 + \lambda)$ Adaptativa (`adaptive_es`)**:
   - Desbloqueio progressivo de camadas (*Coarse-to-Fine*), decaimento adaptativo da força de mutação e reestruturação opcional guiada por erro residual.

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
```

Os resultados (imagem HD vetorial `3x`, painel comparativo lado a lado, curva de convergência com a linha de meta de `91.54%` e `metrics_result.txt`) são salvos automaticamente em `data/output/`.
