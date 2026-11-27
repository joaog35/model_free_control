# Generalização modal da FNO na difusão magnética de Brauer

A FNO congelada de [`last.pt`](../../control_pinn/neural_operators/results/fno/last.pt) foi avaliada em malha fechada com seu próprio estado simulado e com os adaptadores do [avaliador Brauer](../../control_pinn/comparacao_operadores_brauer/avaliar_operadores.py). O replay do IPOPT e da FNO usa a mesma planta FEM P1 de 24 elementos, horizonte de 2 s, passo de 0,02 s e custo completo com termo terminal. O IPOPT é uma referência numérica local.

Para cada m de 6 a 12, foram usados os mesmos 100 pares-base inéditos do amostrador ID, com seed 20261126. A acrescenta o modo ao potencial inicial e B à referência, com amplitude normalizada de 0,05. A média conjunta dá peso igual aos gaps individuais definidos dos dois grupos. Os ICs pontuais de 95% são percentis de 2000 reamostragens, com seed 20261127 e A/B do mesmo ID mantidos juntos no bootstrap conjunto.

## Resultados

[PNG a 300 dpi](gap_medio_frequencia.png) · [PDF](gap_medio_frequencia.pdf) · Versão symlog em [PNG](gap_medio_frequencia_symlog.png) e [PDF](gap_medio_frequencia_symlog.pdf)

| m | Grupo | Válidos/total | Falhas FNO/IPOPT | J IPOPT ≤ 1e-10 | Média [%] | IC 95% [%] |
|---:|:---|---:|---:|---:|---:|:---|
| 6 | A | 100/100 | 0/0 | 0 | 2 | [1,63, 2,46] |
| 6 | B | 100/100 | 0/0 | 0 | 10,4 | [8,45, 12,6] |
| 6 | AB | 200/200 | 0/0 | 0 | 6,18 | [5,05, 7,51] |
| 7 | A | 100/100 | 0/0 | 0 | 5,81 | [4,6, 7,28] |
| 7 | B | 100/100 | 0/0 | 0 | 49,3 | [40,8, 58,8] |
| 7 | AB | 200/200 | 0/0 | 0 | 27,5 | [22,7, 33,1] |
| 8 | A | 100/100 | 0/0 | 0 | 8,99 | [7,46, 10,7] |
| 8 | B | 100/100 | 0/0 | 0 | 139 | [117, 164] |
| 8 | AB | 200/200 | 0/0 | 0 | 74 | [62,2, 87,1] |
| 9 | A | 100/100 | 0/0 | 0 | 12,9 | [10,7, 15,4] |
| 9 | B | 100/100 | 0/0 | 0 | 251 | [213, 292] |
| 9 | AB | 200/200 | 0/0 | 0 | 132 | [112, 154] |
| 10 | A | 100/100 | 0/0 | 0 | 13,8 | [11,4, 16,6] |
| 10 | B | 100/100 | 0/0 | 0 | 363 | [314, 416] |
| 10 | AB | 200/200 | 0/0 | 0 | 189 | [163, 216] |
| 11 | A | 100/100 | 0/0 | 0 | 14,4 | [11,9, 17,1] |
| 11 | B | 100/100 | 0/0 | 0 | 432 | [380, 488] |
| 11 | AB | 200/200 | 0/0 | 0 | 223 | [196, 252] |
| 12 | A | 100/100 | 0/0 | 0 | 11,1 | [9,22, 13,3] |
| 12 | B | 100/100 | 0/0 | 0 | 424 | [377, 474] |
| 12 | AB | 200/200 | 0/0 | 0 | 218 | [193, 244] |

Todos os casos entraram nas médias. A [auditoria](auditoria_gaps_negativos.json) registrou 0 diferenças de custo negativas. Para diferenças abaixo de −1e-8 com gap inferior a −0,01% ou indefinido, a auditoria repete o solver com partida Riccati e com partida pela trajetória da FNO. A tabela preserva os gaps originais.

- **Condição inicial (A)** passou de 2% em m=6 para 11,1% em m=12, com pico de 14,4% em m=11. Houve quedas em 11→12.
- **Referência (B)** passou de 10,4% em m=6 para 424% em m=12, com pico de 432% em m=11. Houve quedas em 11→12.
- **Conjunta (A + B)** passou de 6,18% em m=6 para 218% em m=12, com pico de 223% em m=11. Houve quedas em 11→12.

Um acréscimo de amplitude fixa no potencial gera amplitude de campo contínuo proporcional a m, de 0,207 T em m=6 até 0,415 T em m=12. No FEM, o campo da perturbação é a derivada por elemento da interpolação P1. Na malha usada, uma onda ocupa de 8 a 4 elementos na faixa testada. Os resultados combinam frequência, aumento da amplitude do campo e resolução espacial. As médias descrevem esta malha e estes pares. Os ICs são pontuais por frequência. O índice físico m conta meias-ondas no domínio e os 8 modos espectrais são a quantidade de coeficientes retidos nas camadas da rede.

## Reprodução

Na raiz do repositório, usando o ambiente Python com NumPy, SciPy, PyTorch, Matplotlib e CasADi/IPOPT:

```bash
python control_pinn/generalizacao_frequencia_fno/avaliar_frequencia.py --m-max 12 --workers 6
```

[Configuração e hashes](configuracao.json) · [Pares e coeficientes](casos.json) · [CSV individual](casos_individuais.csv) · [Tabela agregada](agregado.csv)
