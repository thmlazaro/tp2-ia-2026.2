# Análise dos resultados (teste, n = 985)

## a) Desempenho

- Maior QWK médio c1–c5: **BERTimbau**; maior QWK no total: **BERTimbau**.
- Menor MAE médio c1–c5: **BERTimbau**; menor MAE no total: **BERTimbau**.
- TF-IDF + Ridge: pior competência C3 (QWK 0.457), melhor C4 (QWK 0.594).
- BERTimbau: pior competência C1 (QWK 0.558), melhor C4 (QWK 0.675).
- MariTalk (Sabiá-4): pior competência C1 (QWK 0.204), melhor C2 (QWK 0.483).

IC 95% (bootstrap, 1000 reamostras):

| modelo | QWK médio | IC 95% | QWK total | IC 95% |
|---|---|---|---|---|
| Trivial (moda) | 0.000 | [0.000, 0.000] | 0.000 | [0.000, 0.000] |
| TF-IDF + Ridge | 0.503 | [0.468, 0.534] | 0.623 | [0.586, 0.661] |
| BERTimbau | 0.607 | [0.581, 0.634] | 0.728 | [0.698, 0.758] |
| MariTalk (Sabiá-4) | 0.361 | [0.332, 0.388] | 0.437 | [0.401, 0.475] |

Comparação pareada (fração das reamostras em que A > B):

- Trivial (moda) > TF-IDF + Ridge: QWK médio 0.000 · QWK total 0.000
- Trivial (moda) > BERTimbau: QWK médio 0.000 · QWK total 0.000
- Trivial (moda) > MariTalk (Sabiá-4): QWK médio 0.000 · QWK total 0.000
- TF-IDF + Ridge > BERTimbau: QWK médio 0.000 · QWK total 0.000
- TF-IDF + Ridge > MariTalk (Sabiá-4): QWK médio 1.000 · QWK total 1.000
- BERTimbau > MariTalk (Sabiá-4): QWK médio 1.000 · QWK total 1.000

## b) Viés (previsto − real)

| modelo | C1 | C2 | C3 | C4 | C5 | TOTAL | média prevista (total) | média real |
|---|---|---|---|---|---|---|---|---|
| Trivial (moda) | -14.5 | -14.1 | +4.1 | -16.0 | +3.1 | -37.4 | 600.0 | 637.4 |
| TF-IDF + Ridge | -0.3 | +0.2 | +2.3 | +1.3 | +2.8 | +6.3 | 643.7 | 637.4 |
| BERTimbau | -3.5 | -5.2 | -6.3 | -6.2 | -8.2 | -29.4 | 608.0 | 637.4 |
| MariTalk (Sabiá-4) | -42.4 | -7.9 | -7.5 | -36.3 | -27.1 | -121.3 | 516.1 | 637.4 |

Viés no total por faixa da nota real:

- Trivial (moda): 0-400 (n=71): +365 · 400-600 (n=263): +102 · 600-800 (n=418): -74 · 800-1000 (n=233): -251
- TF-IDF + Ridge: 0-400 (n=71): +272 · 400-600 (n=263): +65 · 600-800 (n=418): -22 · 800-1000 (n=233): -91
- BERTimbau: 0-400 (n=71): +177 · 400-600 (n=263): -2 · 600-800 (n=418): -47 · 800-1000 (n=233): -92
- MariTalk (Sabiá-4): 0-400 (n=71): +120 · 400-600 (n=263): -55 · 600-800 (n=418): -143 · 800-1000 (n=233): -231

Desvio-padrão do total previsto vs real (compressão para a média):

- Trivial (moda): 0.0 vs 178.8
- TF-IDF + Ridge: 118.9 vs 178.8
- BERTimbau: 147.7 vs 178.8
- MariTalk (Sabiá-4): 144.2 vs 178.8

## c) Maiores erros no total

### TF-IDF + Ridge

- `essay_00040` · tema: Como melhorar a educação, sem valorizar o professor? · real 0 → previsto 680 (erro +680) · 201 palavras, 4 parágrafos, 250 tokens
  - real: C1 0, C2 0, C3 0, C4 0, C5 0 · previsto: C1 160, C2 160, C3 120, C4 120, C5 120
  - início: "Conhecimento sobre a realidade do brasileiro é para a política apenas números de lucro ou dívidas a serem pagas, pois são poucos que já passaram por escolas públicas e hoje nos representam, a base dos..."
- `essay_00059` · tema: O que podemos aprender com a prática esportiva? · real 0 → previsto 640 (erro +640) · 166 palavras, 5 parágrafos, 219 tokens
  - real: C1 0, C2 0, C3 0, C4 0, C5 0 · previsto: C1 120, C2 120, C3 120, C4 120, C5 160
  - início: "Olimpíadas: práticas de esportes em compentição, que ocorre de quatro em quatro anos, Período suficiente para Sabermos a importância do esporte em nossas vidas desde a infância até a velhices O esport..."
- `essay_00048` · tema: Violência e drogas: o papel do usuário · real 0 → previsto 600 (erro +600) · 198 palavras, 4 parágrafos, 261 tokens
  - real: C1 0, C2 0, C3 0, C4 0, C5 0 · previsto: C1 120, C2 120, C3 120, C4 120, C5 120
  - início: "Infelizmente, no Brasil, na maioria dos lugares onde vamos notamos o alto nível da violência. Apesar de existir conflitos em solo brasileiro desde o início de nossa colonização, não podemos deixar de ..."

### BERTimbau

- `essay_00079` · tema: O que podemos aprender com a prática esportiva? · real 0 → previsto 680 (erro +680) · 221 palavras, 4 parágrafos, 272 tokens
  - real: C1 0, C2 0, C3 0, C4 0, C5 0 · previsto: C1 120, C2 120, C3 120, C4 160, C5 160
  - início: "A prática de esporte é uma recomendação que todos os especialistas da área de saúde passam para as pessoas, e revelam que os benefícios são de grande plenitude, tanto na parte física como social. / A ON..."
- `essay_00059` · tema: O que podemos aprender com a prática esportiva? · real 0 → previsto 600 (erro +600) · 166 palavras, 5 parágrafos, 219 tokens
  - real: C1 0, C2 0, C3 0, C4 0, C5 0 · previsto: C1 120, C2 120, C3 120, C4 120, C5 120
  - início: "Olimpíadas: práticas de esportes em compentição, que ocorre de quatro em quatro anos, Período suficiente para Sabermos a importância do esporte em nossas vidas desde a infância até a velhices O esport..."
- `essay_00008` · tema: A terapia de reversão da orientação sexual · real 0 → previsto 600 (erro +600) · 326 palavras, 5 parágrafos, 451 tokens
  - real: C1 0, C2 0, C3 0, C4 0, C5 0 · previsto: C1 120, C2 120, C3 120, C4 120, C5 120
  - início: "A homofobia vem aumentando diariamente, praticada por pessoas que dispõem de uma série de informações, opiniões, mas se recusam a aceitar o próximo, sobretudo se ele for julgado como “diferente” do qu..."

### MariTalk (Sabiá-4)

- `essay_06417` · tema: Por que causas o jovem tem se mobilizado atualmente no Brasil? · real 800 → previsto 200 (erro -600) · 158 palavras, 4 parágrafos, 223 tokens
  - real: C1 200, C2 120, C3 160, C4 160, C5 160 · previsto: C1 120, C2 0, C3 0, C4 80, C5 0
  - início: "A crise econômica europeia foi originada da imprudência política-administrativa de países europeus como a Grécia, que gastavam mais do que arrecadavam, criando um déficit público. Esta crise com certe..."
- `essay_04563` · tema: Por que não há novas manifestações nas ruas? · real 1000 → previsto 440 (erro -560) · 224 palavras, 5 parágrafos, 318 tokens
  - real: C1 200, C2 200, C3 200, C4 200, C5 200 · previsto: C1 80, C2 120, C3 80, C4 80, C5 80
  - início: "Após as famosas manifestações de 2013, muitos achavam que o povo brasileiro havia se tornado politicamente consciente, abandonando seu comportamento apático, outrora conquistado , para se tornar mais ..."
- `essay_06222` · tema: O Brasil e o conflito: defesa do meio ambiente X desenvolvimento econmico · real 960 → previsto 440 (erro -520) · 224 palavras, 5 parágrafos, 286 tokens
  - real: C1 200, C2 200, C3 160, C4 200, C5 200 · previsto: C1 80, C2 120, C3 80, C4 80, C5 80
  - início: "O Brasil se sente confuso em relação a defender o meio ambiente ou se desenvolver economicamente, principalmente após a publicação do relatório do IPCC que aponta situações climáticas catastróficas, p..."

## d) Tamanho e truncamento (512 tokens)

| modelo | MAE total ≤512 | MAE total >512 | MAE médio ≤512 | MAE médio >512 |
|---|---|---|---|---|
| Trivial (moda) | 139.3 | 186.3 | 30.0 | 38.0 |
| TF-IDF + Ridge | 95.7 | 81.4 | 22.4 | 18.3 |
| BERTimbau | 92.4 | 69.9 | 21.7 | 16.7 |
| MariTalk (Sabiá-4) | 161.1 | 152.1 | 36.6 | 35.0 |

Nota real média: ≤512 → 623.8; >512 → 744.5.

## Concordância entre modelos (QWK entre previsões do total)

- TF-IDF + Ridge × BERTimbau: 0.754
- TF-IDF + Ridge × MariTalk (Sabiá-4): 0.380
- BERTimbau × MariTalk (Sabiá-4): 0.557

## Redações com nota total 0 (provavelmente anuladas)

- TF-IDF + Ridge: 9 redações com total 0 no teste; média prevista 564; acertou o zero em 0; previu total 0 em 0 redações do teste.
- BERTimbau: 9 redações com total 0 no teste; média prevista 453; acertou o zero em 0; previu total 0 em 0 redações do teste.
- MariTalk (Sabiá-4): 9 redações com total 0 no teste; média prevista 364; acertou o zero em 0; previu total 0 em 1 redações do teste.

## e) Limitações

- Temas: 100% das redações de teste têm tema visto no treino.
- Truncamento: 11.3% das redações de teste passam de 512 tokens.
- Desbalanceamento (fração do teste com nota 0, 40 ou 200): C1 6.2%, C2 12.8%, C3 7.7%, C4 22.4%, C5 22.3%
- MariTalk: 0 falhas em 985 (0.0%); custo R$ 13.63 (R$ 0.0138 por redação).
