# Roteiro da apresentação (15 min)

Gerado por `apresentacao/gerar_slides.py`. Tempos aproximados; a meta é terminar em até 15 min.

| Integrante | Slides | Tempo |
|---|---|---|
| Thales Lázaro | 1–3 | 2,7 min |
| Rafael Dayvid | 4–6 | 3,8 min |
| Vinícius Carvalho | 7–8 | 4,0 min |
| Pedro Peixoto | 9–13 | 4,2 min |

Total: 14,7 min (margem até 15).

## Slide 1 · Thales Lázaro · ~0,3 min

Bom dia. Somos Thales, Rafael, Vinícius e Pedro. Nosso trabalho compara duas formas de usar modelos de linguagem para corrigir redações do ENEM: ajustar um BERT em português e usar um LLM por API sem treino.

## Slide 2 · Thales Lázaro · ~1,2 min

Explicar as 5 competências e a escala. Dizer que o problema é uma regressão com 5 saídas e que as notas são ordinais. Fechar com a pergunta central: ajustar ou instruir.

## Slide 3 · Thales Lázaro · ~1,2 min

Corpus público e grande. Usamos os splits oficiais para comparar com a literatura. Mostrar o gráfico: as notas 0, 40 e 200 são raras, o que vai explicar parte dos erros. O teste nunca foi usado para escolher nada.

## Slide 4 · Rafael Dayvid · ~1,3 min

Dois modelos de linguagem, um de cada paradigma, mais dois baselines. A justificativa: o enunciado pede um pré-treinado; escolhemos dois porque a comparação entre ajustar e instruir é o ponto do trabalho.

## Slide 5 · Rafael Dayvid · ~1,2 min

Por que regressão: as notas são ordinais, errar por 40 é melhor que errar por 200. Mostrar a curva: a seleção da época é feita no dev, nunca no teste.

## Slide 6 · Rafael Dayvid · ~1,3 min

O LLM não é treinado. A confiabilidade vem do código: validação, novas tentativas e cache. Mencionar que medimos o custo antes de rodar e que ficou dentro do orçamento.

## Slide 7 · Vinícius Carvalho · ~1,0 min

Explicar o QWK em uma frase e por que é a principal. O trivial vai mostrar que o MAE sozinho engana.

## Slide 8 · Vinícius Carvalho · ~3,0 min

Rodar a demo. Usar o botão de exemplo para mostrar a nota humana. Ler uma justificativa do MariTalk em voz alta. Se a rede cair, usar o vídeo.

## Slide 9 · Pedro Peixoto · ~1,0 min

Ler a ordem dos modelos e a linha destacada. Apontar o trivial: por isso o QWK é a métrica principal.

## Slide 10 · Pedro Peixoto · ~0,6 min

Mostrar onde cada modelo erra mais. No MariTalk, a C1: ele é rígido com a gramática.

## Slide 11 · Pedro Peixoto · ~0,8 min

O LLM aplica a matriz ao pé da letra e não conhece a calibração dos corretores do corpus. Os supervisionados aprenderam a média e evitam os extremos.

## Slide 12 · Pedro Peixoto · ~0,8 min

Ser honesto sobre as limitações, cada uma com número. Os temas repetidos são a principal ressalva para os supervisionados.

## Slide 13 · Pedro Peixoto · ~1,0 min

Fechar respondendo à pergunta do início: ajustar dá notas melhores; instruir dá explicações. Agradecer e abrir para perguntas.

## Perguntas prováveis da professora (e respostas com números)

**Por que regressão e não classificação em 6 classes?**  
As notas são ordinais: errar 160 por 120 é menos grave que por 0. A regressão com erro quadrático penaliza pela distância, como o QWK.

**Por que o QWK e não só a acurácia ou o MAE?**  
O trivial tem QWK 0 e MAE médio 30,9, menor que o do MariTalk (36,4). O QWK desconta o acaso e é o padrão da literatura de AES.

**O teste foi usado para escolher algo?**  
Não. A época do BERTimbau e o alpha do TF-IDF foram escolhidos no dev. O teste só entra no avaliacao.py.

**Por que o MariTalk foi pior?**  
Ele não viu as notas do corpus: é severo (−121 pontos no total, pior na C1). Os supervisionados aprenderam a calibração dos corretores, e os temas do teste aparecem no treino.

**E o truncamento em 512 tokens?**  
Afeta 11,3% do teste. MAE total do BERTimbau: 92,4 (curtas) e 69,9 (longas).

**Quanto custou e é reprodutível?**  
R$ 13,63 para 985 redações. Temperatura 0 e cache de todas as respostas: rodar de novo não custa nada e devolve as mesmas notas.

**O que fariam diferente?**  
Few-shot no prompt para calibrar o MariTalk, split por tema, várias sementes, e tratar a anulação à parte.

**Os temas repetidos não inflam o resultado?**  
Sim, é uma limitação: 100% do teste tem tema visto. Usamos os splits oficiais para comparar com a literatura; um split por tema é trabalho futuro.
