"""Gera apresentacao/apresentacao_tp2.pdf (slides 16:9) e apresentacao/roteiro.md.

Os números vêm de results/ (mesmos arquivos do relatório). Uso, na raiz:
  python src/avaliacao.py && python src/analise.py && python apresentacao/gerar_slides.py
"""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

RAIZ = Path(__file__).resolve().parents[1]
RES, FIG = RAIZ / "results", RAIZ / "results" / "figuras"
W, H = 33.867 * cm, 19.05 * cm

for pasta, r, b, i in [("C:/Windows/Fonts/", "arial.ttf", "arialbd.ttf", "ariali.ttf"),
                       ("/usr/share/fonts/truetype/dejavu/", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf",
                        "DejaVuSans-Oblique.ttf")]:
    if Path(pasta, r).exists():
        pdfmetrics.registerFont(TTFont("Sans", pasta + r))
        pdfmetrics.registerFont(TTFont("Sans-B", pasta + b))
        pdfmetrics.registerFont(TTFont("Sans-I", pasta + i))
        break
from reportlab.lib.fonts import addMapping  # noqa: E402
addMapping("Sans", 0, 0, "Sans"); addMapping("Sans", 1, 0, "Sans-B")
addMapping("Sans", 0, 1, "Sans-I"); addMapping("Sans", 1, 1, "Sans-B")

AZUL = colors.HexColor("#1f3a5f")
CLARO = colors.HexColor("#e8eef6")
VERDE = colors.HexColor("#2e7d4f")
LARANJA = colors.HexColor("#c27c0e")
CINZA = colors.HexColor("#666666")

ler = lambda n: json.loads((RES / n).read_text(encoding="utf-8")) if (RES / n).exists() else None  # noqa: E731
EST, AN, MT, BT, BASE = (ler(n) for n in ["estatisticas_dados.json", "analise.json", "maritalk_resumo.json",
                                          "bertimbau_treino.json", "baselines_info.json"])
TAB = pd.read_csv(RES / "tabela_final.csv")
MODELOS = list(dict.fromkeys(TAB["modelo"]))
TEM_BERT = "bertimbau" in MODELOS
NOME = {"trivial": "Trivial (moda)", "tfidf": "TF-IDF + Ridge", "bertimbau": "BERTimbau",
        "maritalk": "MariTalk (Sabiá-4)"}
C = ["c1", "c2", "c3", "c4", "c5"]


def m(mo, alvo, met):
    t = TAB[TAB.modelo == mo].set_index("alvo")[met]
    return float(t[C].mean()) if alvo == "medio" else float(t[alvo])


br = lambda x, k=3: f"{x:.{k}f}".replace(".", ",")  # noqa: E731
pct = lambda x, k=0: f"{100 * x:.{k}f}".replace(".", ",") + "%"  # noqa: E731
sinal = lambda x, k=0: f"{x:+.{k}f}".replace(".", ",").replace("-", "−")  # noqa: E731
reais = [mo for mo in MODELOS if mo != "trivial"]
ranking = sorted(reais, key=lambda mo: -m(mo, "medio", "QWK"))
V, TAM, ZERO = AN["vies"], AN["tamanho"], AN["notas_zero"]
DIFICIL = TAB[TAB.alvo.isin(C) & TAB.modelo.isin(reais)].groupby("alvo")["QWK"].mean().idxmin()

sTxt = ParagraphStyle("t", fontName="Sans", fontSize=19, leading=26, alignment=TA_LEFT)
sPeq = ParagraphStyle("p", parent=sTxt, fontSize=15, leading=20)
sCell = ParagraphStyle("c", fontName="Sans", fontSize=14, leading=17)
sCellB = ParagraphStyle("cb", parent=sCell, fontName="Sans-B", textColor=colors.white)

cv = canvas.Canvas(str(RAIZ / "apresentacao" / "apresentacao_tp2.pdf"), pagesize=(W, H))
cv.setTitle("Correção automática de redações do ENEM com modelos de linguagem")
cv.setAuthor("Thales Lázaro, Rafael Dayvid, Pedro Peixoto, Vinícius Carvalho")
num = [0]
roteiro = []


def md(t):
    import re
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', t)
    return re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<i>\1</i>", t)


def slide(titulo, quem=None):
    if num[0]:
        cv.showPage()
    num[0] += 1
    cv.setFillColor(colors.white); cv.rect(0, 0, W, H, fill=1, stroke=0)
    cv.setFillColor(AZUL); cv.rect(0, H - 2.6 * cm, W, 2.6 * cm, fill=1, stroke=0)
    cv.setFillColor(colors.white); cv.setFont("Sans-B", 28)
    cv.drawString(1.5 * cm, H - 1.75 * cm, titulo)
    cv.setFillColor(CINZA); cv.setFont("Sans", 11)
    cv.drawString(1.5 * cm, 0.7 * cm, "TP2 · IA 2026.2 · Correção automática de redações do ENEM")
    cv.drawRightString(W - 1.5 * cm, 0.7 * cm, str(num[0]))
    if quem:
        cv.drawRightString(W - 1.5 * cm, H - 3.3 * cm, quem)


def bullets(itens, x=1.6 * cm, y=H - 3.9 * cm, largura=None, estilo=sTxt, esp=0.35 * cm):
    largura = largura or (W - 3.2 * cm)
    for it in itens:
        p = Paragraph("• " + md(it), estilo)
        _, h = p.wrap(largura, H)
        p.drawOn(cv, x, y - h)
        y -= h + esp
    return y


def figura(arq, x, y, w):
    p = FIG / arq
    if not p.exists():
        cv.setFont("Sans-I", 14); cv.setFillColor(CINZA)
        cv.drawString(x, y + 2 * cm, f"[figura {arq} pendente]")
        return
    from reportlab.lib.utils import ImageReader
    img = ImageReader(str(p))
    iw, ih = img.getSize()
    cv.drawImage(img, x, y, w, w * ih / iw, preserveAspectRatio=True, mask="auto")


def tabela(cab, linhas, x, y, larguras, destaque=None):
    dados = [[Paragraph(md(c), sCellB) for c in cab]] + [[Paragraph(md(str(c)), sCell) for c in l] for l in linhas]
    t = Table(dados, colWidths=[w * cm for w in larguras])
    st = [("BACKGROUND", (0, 0), (-1, 0), AZUL), ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cfcfcf")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]
    if destaque is not None:
        st.append(("BACKGROUND", (0, destaque), (-1, destaque), CLARO))
    t.setStyle(TableStyle(st))
    _, h = t.wrap(W, H)
    t.drawOn(cv, x, y - h)
    return y - h


def fala(quem, minutos, texto):
    roteiro.append((num[0], quem, minutos, texto))


I1, I2, I3, I4 = "Thales Lázaro", "Rafael Dayvid", "Vinícius Carvalho", "Pedro Peixoto"

# 1 · capa
slide("")
cv.setFillColor(AZUL); cv.rect(0, 0, W, H, fill=1, stroke=0)
cv.setFillColor(colors.white)
cv.setFont("Sans-B", 38); cv.drawCentredString(W / 2, H * 0.62, "Correção automática de redações do ENEM")
cv.setFont("Sans", 24); cv.drawCentredString(W / 2, H * 0.53, "BERTimbau × MariTalk (Sabiá-4) × baselines no Extended Essay-BR")
cv.setFont("Sans-B", 18)
cv.drawCentredString(W / 2, H * 0.36, "Thales Lázaro · Rafael Dayvid · Pedro Peixoto · Vinícius Carvalho")
cv.setFont("Sans", 15)
cv.drawCentredString(W / 2, H * 0.29, "Inteligência Artificial 2026.2 · UFSJ · Profa. Érica Carvalho")
cv.drawCentredString(W / 2, H * 0.23, "github.com/thmlazaro/tp2-ia-2026.2")
fala(I1, 0.3, "Bom dia. Somos Thales, Rafael, Vinícius e Pedro. Nosso trabalho compara duas formas de usar modelos de linguagem para "
     "corrigir redações do ENEM: ajustar um BERT em português e usar um LLM por API sem treino.")

# 2 · problema
slide("O problema", I1)
bullets(["Redação do ENEM: texto dissertativo-argumentativo corrigido em **5 competências**, cada uma de **0 a 200, "
         "de 40 em 40** (total até 1000).",
         "C1 norma padrão · C2 tema e estrutura · C3 argumentação · C4 coesão · C5 proposta de intervenção.",
         "Correção humana é cara e lenta; quem treina em casa quase não recebe retorno.",
         "**Tarefa:** dado o texto, prever as 5 notas (correção automática, *AES*).",
         "**Pergunta:** o que funciona melhor: **ajustar** um modelo pré-treinado com redações corrigidas, ou "
         "**instruir** um LLM sem treino?"])
fala(I1, 1.2, "Explicar as 5 competências e a escala. Dizer que o problema é uma regressão com 5 saídas e que "
     "as notas são ordinais. Fechar com a pergunta central: ajustar ou instruir.")

# 3 · dados
slide("Dados: Extended Essay-BR", I1)
d = EST
y = bullets([f"**{d['corpus_total']} redações** no modelo do ENEM, corrigidas por especialistas,{d['temas']['treino']} temas "
             "(Marinho, Anchiêta e Moura, JIDM 2022; licença MIT).",
             f"Splits oficiais dos autores: **{d['final']['train']} / {d['final']['dev']} / {d['final']['test']}** "
             "(treino / dev / teste) após a limpeza.",
             f"Limpeza: {d['verificacao_antes']['train']['vazias'] + d['verificacao_antes']['test']['vazias']} "
             f"redações vazias e {d['duplicatas']['removidas']['train']} duplicatas removidas; "
             "**teste congelado**.",
             f"Notas concentradas em 120 e 160; {pct(d['tokens']['test']['frac_maior_512'], 1)} do teste passa "
             "de 512 *tokens*."], estilo=sPeq)
figura("dist_notas.png", 3.5 * cm, 1.2 * cm, 27 * cm)
fala(I1, 1.2, "Corpus público e grande. Usamos os splits oficiais para comparar com a literatura. Mostrar o "
     "gráfico: as notas 0, 40 e 200 são raras, o que vai explicar parte dos erros. O teste nunca foi usado para "
     "escolher nada.")

# 4 · modelos
slide("Quatro modelos, mesmas redações", I2)
tabela(["Modelo", "Como funciona", "Por que"], [
    ["**BERTimbau**", "BERT em português ajustado (*fine-tuning*) como regressão com 5 saídas",
     "melhor BERT para português; cabe na GPU gratuita"],
    ["**MariTalk (Sabiá-4)**", "LLM via API, *zero-shot*: recebe a matriz do ENEM e devolve JSON com notas, "
     "justificativas e sugestões", "LLM brasileiro; não precisa de dados; explica a nota"],
    ["**TF-IDF + Ridge**", "frequência de palavras e bigramas + regressão linear", "baseline clássico, 25 s na CPU"],
    ["**Trivial**", "sempre a nota mais comum (120)", "mostra por que o MAE engana"],
], 1.6 * cm, H - 3.9 * cm, [6.5, 14.5, 9.6])
fala(I2, 1.3, "Dois modelos de linguagem, um de cada paradigma, mais dois baselines. A justificativa: o "
     "enunciado pede um pré-treinado; escolhemos dois porque a comparação entre ajustar e instruir é o ponto do "
     "trabalho.")

# 5 · BERTimbau
slide("BERTimbau: fine-tuning", I2)
hp = BT["hiperparametros"] if BT else {"learning_rate": 2e-5, "num_train_epochs": 4, "per_device_train_batch_size": 8}
y = bullets(["`neuralmind/bert-base-portuguese-cased` (110 M parâmetros) + camada linear com **5 saídas**.",
             "Regressão: notas ÷ 200; na previsão, × 200 e arredonda ao múltiplo de 40.",
             f"lr {hp['learning_rate']}, {hp['num_train_epochs']} épocas, batch {hp['per_device_train_batch_size']}, "
             "fp16, 512 *tokens*, semente 42.",
             "Melhor época escolhida pelo **QWK médio no dev**"
             + (f" ({br(BT['melhor_qwk_medio_dev'])}); treino de {br(BT['duracao_treino_s'] / 60, 1)} min na T4."
                if BT else "; Colab com GPU T4.")],
            largura=15 * cm, estilo=sPeq)
figura("bertimbau_treino.png", 17.3 * cm, 3.0 * cm, 15 * cm)
fala(I2, 1.2, "Por que regressão: as notas são ordinais, errar por 40 é melhor que errar por 200. Mostrar a "
     "curva: a seleção da época é feita no dev, nunca no teste.")

# 6 · MariTalk
slide("MariTalk: prompt e confiabilidade", I2)
bullets(["*Prompt* de sistema: papel de corretor do ENEM, descrição das 5 competências e dos níveis, "
         "fuga ao tema = 0, **resposta só em JSON**.",
         "Temperatura 0 (0,3 só ao repetir) · o código **valida** cada resposta (5 notas em {0, …, 200}) e **recalcula o total**.",
         "Até 3 novas tentativas, espera crescente no erro 429, *cache* em disco (nunca paga duas vezes).",
         "Piloto com 5 redações → estimativa de custo → lote completo.",
         f"Resultado: **{MT['ok']}/{MT['n']} redações válidas, {MT['falhas']} falhas**, custo "
         f"**R$ {br(MT['custo_estimado_rs'], 2)}** (R$ {br(MT['custo_estimado_rs'] / MT['ok'], 4)} por redação)."])
fala(I2, 1.3, "O LLM não é treinado. A confiabilidade vem do código: validação, novas tentativas e cache. "
     "Mencionar que medimos o custo antes de rodar e que ficou dentro do orçamento.")

# 7 · avaliação
slide("Como avaliamos", I3)
bullets(["Um único script (`avaliacao.py`) para todos os modelos, nas **mesmas "
         f"{int(TAB['n'].iloc[0])} redações de teste**; ele recusa se faltar previsão.",
         "**QWK** (kappa quadrático): concordância com o humano descontando o acaso; 1 = perfeito, 0 = acaso. "
         "**Métrica principal.**",
         "**MAE**: erro médio em pontos. **Acurácia exata** e **com tolerância** (±80 por competência, ±100 no "
         "total, o limite do ENEM para chamar um terceiro corretor).",
         "Intervalos de confiança de 95% por *bootstrap* (1000 reamostras)."])
fala(I3, 1.0, "Explicar o QWK em uma frase e por que é a principal. O trivial vai mostrar que o MAE sozinho "
     "engana.")

# 8 · demo
slide("Demonstração ao vivo", I3)
bullets(["`streamlit run app/app.py`",
         "1. **Carregar redação de exemplo** (do dev, com a nota humana).",
         "2. Modelo: **Ambos** → **Corrigir**.",
         "3. Notas lado a lado + justificativas e sugestões do MariTalk + tabela de diferença.",
         "4. Colar uma redação curta → aviso; sem internet → mensagem clara, o BERTimbau continua.",
         "Plano B: vídeo gravado da demo (sem depender de rede)."])
fala(I3, 3.0, "Rodar a demo. Usar o botão de exemplo para mostrar a nota humana. Ler uma justificativa do "
     "MariTalk em voz alta. Se a rede cair, usar o vídeo.")

# 9 · resultados tabela
slide("Resultados no teste", I4)
linhas = [[NOME[mo], br(m(mo, "medio", "QWK")), br(m(mo, "total", "QWK")), br(m(mo, "medio", "MAE"), 1),
           br(m(mo, "total", "MAE"), 1), pct(m(mo, "total", "Acc_tol"))] for mo in MODELOS]
yb = tabela(["Modelo", "QWK médio C1–C5", "QWK total", "MAE médio C1–C5", "MAE total", "Acurácia ±100 (total)"],
            linhas, 1.6 * cm, H - 3.9 * cm, [7.2, 4.8, 4, 5, 4, 5.6], destaque=MODELOS.index(ranking[0]) + 1)
bullets([f"Ordem pelo QWK médio: " + " > ".join(f"**{NOME[mo]}**" for mo in ranking) + ".",
         f"O trivial tem QWK 0, mas MAE médio {br(m('trivial', 'medio', 'MAE'), 1)}: **menor que o do MariTalk** "
         f"({br(m('maritalk', 'medio', 'MAE'), 1)}). O MAE sozinho engana."], y=yb - 0.6 * cm)
fala(I4, 1.0, "Ler a ordem dos modelos e a linha destacada. Apontar o trivial: por isso o QWK é a métrica "
     "principal.")

# 10 · por competência
slide("Por competência", I4)
figura("qwk_por_competencia.png", 1.4 * cm, 2.2 * cm, 20 * cm)
pc = AN["desempenho"]["pior_competencia_qwk"]
bullets([f"Competência mais difícil na média: **{DIFICIL.upper()}**."]
        + [f"{NOME[mo]}: pior **{pc[mo].upper()}** ({br(m(mo, pc[mo], 'QWK'))})" for mo in reais],
        x=22 * cm, largura=10.5 * cm, estilo=sPeq)
fala(I4, 0.6, "Mostrar onde cada modelo erra mais. No MariTalk, a C1: ele é rígido com a gramática.")

# 11 · viés
slide("O MariTalk é mais severo", I4)
figura("vies_por_competencia.png", 1.4 * cm, 2.4 * cm, 19 * cm)
bullets([f"Nota total média: **{br(V['maritalk']['total']['media_prev'], 0)}** (MariTalk) × "
         f"**{br(V['maritalk']['total']['media_real'], 0)}** (humanos): {sinal(V['maritalk']['total']['vies'])} pontos.",
         f"Dá nota menor que a humana em **{pct(V['maritalk']['total']['frac_abaixo'])}** das redações.",
         "Supervisionados com viés bem menor ("
         + ", ".join(f"{NOME[mo].split(' ')[0]} {sinal(V[mo]['total']['vies'])}" for mo in reais if mo != "maritalk")
         + "), mas **regridem à média**: sobem as fracas, descem as excelentes."],
        x=21 * cm, largura=11.5 * cm, estilo=sPeq)
fala(I4, 0.8, "O LLM aplica a matriz ao pé da letra e não conhece a calibração dos corretores do corpus. Os "
     "supervisionados aprenderam a média e evitam os extremos.")

# 12 · erros e limitações
slide("Erros e limitações", I4)
bullets([f"**Redações anuladas** (nota 0): {ZERO['tfidf']['n_real_zero']} no teste; **nenhum modelo acerta "
         "nenhuma**. Parecem redações normais.",
         f"Maior erro do MariTalk: redação sobre a crise europeia com tema de mobilização juvenil: humanos "
         f"{AN['maiores_erros']['maritalk'][0]['real']['total']}, MariTalk "
         f"{AN['maiores_erros']['maritalk'][0]['previsto']['total']} (fuga ao tema?).",
         f"**Temas repetidos**: {pct(AN['limitacoes']['frac_teste_tema_visto_no_treino'])} do teste tem tema visto "
         "no treino (favorece os supervisionados).",
         f"**Truncamento**: {pct(AN['limitacoes']['frac_teste_maior_512'], 1)} do teste passa de 512 *tokens*"
         + (f"; MAE total do BERTimbau {br(TAM['bertimbau']['<=512']['mae_total'], 0)} (curtas) × "
            f"{br(TAM['bertimbau']['>512']['mae_total'], 0)} (longas)." if TEM_BERT else "."),
         "Uma semente, um *prompt*, uma nota humana por redação."])
fala(I4, 0.8, "Ser honesto sobre as limitações, cada uma com número. Os temas repetidos são a principal "
     "ressalva para os supervisionados.")

# 13 · conclusões
slide("Conclusões", I4)
conc = [f"**{NOME[ranking[0]]}** teve a maior concordância com os humanos (QWK médio "
        f"{br(m(ranking[0], 'medio', 'QWK'))})."]
if TEM_BERT and ranking[0] != "bertimbau":
    conc.append(f"O BERTimbau ficou em QWK {br(m('bertimbau', 'medio', 'QWK'))}.")
conc += [f"O **MariTalk sem treino** chega a QWK {br(m('maritalk', 'medio', 'QWK'))}: acima do acaso, mas "
         "severo e menos preciso.",
         "Mas é o único que **explica a nota e sugere melhorias**: valor pedagógico.",
         "**Proposta:** modelo supervisionado para a nota + LLM para o retorno escrito.",
         "Futuro: *few-shot* no LLM, separar teste por tema, ler a redação inteira."]
bullets(conc)
fala(I4, 1.0, "Fechar respondendo à pergunta do início: ajustar dá notas melhores; instruir dá explicações. "
     "Agradecer e abrir para perguntas.")

# 14 · obrigado
slide("Obrigado! Perguntas?")
cv.setFont("Sans", 20); cv.setFillColor(colors.black)
cv.drawCentredString(W / 2, H / 2, "Código, dados processados, resultados e relatório:")
cv.setFont("Sans-B", 22); cv.drawCentredString(W / 2, H / 2 - 1.3 * cm, "github.com/thmlazaro/tp2-ia-2026.2")
cv.save()

# ============================================================ roteiro
QW = {mo: br(m(mo, "medio", "QWK")) for mo in MODELOS}
L = ["# Roteiro da apresentação (15 min)\n",
     "Gerado por `apresentacao/gerar_slides.py`. Tempos aproximados; a meta é terminar em até 15 min.\n",
     "| Integrante | Slides | Tempo |\n|---|---|---|"]
for q in [I1, I2, I3, I4]:
    sl = [s for s, quem, _, _ in roteiro if quem == q]
    L.append(f"| {q} | {min(sl)}–{max(sl)} | {br(sum(mi for _, quem, mi, _ in roteiro if quem == q), 1)} min |")
L.append(f"\nTotal: {br(sum(r[2] for r in roteiro), 1)} min (margem até 15).\n")
for s, quem, mi, t in roteiro:
    L.append(f"## Slide {s} · {quem} · ~{br(mi, 1)} min\n\n{t}\n")
L.append("## Perguntas prováveis da professora (e respostas com números)\n")
perg = [
    ("Por que regressão e não classificação em 6 classes?",
     "As notas são ordinais: errar 160 por 120 é menos grave que por 0. A regressão com erro quadrático "
     "penaliza pela distância, como o QWK."),
    ("Por que o QWK e não só a acurácia ou o MAE?",
     f"O trivial tem QWK 0 e MAE médio {br(m('trivial', 'medio', 'MAE'), 1)}, menor que o do MariTalk "
     f"({br(m('maritalk', 'medio', 'MAE'), 1)}). O QWK desconta o acaso e é o padrão da literatura de AES."),
    ("O teste foi usado para escolher algo?",
     "Não. A época do BERTimbau e o alpha do TF-IDF foram escolhidos no dev. O teste só entra no avaliacao.py."),
    ("Por que o MariTalk foi pior?",
     f"Ele não viu as notas do corpus: é severo ({sinal(V['maritalk']['total']['vies'])} pontos no total, "
     f"pior na C1). Os supervisionados aprenderam a calibração dos corretores, e os temas do teste aparecem no treino."),
    ("E o truncamento em 512 tokens?",
     f"Afeta {pct(AN['limitacoes']['frac_teste_maior_512'], 1)} do teste. "
     + (f"MAE total do BERTimbau: {br(TAM['bertimbau']['<=512']['mae_total'], 1)} (curtas) e "
        f"{br(TAM['bertimbau']['>512']['mae_total'], 1)} (longas)." if TEM_BERT else "Ver análise.")),
    ("Quanto custou e é reprodutível?",
     f"R$ {br(MT['custo_estimado_rs'], 2)} para {MT['ok']} redações. Temperatura 0 e cache de todas as respostas: "
     "rodar de novo não custa nada e devolve as mesmas notas."),
    ("O que fariam diferente?",
     "Few-shot no prompt para calibrar o MariTalk, split por tema, várias sementes, e tratar a anulação à parte."),
    ("Os temas repetidos não inflam o resultado?",
     f"Sim, é uma limitação: {pct(AN['limitacoes']['frac_teste_tema_visto_no_treino'])} do teste tem tema visto. "
     "Usamos os splits oficiais para comparar com a literatura; um split por tema é trabalho futuro."),
]
for q, a in perg:
    L.append(f"**{q}**  \n{a}\n")
(RAIZ / "apresentacao" / "roteiro.md").write_text("\n".join(L), encoding="utf-8")
print(f"apresentacao/apresentacao_tp2.pdf ({num[0]} slides) e apresentacao/roteiro.md"
      + ("" if TEM_BERT else "  (AVISO: sem BERTimbau, provisório)"))
